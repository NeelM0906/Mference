import Foundation

/// A job's result and the model that produced it.
public struct AssistantResult<Value: Sendable>: Sendable {
    public var value: Value
    public var model: AssistantModelKind

    public init(value: Value, model: AssistantModelKind) {
        self.value = value
        self.model = model
    }
}

extension AssistantResult: Equatable where Value: Equatable {}

/// The small text jobs of decision L12, used by Mail, Scan and chat titles.
public protocol AppleModelServicing: Sendable {
    /// The model the next job will use, or why none can run.
    func activeModel() async -> Result<AssistantModelKind, AssistantModelError>
    /// A title of at most six words.
    func title(for text: String) async throws -> AssistantResult<String>
    /// One or two sentences.
    func summary(of text: String) async throws -> AssistantResult<String>
    /// Message-ID to bucket key. Messages the model left out or put in an
    /// unknown bucket, or whose batch failed, are missing from the map.
    /// `allowFallback` false sorts with Apple's model only, so background
    /// sorting never loads a model over the person's chat model.
    func sortMail(_ messages: [MailSortItem], into buckets: [MailSortBucket], allowFallback: Bool) async throws
        -> AssistantResult<[String: String]>
    /// Receipt fields read from recognized text; the person confirms them.
    func fillReceipt(from recognizedText: String) async throws -> AssistantResult<ReceiptDraft>
    /// A meeting the mail asks for, if any (for the event card in Mail).
    /// `allowFallback` false asks Apple's model only (automatic, on open).
    func suggestEvent(subject: String, body: String, received: Date, timeZone: TimeZone, allowFallback: Bool)
        async throws -> AssistantResult<MailEventSuggestion?>
    /// What a scan is, when the text alone does not say. `allowFallback`
    /// false (automatic, while reading a scan) asks Apple's model only.
    func classifyScan(_ recognizedText: String, allowFallback: Bool) async throws -> AssistantResult<ScanKind>
    /// A business card's name, company and job title; the person checks them.
    func fillContact(from recognizedText: String, allowFallback: Bool) async throws -> AssistantResult<ContactDraft>
}

/// Apple's on-device model first; the chat model through the engine when Apple
/// Intelligence is off, not ready, declines, or answers unreadably (L12).
public struct AppleModelService: AppleModelServicing {
    /// Messages per sorting request, so the prompt fits Apple's context.
    public static let mailBatchSize = 8
    /// Characters of recognized text sent for one receipt or summary.
    static let textLimit = 6_000

    /// Why no job runs when the person switched Apple's model off and no
    /// fallback may run (background mail sorting, automatic event cards).
    static let primaryOffReason = "The Apple Intelligence model is off in Settings."
    private var unavailableReason: String {
        engine == nil ? Self.primaryOffReason : "No model is ready. Check Settings > Models."
    }

    private let primary: (any AssistantTextModel)?
    private let fallback: (any AssistantTextModel)?
    private let engine: (any EngineServicing)?
    private let isPrimaryEnabled: @Sendable () async -> Bool
    private let primaryJobs = ActiveCount()

    public init(primary: any AssistantTextModel, fallback: (any AssistantTextModel)?,
                isPrimaryEnabled: @escaping @Sendable () async -> Bool = { true }) {
        self.engine = nil
        self.primary = CountedTextModel(base: primary, jobs: primaryJobs)
        self.fallback = fallback
        self.isPrimaryEnabled = isPrimaryEnabled
    }

    /// Whether a job (a scan's fields, a meeting title, a mail's event) is on
    /// Apple's model now. The engine's jobs show in the engine's status; these do
    /// not, and an update's relaunch must wait for them too.
    public var isRunningOnApple: Bool { primaryJobs.isActive }

    private init(engine: any EngineServicing) {
        self.engine = engine
        self.primary = nil
        self.fallback = nil
        self.isPrimaryEnabled = { false }
    }

    public static func live(engine: any EngineServicing) -> AppleModelService {
        AppleModelService(engine: engine)
    }

    public func activeModel() async -> Result<AssistantModelKind, AssistantModelError> {
        var reasons: [String] = []
        let models = await candidates(allowFallback: true)
        if models.isEmpty { return .failure(.noModelAvailable(reason: unavailableReason)) }
        for model in models {
            switch await model.availability() {
            case .available: return .success(model.kind)
            case .unavailable(let reason): reasons.append(reason)
            }
        }
        return .failure(.noModelAvailable(reason: reasons.last ?? "No on-device model is available."))
    }

    public func title(for text: String) async throws -> AssistantResult<String> {
        let request = AssistantRequest(instructions: AssistantPrompts.instructions(AssistantPrompts.title),
                                       prompt: AssistantPrompts.textPrompt("Write the title for this text.", text,
                                                                           limit: 2_000),
                                       maximumTokens: 32)
        return try await run(request) { AssistantAnswerParser.singleLine($0, maxWords: 6) }
    }

    public func summary(of text: String) async throws -> AssistantResult<String> {
        let request = AssistantRequest(instructions: AssistantPrompts.instructions(AssistantPrompts.summary),
                                       prompt: AssistantPrompts.textPrompt("Summarize this text.", text,
                                                                           limit: Self.textLimit),
                                       maximumTokens: 120)
        return try await run(request, parse: AssistantAnswerParser.paragraph)
    }

    public func sortMail(_ messages: [MailSortItem], into buckets: [MailSortBucket], allowFallback: Bool) async throws
        -> AssistantResult<[String: String]> {
        let keys = Set(buckets.map(\.key))
        var assignments: [String: String] = [:]
        var usedModel: AssistantModelKind?
        var lastError: (any Error)?
        var start = 0
        while start < messages.count {
            try Task.checkCancellation()
            let batch = Array(messages[start..<min(start + Self.mailBatchSize, messages.count)])
            start += Self.mailBatchSize
            let request = AssistantRequest(instructions: AssistantPrompts.instructions(AssistantPrompts.mailSort),
                                           prompt: AssistantPrompts.mailSortPrompt(messages: batch, buckets: buckets),
                                           maximumTokens: 24 * batch.count + 32)
            // Each batch stands alone: one failed batch keeps the others.
            let parse = { (answer: String) -> [String: String]? in
                guard let object = AssistantAnswerParser.jsonObject(in: answer) else { return nil }
                var mapped: [String: String] = [:]
                for (number, value) in object {
                    guard let index = Int(number.trimmingCharacters(in: CharacterSet(charactersIn: "[] "))),
                          batch.indices.contains(index - 1),
                          let key = AssistantAnswerParser.string(value), keys.contains(key) else { continue }
                    mapped[batch[index - 1].messageID] = key
                }
                // An answer naming only unknown buckets is still an answer:
                // those messages are left out, as documented.
                return mapped
            }
            do {
                let result = try await run(request, models: await candidates(allowFallback: allowFallback), parse: parse)
                assignments.merge(result.value) { _, new in new }
                usedModel = usedModel ?? result.model
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                lastError = error
            }
        }
        if let usedModel {
            return AssistantResult(value: assignments, model: usedModel)
        }
        if let lastError { throw lastError }
        return AssistantResult(value: [:], model: try await activeModel().get())
    }

    public func fillReceipt(from recognizedText: String) async throws -> AssistantResult<ReceiptDraft> {
        let request = AssistantRequest(instructions: AssistantPrompts.instructions(AssistantPrompts.receiptFields),
                                       prompt: AssistantPrompts.textPrompt("Fill the fields from this receipt.",
                                                                           recognizedText, limit: Self.textLimit),
                                       maximumTokens: 600)
        return try await run(request) { answer in
            AssistantAnswerParser.jsonObject(in: answer).map(ReceiptDraft.init(json:))
        }
    }

    public func suggestEvent(subject: String, body: String, received: Date, timeZone: TimeZone,
                             allowFallback: Bool) async throws -> AssistantResult<MailEventSuggestion?> {
        let prompt = AssistantPrompts.eventPrompt(subject: subject, body: body, received: received, timeZone: timeZone)
        let request = AssistantRequest(instructions: AssistantPrompts.instructions(AssistantPrompts.mailEvent),
                                       prompt: prompt, maximumTokens: 120)
        return try await run(request, models: await candidates(allowFallback: allowFallback)) { answer -> MailEventSuggestion?? in
            guard let object = AssistantAnswerParser.jsonObject(in: answer) else { return nil }
            // Only an explicit "no meeting" (no title) is a valid empty
            // answer; a meeting whose times do not parse is unreadable, so
            // the next model gets a try.
            guard AssistantAnswerParser.string(object["title"]) != nil else { return .some(nil) }
            guard let suggestion = MailEventSuggestion(json: object, timeZone: timeZone) else { return nil }
            return .some(suggestion)
        }
    }

    public func classifyScan(_ recognizedText: String, allowFallback: Bool) async throws -> AssistantResult<ScanKind> {
        let request = AssistantRequest(instructions: AssistantPrompts.instructions(AssistantPrompts.scanKind),
                                       prompt: AssistantPrompts.textPrompt("Say what this scanned document is.",
                                                                           recognizedText, limit: 2_000),
                                       maximumTokens: 24)
        return try await run(request, models: await candidates(allowFallback: allowFallback)) { answer in
            guard let object = AssistantAnswerParser.jsonObject(in: answer),
                  let value = AssistantAnswerParser.string(object["kind"])?.lowercased() else { return nil }
            return ScanKind(rawValue: value)
        }
    }

    public func fillContact(from recognizedText: String, allowFallback: Bool) async throws
        -> AssistantResult<ContactDraft> {
        let request = AssistantRequest(instructions: AssistantPrompts.instructions(AssistantPrompts.contactFields),
                                       prompt: AssistantPrompts.textPrompt("Fill the fields from this business card.",
                                                                           recognizedText, limit: 1_500),
                                       maximumTokens: 80)
        return try await run(request, models: await candidates(allowFallback: allowFallback)) { answer in
            AssistantAnswerParser.jsonObject(in: answer).map(ContactDraft.init(json:))
        }
    }

    // MARK: Running a job

    /// Jobs triggered by opening a message or scanning a page may use an
    /// existing session. Only deliberate actions can start a new one.
    private func candidates(allowFallback: Bool) async -> [any AssistantTextModel] {
        if let engine {
            guard let option = await engine.everydayModel(residentOnly: !allowFallback) else { return [] }
            return [EngineTextModel(engine: engine, model: option.model)]
        }
        var models: [any AssistantTextModel] = []
        if let primary, await isPrimaryEnabled() { models.append(primary) }
        if allowFallback, let fallback { models.append(fallback) }
        return models
    }

    /// Tries each available model in order until one gives a readable answer.
    private func run<Value: Sendable>(_ request: AssistantRequest,
                                      parse: (String) -> Value?) async throws -> AssistantResult<Value> {
        try await run(request, models: await candidates(allowFallback: true), parse: parse)
    }

    private func run<Value: Sendable>(_ request: AssistantRequest, models: [any AssistantTextModel],
                                      parse: (String) -> Value?) async throws -> AssistantResult<Value> {
        var lastError: AssistantModelError?
        for model in models {
            try Task.checkCancellation()
            if case .unavailable(let reason) = await model.availability() {
                // A later model's reason says more ("Apple Intelligence is off
                // and Gemma 4 12B is not installed"); a real failure says more still.
                if lastError == nil || lastError?.isUnavailability == true {
                    lastError = .noModelAvailable(reason: reason)
                }
                continue
            }
            do {
                let answer = try await model.complete(request)
                try Task.checkCancellation()
                if let value = parse(answer) {
                    return AssistantResult(value: value, model: model.kind)
                }
                lastError = .unreadableAnswer
            } catch let error as AssistantModelError {
                lastError = error
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                try Task.checkCancellation()
                lastError = .noModelAvailable(reason: "The on-device model could not answer.")
            }
        }
        throw lastError ?? AssistantModelError.noModelAvailable(
            reason: models.isEmpty ? unavailableReason : "No on-device model is available.")
    }
}

extension AppleModelServicing {
    /// Asks any available model (Apple's, else the engine's).
    public func suggestEvent(subject: String, body: String, received: Date, timeZone: TimeZone) async throws
        -> AssistantResult<MailEventSuggestion?> {
        try await suggestEvent(subject: subject, body: body, received: received, timeZone: timeZone, allowFallback: true)
    }

    /// Sorts with any available model (Apple's, else the engine's).
    public func sortMail(_ messages: [MailSortItem], into buckets: [MailSortBucket]) async throws
        -> AssistantResult<[String: String]> {
        try await sortMail(messages, into: buckets, allowFallback: true)
    }
}

/// A text model whose answers are counted while they run.
struct CountedTextModel: AssistantTextModel {
    let base: any AssistantTextModel
    let jobs: ActiveCount

    var kind: AssistantModelKind { base.kind }
    func availability() async -> AssistantAvailability { await base.availability() }
    func complete(_ request: AssistantRequest) async throws -> String {
        jobs.begin()
        defer { jobs.end() }
        return try await base.complete(request)
    }
}
