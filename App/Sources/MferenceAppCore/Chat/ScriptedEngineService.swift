#if DEBUG
import Foundation
import Synchronization

/// An `EngineServicing` that plays back scripted answers, for previews,
/// snapshots and view-model tests that need several different rounds (a tool
/// call, then an answer). It loads no model and touches no network. Tests of
/// the real service path use `EngineService` over `FakeEngineBackend`.
/// Debug builds only: it never ships in the release app.
public final class ScriptedEngineService: EngineServicing {
    /// One scripted generation.
    public struct Reply: Sendable {
        public var updates: [GenerationUpdate]
        /// Thrown after `updates` instead of completing.
        public var error: EngineServiceError?
        /// Pause before each update (simulated decode speed).
        public var delay: Duration

        /// `finish` nil: `.toolCalls` when there are calls, else `.stop`;
        /// `.length` plays a generation that reached its token cap.
        public init(content: String, reasoning: String? = nil, toolCalls: [ToolCall] = [],
                    chunk: Int = 6, delay: Duration = .zero, error: EngineServiceError? = nil,
                    finish: GenerationFinish? = nil, promptTokens: Int = 1,
                    prefillSeconds: Double? = nil, decodeSeconds: Double? = nil,
                    cachedPromptTokens: Int? = nil) {
            var updates: [GenerationUpdate] = [.prepared(promptTokens: promptTokens)]
            if let reasoning { updates += Self.chunks(reasoning, size: chunk).map(GenerationUpdate.reasoning) }
            updates += Self.chunks(content, size: chunk).map(GenerationUpdate.content)
            updates += toolCalls.map(GenerationUpdate.toolCall)
            if error == nil {
                updates.append(.completed(GenerationSummary(
                    content: content, reasoning: reasoning, toolCalls: toolCalls,
                    finish: finish ?? (toolCalls.isEmpty ? .stop : .toolCalls),
                    promptTokens: promptTokens, completionTokens: updates.count,
                    prefillSeconds: prefillSeconds, decodeSeconds: decodeSeconds,
                    cachedPromptTokens: cachedPromptTokens)))
            }
            self.updates = updates
            self.error = error
            self.delay = delay
        }

        static func chunks(_ text: String, size: Int) -> [String] {
            guard size > 0, !text.isEmpty else { return text.isEmpty ? [] : [text] }
            var result: [String] = []
            var index = text.startIndex
            while index < text.endIndex {
                let end = text.index(index, offsetBy: size, limitedBy: text.endIndex) ?? text.endIndex
                result.append(String(text[index..<end]))
                index = end
            }
            return result
        }
    }

    private struct State {
        var options: [ModelOption]
        var status: EngineServiceStatus
        var replies: [Reply]
        var fallback: Reply
        /// Models whose load fails with this message (`.loadFailed`).
        var loadFailures: [AppModel: String]
        /// How long a generation spends loading a model that is not resident,
        /// with the status `.loading` meanwhile, like the real engine.
        var loadDelays: [AppModel: Duration] = [:]
        /// The timed load this service started and has not finished; the
        /// id tells a superseded load's timer from the current one's.
        var runningLoad: (id: UInt64, model: AppModel)?
        var lastLoadID: UInt64 = 0
        var requests: [(model: AppModel, turns: [ChatTurn], options: GenerationOptions)] = []
        var subscribers: [UUID: AsyncStream<EngineServiceStatus>.Continuation] = [:]
    }

    private let state: Mutex<State>
    /// Picks the reply from the request (history and options) before the
    /// queue is used (the UI harness matches on the last user message); nil
    /// falls through.
    private let chooser: (@Sendable ([ChatTurn], GenerationOptions) -> Reply?)?
    private let recordsRequests: Bool
    /// The most characters of turn text and thinking a request may hold; past it the
    /// request fails with `.requestTooLarge`, as the engine does past its
    /// context. Nil: no limit.
    private let contextCharacters: Int?

    /// `options` defaults to every model ready; `replies` play in order, then
    /// `fallback` repeats. `chooser`, when given, answers first.
    /// `loadFailures` makes those models' loads, and their generations, fail
    /// with the message. `loadDelays` makes a generation on a model that is
    /// not resident load it first, for that long. `recordsRequests: false`
    /// keeps no history of requests (a long-running UI harness session).
    /// `contextCharacters` limits a request's turn text and thinking (`.requestTooLarge`).
    /// Like the engine, a reply's tool call to a tool the request does not
    /// list fails the generation (the engine cannot read such a call).
    public init(options: [ModelOption]? = nil, status: EngineServiceStatus = .empty,
                replies: [Reply] = [], fallback: Reply = Reply(content: "Hello from a scripted model."),
                loadFailures: [AppModel: String] = [:], loadDelays: [AppModel: Duration] = [:],
                recordsRequests: Bool = true, contextCharacters: Int? = nil,
                chooser: (@Sendable ([ChatTurn], GenerationOptions) -> Reply?)? = nil) {
        let rows = options ?? AppModel.engineModels.map { ModelOption(model: $0, availability: .ready) }
        state = Mutex(State(options: rows, status: status, replies: replies, fallback: fallback,
                            loadFailures: loadFailures, loadDelays: loadDelays))
        self.chooser = chooser
        self.recordsRequests = recordsRequests
        self.contextCharacters = contextCharacters
    }

    /// Requests seen so far (tests).
    public var requests: [(model: AppModel, turns: [ChatTurn], options: GenerationOptions)] {
        state.withLock { $0.requests }
    }

    public func enqueue(_ reply: Reply) {
        state.withLock { $0.replies.append(reply) }
    }

    public func setStatus(_ status: EngineServiceStatus) {
        state.withLock { Self.publish(status, in: &$0) }
    }

    private static func publish(_ status: EngineServiceStatus, in s: inout State) {
        s.status = status
        for continuation in s.subscribers.values { continuation.yield(status) }
    }

    public func models() async -> [ModelOption] {
        state.withLock { s in
            s.options.map { option in
                var option = option
                guard case .notInstalled = option.availability else {
                    if s.status.residentModel == option.model, s.status.phase == .ready { option.availability = .loaded }
                    else if s.status.targetModel == option.model, s.status.phase == .loading { option.availability = .loading }
                    else { option.availability = .ready }
                    return option
                }
                return option
            }
        }
    }

    public func refreshCatalog() async {}

    public var status: EngineServiceStatus { state.withLock { $0.status } }

    public func statusUpdates() -> AsyncStream<EngineServiceStatus> {
        let (stream, continuation) = AsyncStream<EngineServiceStatus>.makeStream(bufferingPolicy: .bufferingNewest(1))
        let id = UUID()
        state.withLock { s in
            s.subscribers[id] = continuation
            continuation.yield(s.status)
        }
        continuation.onTermination = { [weak self] _ in
            self?.state.withLock { _ = $0.subscribers.removeValue(forKey: id) }
        }
        return stream
    }

    public func load(_ model: AppModel) async throws {
        let installed = state.withLock { s in
            s.options.first { $0.model == model }.map { option -> Bool in
                if case .notInstalled = option.availability { return false }
                return true
            } ?? false
        }
        guard installed else { throw EngineServiceError.notInstalled(model: model.name, reason: "Not installed.") }
        if let failure = state.withLock({ $0.loadFailures[model] }) {
            setStatus(EngineServiceStatus(lastLoadFailure: EngineServiceError.loadFailed(failure).userMessage,
                                          lastLoadFailureModel: model))
            throw EngineServiceError.loadFailed(failure)
        }
        try await loadIfSlow(model, publishReady: true)
    }

    /// A model with a load time that is not resident: `.loading` for that
    /// long, then `.ready`. Like the real engine's, loads run one at a time:
    /// any load running (or one of this model set by `setStatus`) is waited
    /// for first, and a load once started finishes even when the request
    /// that started it is cancelled; only the wait stops. `publishReady`
    /// (an explicit `load`) makes a model without a load time resident at
    /// once, after the wait.
    private func loadIfSlow(_ model: AppModel, publishReady: Bool = false) async throws {
        enum Step { case wait, done, start(Duration, UInt64) }
        while true {
            let step = state.withLock { s -> Step in
                let loadingThis = s.status.phase == .loading && s.status.targetModel == model
                if loadingThis || Self.isLoadRunning(s) { return .wait }
                if s.status.phase == .ready && s.status.residentModel == model { return .done }
                guard let delay = s.loadDelays[model] else {
                    if publishReady { Self.publish(EngineServiceStatus(phase: .ready, residentModel: model), in: &s) }
                    return .done
                }
                s.lastLoadID &+= 1
                s.runningLoad = (s.lastLoadID, model)
                Self.publish(EngineServiceStatus(phase: .loading, targetModel: model), in: &s)
                return .start(delay, s.lastLoadID)
            }
            switch step {
            case .wait:
                try await Task.sleep(for: .milliseconds(20))
            case .done:
                return
            case .start(let delay, let id):
                Task { [self] in
                    try? await Task.sleep(for: delay)
                    finishLoad(id: id, model: model)
                }
                while state.withLock({ $0.runningLoad?.id == id && Self.isLoadRunning($0) }) {
                    try await Task.sleep(for: .milliseconds(20))
                }
                return
            }
        }
    }

    /// The end of load `id`: `.ready` only if it is still the load shown,
    /// so a superseded load never overwrites a newer status.
    private func finishLoad(id: UInt64, model: AppModel) {
        state.withLock { s in
            guard s.runningLoad?.id == id else { return }
            s.runningLoad = nil
            guard s.status.phase == .loading, s.status.targetModel == model else { return }
            Self.publish(EngineServiceStatus(phase: .ready, residentModel: model), in: &s)
        }
    }

    /// A load this service started is still the one shown as loading
    /// (an `unload` or a `setStatus` since then ends the wait for it).
    private static func isLoadRunning(_ s: State) -> Bool {
        guard let running = s.runningLoad else { return false }
        return s.status.phase == .loading && s.status.targetModel == running.model
    }

    public func unload() async throws {
        setStatus(.empty)
    }

    public func generate(model: AppModel, turns: [ChatTurn],
                         options: GenerationOptions) -> GenerationStream {
        GenerationStream { [self] continuation in
            let chosen = self.chooser?(turns, options)
            let (reply, loadFailure) = self.state.withLock { s -> (Reply, String?) in
                if self.recordsRequests { s.requests.append((model, turns, options)) }
                if let failure = s.loadFailures[model] { return (s.fallback, failure) }
                if let chosen { return (chosen, nil) }
                return (s.replies.isEmpty ? s.fallback : s.replies.removeFirst(), nil)
            }
            return Task {
                do {
                    if let loadFailure { throw EngineServiceError.loadFailed(loadFailure) }
                    try await self.loadIfSlow(model)
                    if let limit = self.contextCharacters,
                       turns.reduce(0, { $0 + ($1.content?.count ?? 0) + ($1.reasoning?.count ?? 0) }) > limit {
                        throw EngineServiceError.requestTooLarge("The request is longer than the model's context.")
                    }
                    let declared = Set(options.tools.map(\.name))
                    for update in reply.updates {
                        if reply.delay > .zero { try await Task.sleep(for: reply.delay) }
                        try Task.checkCancellation()
                        if case .toolCall(let call) = update, !declared.contains(call.name) {
                            throw EngineServiceError.generationFailed("unknownTool(\"\(call.name)\")")
                        }
                        continuation.yield(update)
                        await Task.yield()
                    }
                    if let error = reply.error { throw error }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    public func cancelActiveGeneration() async {}

    public func shutdown() async {
        let subscribers = state.withLock { s in
            defer { s.subscribers.removeAll() }
            return Array(s.subscribers.values)
        }
        for continuation in subscribers { continuation.finish() }
    }
}
#endif
