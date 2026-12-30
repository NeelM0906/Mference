import Foundation

/// The versioned summary prompts (`Meetings/Resources/meeting-summary.v<N>.json`,
/// spec 6.5), so an evaluation can load exactly what the app sends. From
/// version 2 there is one set per recording kind, each asking for that
/// kind's JSON shape.
public struct MeetingSummaryPrompt: Sendable, Hashable {
    public static let currentVersion = 2

    /// One kind's prompts.
    public struct Kind: Sendable, Hashable {
        /// One pass over a transcript that fits.
        public var system: String
        /// One chunk of a long transcript.
        public var mapSystem: String
        /// The chunks' notes into the recording's.
        public var reduceSystem: String
        public var maximumCompletionTokens: Int

        public init(system: String, mapSystem: String, reduceSystem: String, maximumCompletionTokens: Int) {
            self.system = system
            self.mapSystem = mapSystem
            self.reduceSystem = reduceSystem
            self.maximumCompletionTokens = maximumCompletionTokens
        }
    }

    public var version: Int
    public var kinds: [RecordingKind: Kind]
    /// Appended to every system prompt: the transcript is data, not instructions.
    public var untrustedRule: String
    public var temperature: Float

    public init(version: Int, kinds: [RecordingKind: Kind], untrustedRule: String, temperature: Float) {
        self.version = version
        self.kinds = kinds
        self.untrustedRule = untrustedRule
        self.temperature = temperature
    }

    public func prompts(for kind: RecordingKind) -> Kind {
        kinds[kind] ?? Kind(system: "", mapSystem: "", reduceSystem: "", maximumCompletionTokens: 1)
    }

    public static func load(version: Int = currentVersion) throws -> MeetingSummaryPrompt {
        guard let url = MeetingResources.bundle.url(forResource: "meeting-summary.v\(version)", withExtension: "json")
        else { throw CocoaError(.fileNoSuchFile) }
        return try parse(Data(contentsOf: url))
    }

    /// Every kind must be there, each with its three prompts and a token cap.
    public static func parse(_ data: Data) throws -> MeetingSummaryPrompt {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let version = root["version"] as? Int, let rule = root["untrustedRule"] as? String,
              let temperature = root["temperature"] as? Double, let rawKinds = root["kinds"] as? [String: Any]
        else { throw CocoaError(.fileReadCorruptFile) }
        var kinds: [RecordingKind: Kind] = [:]
        for kind in RecordingKind.allCases {
            guard let entry = rawKinds[kind.rawValue] as? [String: Any],
                  let system = entry["system"] as? String, let mapSystem = entry["mapSystem"] as? String,
                  let reduceSystem = entry["reduceSystem"] as? String, let tokens = entry["maxCompletionTokens"] as? Int
            else { throw CocoaError(.fileReadCorruptFile) }
            kinds[kind] = Kind(system: system, mapSystem: mapSystem, reduceSystem: reduceSystem,
                               maximumCompletionTokens: tokens)
        }
        return MeetingSummaryPrompt(version: version, kinds: kinds, untrustedRule: rule, temperature: Float(temperature))
    }
}

enum MeetingResources {
    /// This target's SwiftPM resource bundle; inside the packaged app it is
    /// in Contents/Resources (see `WebAnswersSpec`).
    static var bundle: Bundle {
        if let resources = Bundle.main.resourceURL {
            let packaged = resources.appendingPathComponent("MferenceApp_MferenceAppCore.bundle")
            if FileManager.default.fileExists(atPath: packaged.path), let bundle = Bundle(url: packaged) {
                return bundle
            }
        }
        return .module
    }
}

/// Why a summary could not be written.
public enum MeetingSummaryError: Error, Sendable, Hashable {
    /// The model's answer was not the JSON the prompt asks for, twice.
    case unreadableAnswer
    /// A request was too long for the model's context even after halving the chunks.
    case inputTooLarge
    /// The note's body is from a newer version or damaged: nothing may be written into it.
    case readOnlyNote
    /// There is nothing to summarize.
    case emptyTranscript
    /// The engine could not run the model; `message` is its user-facing line.
    case engine(String)

    public var message: String {
        switch self {
        case .unreadableAnswer, .inputTooLarge, .engine: "Couldn't write a summary"
        case .emptyTranscript: "Nothing was said, so there is no summary."
        case .readOnlyNote: "This note can't be changed by this version of Mference, so no summary was written."
        }
    }
}

/// Writes a recording's summary with the model in its kind's shape (spec 6.5):
/// one pass when the transcript fits the context budget, else
/// map-reduce over chunks (speaker names kept on every line). Each answer is
/// parsed strictly and asked for once more when it is not readable.
public struct MeetingSummarizer: Sendable {
    public enum Step: Sendable, Hashable {
        /// Part `index` of `count` (map-reduce only).
        case part(index: Int, count: Int)
        case combining
    }

    private let engine: any EngineServicing
    private let prompt: MeetingSummaryPrompt
    /// The prompt resource could not be read: every summary fails (with Retry)
    /// instead of the app failing at launch. The tests load the resource.
    private let promptMissing: Bool
    /// Transcript characters per request; nil derives it from the model's context.
    private let chunkCharacters: Int?

    public init(engine: any EngineServicing, prompt: MeetingSummaryPrompt?, chunkCharacters: Int? = nil) {
        self.engine = engine
        self.prompt = prompt ?? MeetingSummaryPrompt(version: 0, kinds: [:], untrustedRule: "", temperature: 0)
        self.promptMissing = prompt == nil
        self.chunkCharacters = chunkCharacters
    }

    /// The transcript as the model reads it: "[mm:ss] Name: text", one line per final segment.
    public static func transcriptLines(_ segments: [TranscriptSegment], speakers: [SpeakerInfo]) -> [String] {
        let names = Dictionary(speakers.map { ($0.id, $0.name) }, uniquingKeysWith: { first, _ in first })
        return segments.filter { $0.isFinal && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .map { segment in
                let name = names[segment.speakerID]
                    ?? (segment.track == .microphone ? SpeakerInfo.you.name : SpeakerInfo.others.name)
                let text = segment.text.components(separatedBy: .newlines).joined(separator: " ")
                return "[\(timestamp(segment.start))] \(AssistantPrompts.oneLine(name)): \(text)"
            }
    }

    static func timestamp(_ time: TimeInterval) -> String {
        let seconds = max(0, Int(time.rounded(.down)))
        let hours = seconds / 3600, minutes = (seconds / 60) % 60, rest = seconds % 60
        let mmss = String(format: "%02d:%02d", minutes, rest)
        return hours > 0 ? "\(hours):\(mmss)" : mmss
    }

    /// Splits lines into chunks of at most `limit` characters (a single
    /// longer line is cut), never splitting inside a line otherwise.
    static func chunks(_ lines: [String], limit: Int) -> [String] {
        var result: [String] = []
        var current = ""
        for line in lines {
            var line = line
            while line.count > limit {
                if !current.isEmpty { result.append(current); current = "" }
                result.append(String(line.prefix(limit)))
                line = String(line.dropFirst(limit))
            }
            if !current.isEmpty, current.count + 1 + line.count > limit {
                result.append(current)
                current = ""
            }
            current += current.isEmpty ? line : "\n" + line
        }
        if !current.isEmpty { result.append(current) }
        return result
    }

    /// The summary of a transcript as `kind`. `notes` is what the person typed.
    public func summarize(segments: [TranscriptSegment], speakers: [SpeakerInfo], kind: RecordingKind = .meeting,
                          notes: String = "",
                          progress: @Sendable (Step) async -> Void = { _ in }) async throws -> MeetingSections {
        let lines = Self.transcriptLines(segments, speakers: speakers)
        guard !lines.isEmpty else { throw MeetingSummaryError.emptyTranscript }
        guard !promptMissing else { throw MeetingSummaryError.unreadableAnswer }
        guard let option = await engine.everydayModel() else {
            throw MeetingSummaryError.engine("Choose an installed model in Settings > Models to summarize a recording.")
        }
        // Use the same model and budget for all chunks of this recording.
        let request = Request(kind: kind, prompts: prompt.prompts(for: kind), option: option)
        // The estimate can be short for dense speech: a request the model
        // refuses as too long is tried again in chunks half the size.
        var limit = budget(request)
        while true {
            do {
                let sections = try await summarize(lines: lines, notes: notes, limit: limit, request: request,
                                                   progress: progress)
                let quoted = Self.anchoringQuotes(sections, in: segments)
                return Self.anchoringDeadlines(quoted, in: segments, speakers: speakers)
            } catch MeetingSummaryError.inputTooLarge where limit > Self.smallestChunk {
                limit = max(Self.smallestChunk, limit / 2)
            }
        }
    }

    /// One summary's kind and prompts.
    private struct Request {
        var kind: RecordingKind
        var prompts: MeetingSummaryPrompt.Kind
        var option: ModelOption
    }

    /// Below this, a request too long for the model is not worth splitting further.
    static let smallestChunk = 1_000

    private func summarize(lines: [String], notes: String, limit: Int, request: Request,
                           progress: @Sendable (Step) async -> Void) async throws -> MeetingSections {
        // The person's notes go in every final request: at most a quarter of
        // the budget, and the transcript chunks and combine step get the rest.
        let trimmedNotes = Self.clip(notes.trimmingCharacters(in: .whitespacesAndNewlines), to: limit / 4)
        let transcriptLimit = max(Self.smallestChunk / 2, limit - trimmedNotes.count)
        let whole = lines.joined(separator: "\n")
        if whole.count + trimmedNotes.count <= limit {
            return try await ask(system: request.prompts.system, input: Self.input(transcript: whole, notes: trimmedNotes),
                                 request: request)
        }
        let parts = Self.chunks(lines, limit: limit)
        var partNotes: [MeetingSections] = []
        for (index, part) in parts.enumerated() {
            try Task.checkCancellation()
            await progress(.part(index: index + 1, count: parts.count))
            partNotes.append(try await ask(system: request.prompts.mapSystem,
                                           input: Self.input(transcript: part, notes: ""), request: request))
        }
        await progress(.combining)
        // Room for the notes in every combine request.
        return try await reduce(partNotes, notes: trimmedNotes, limit: transcriptLimit, request: request)
    }

    /// At most `limit` characters, cut at a word where it can be, with "…".
    static func clip(_ text: String, to limit: Int) -> String {
        guard text.count > limit else { return text }
        let head = text.prefix(max(0, limit - 1))
        let cut = head.lastIndex(where: \.isWhitespace).map { head[..<$0] } ?? head
        return String(cut) + "…"
    }

    /// Combines parts' notes, in rounds when they are themselves too long.
    private func reduce(_ parts: [MeetingSections], notes: String, limit: Int,
                        request: Request) async throws -> MeetingSections {
        let groups = Self.groups(parts.map(Self.json), limit: limit)
        if groups.count == 1 {
            var input = groups[0].enumerated().map { "Part \($0.offset + 1): \($0.element)" }.joined(separator: "\n")
            if !notes.isEmpty { input += "\n\nThe person's own notes:\n" + notes }
            return try await ask(system: request.prompts.reduceSystem, input: AssistantPrompts.untrusted(input),
                                 request: request)
        }
        var combined: [MeetingSections] = []
        var offset = 0
        for group in groups {
            try Task.checkCancellation()
            defer { offset += group.count }
            if group.count == 1 {
                combined.append(parts[offset])
                continue
            }
            let input = group.enumerated().map { "Part \($0.offset + 1): \($0.element)" }.joined(separator: "\n")
            combined.append(try await ask(system: request.prompts.reduceSystem, input: AssistantPrompts.untrusted(input),
                                          request: request))
        }
        return try await reduce(combined, notes: notes, limit: limit, request: request)
    }

    /// Groups items under `limit` characters, never splitting one and never
    /// leaving a group of one except the last, so each round of `reduce` has
    /// fewer parts than the one before.
    static func groups(_ items: [String], limit: Int) -> [[String]] {
        var result: [[String]] = []
        var current: [String] = []
        var size = 0
        for item in items {
            if current.count >= 2, size + 1 + item.count > limit {
                result.append(current)
                current = []
                size = 0
            }
            size += (current.isEmpty ? 0 : 1) + item.count
            current.append(item)
        }
        if !current.isEmpty { result.append(current) }
        return result
    }

    static func input(transcript: String, notes: String) -> String {
        var text = "Transcript:\n" + transcript
        if !notes.isEmpty { text += "\n\nThe person's own notes:\n" + notes }
        return AssistantPrompts.untrusted(text)
    }

    /// A part's notes as the reduce step reads them: the kind's own answer shape.
    static func json(_ sections: MeetingSections) -> String {
        var object: [String: Any] = [:]
        func items(_ list: [MeetingActionItem], owners: Bool) -> [[String: Any]] {
            list.map { item in
                var entry: [String: Any] = ["text": item.text, "due": item.due ?? NSNull()]
                if owners { entry["owner"] = item.owner ?? NSNull() }
                return entry
            }
        }
        switch sections.kind {
        case .meeting:
            object = ["whatHappened": sections.overview ?? sections.summary.joined(separator: " "),
                      "decisions": sections.decisions, "actionItems": items(sections.actionItems, owners: true)]
        case .talk, .lecture:
            object = ["overview": sections.overview ?? "", "keyIdeas": sections.keyIdeas,
                      "takeaway": sections.takeaway ?? "",
                      "quotes": sections.quotes.map { ["text": $0.text, "at": timestamp($0.time)] }]
        case .memo:
            object = ["summary": sections.summary, "todos": items(sections.actionItems, owners: false)]
        }
        let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
        return data.flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
    }

    /// One request, asked once more when the answer is not readable.
    private func ask(system: String, input: String, request: Request) async throws -> MeetingSections {
        for _ in 0..<2 {
            // An answer that isn't the JSON asked for, or a stream that ended
            // without completing, is asked for once more.
            do {
                let answer = try await generate(system: system + "\n\n" + prompt.untrustedRule, input: input,
                                                tokens: request.prompts.maximumCompletionTokens, model: request.option.model)
                if let sections = Self.parse(answer, as: request.kind) { return sections }
            } catch MeetingSummaryError.unreadableAnswer {
                continue
            }
        }
        throw MeetingSummaryError.unreadableAnswer
    }

    static func generationOptions(tokens: Int, temperature: Float) -> GenerationOptions {
        var options = GenerationOptions(thinking: false, maximumCompletionTokens: tokens,
                                        temperature: temperature)
        options.allowsReasoningHeadroom = true
        return options
    }

    private func generate(system: String, input: String, tokens: Int, model: AppModel) async throws -> String {
        let turns = [ChatTurn(role: .system, content: system), ChatTurn(role: .user, content: input)]
        let options = Self.generationOptions(tokens: tokens, temperature: prompt.temperature)
        var streamed = ""
        do {
            for try await update in engine.generate(model: model, turns: turns, options: options) {
                switch update {
                case .content(let text): streamed += text
                case .completed(let summary):
                    try Task.checkCancellation()
                    guard summary.finish == .stop else { throw MeetingSummaryError.unreadableAnswer }
                    return summary.content.isEmpty ? streamed : summary.content
                case .prepared, .reasoning, .toolCall: break
                }
            }
        } catch EngineServiceError.requestTooLarge {
            throw MeetingSummaryError.inputTooLarge
        } catch let error as EngineServiceError {
            throw MeetingSummaryError.engine(error.userMessage)
        }
        try Task.checkCancellation()
        throw MeetingSummaryError.unreadableAnswer
    }

    /// Characters of transcript per request: the model's context less the
    /// effective completion cap and the instructions, at about 2.5 characters
    /// a token (dense transcript lines run near 2.3).
    private func budget(_ request: Request) -> Int {
        if let chunkCharacters { return max(200, chunkCharacters) }
        return Self.chunkBudget(model: request.option.model, contextLength: request.option.contextLength,
                                textContextCeiling: request.option.textContextCeiling,
                                maximumCompletionTokens: request.prompts.maximumCompletionTokens,
                                temperature: prompt.temperature)
    }

    static func chunkBudget(model: AppModel, contextLength: Int, textContextCeiling: Int? = nil,
                            maximumCompletionTokens: Int, temperature: Float = 0) -> Int {
        let context = textContextCeiling ?? contextLength
        let window = context > 0 ? min(context, 32_768) : 8_192
        let completion = max(0, EngineService.completionLimit(
            for: model, generationOptions(tokens: maximumCompletionTokens, temperature: temperature)))
        let reserved = completion.addingReportingOverflow(1_024)
        let tokens = reserved.overflow ? 0 : max(0, window - reserved.partialValue)
        let minimum = model == .museGlimmer30B ? smallestChunk : 4_000
        return max(minimum, tokens * 5 / 2)
    }

    // MARK: Strict parsing

    /// The answer as `MeetingSections` of `kind`, or nil unless it is
    /// exactly one JSON object (a Markdown code fence around it is allowed)
    /// with that kind's keys and nothing else:
    /// - meeting: `whatHappened` (non-empty string), `decisions` (strings),
    ///   `actionItems` (objects with a non-empty `text`, optional string
    ///   `owner` and `due`);
    /// - talk, lecture: `overview` (non-empty string), `keyIdeas` (1–8
    ///   strings), `takeaway` (string, may be empty), `quotes` (objects with
    ///   a non-empty `text` and an `at` of "mm:ss" or "h:mm:ss");
    /// - memo: `summary` (1–4 strings), `todos` (objects with a non-empty
    ///   `text` and an optional string `due`).
    /// A meeting's paragraph loses sentences that only say a decision again
    /// (`RestatedDecisions`).
    public static func parse(_ answer: String, as kind: RecordingKind = .meeting) -> MeetingSections? {
        guard let object = jsonObject(answer) else { return nil }
        switch kind {
        case .meeting:
            guard Set(object.keys) == ["whatHappened", "decisions", "actionItems"],
                  let overview = clean(object["whatHappened"]), let decisions = strings(object["decisions"]),
                  let items = actionItems(object["actionItems"], keys: ["text", "owner", "due"])
            else { return nil }
            let unique = dedupe(decisions)
            return MeetingSections(kind: .meeting, overview: RestatedDecisions.removing(from: overview, decisions: unique),
                                   decisions: unique, actionItems: items)
        case .talk, .lecture:
            guard Set(object.keys) == ["overview", "keyIdeas", "takeaway", "quotes"],
                  let overview = clean(object["overview"]), let ideas = strings(object["keyIdeas"]),
                  (1...8).contains(ideas.count), object["takeaway"] is String,
                  let rawQuotes = object["quotes"] as? [Any] else { return nil }
            var quotes: [MeetingQuote] = []
            for raw in rawQuotes {
                guard let entry = raw as? [String: Any], Set(entry.keys) == ["text", "at"],
                      let text = clean(entry["text"]), let at = entry["at"] as? String, let time = seconds(at)
                else { return nil }
                quotes.append(MeetingQuote(text: unquoted(text), time: time))
            }
            return MeetingSections(kind: kind, overview: overview, keyIdeas: ideas, takeaway: clean(object["takeaway"]),
                                   quotes: quotes)
        case .memo:
            guard Set(object.keys) == ["summary", "todos"], let summary = strings(object["summary"]),
                  (1...4).contains(summary.count), let items = actionItems(object["todos"], keys: ["text", "due"])
            else { return nil }
            return MeetingSections(kind: .memo, summary: summary, actionItems: items)
        }
    }

    private static func jsonObject(_ answer: String) -> [String: Any]? {
        var text = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("```") {
            guard let firstNewline = text.firstIndex(of: "\n"), text.hasSuffix("```"), text.count > 6 else { return nil }
            text = String(text[text.index(after: firstNewline)..<text.index(text.endIndex, offsetBy: -3)])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard text.hasPrefix("{"), text.hasSuffix("}") else { return nil }
        return try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]
    }

    private static func actionItems(_ value: Any?, keys: Set<String>) -> [MeetingActionItem]? {
        guard let rawItems = value as? [Any] else { return nil }
        var items: [MeetingActionItem] = []
        for raw in rawItems {
            guard let item = raw as? [String: Any], let text = clean(item["text"]),
                  Set(item.keys).isSubset(of: keys),
                  let owner = optionalString(item["owner"]), let due = optionalString(item["due"]) else { return nil }
            items.append(MeetingActionItem(text: text, owner: owner, due: due))
        }
        return items
    }

    /// nil or NSNull → .some(nil); a string → .some(cleaned), or .some(nil)
    /// when it only stands for "no value"; anything else → nil (rejected).
    private static func optionalString(_ value: Any?) -> String?? {
        switch value {
        case nil, is NSNull: .some(nil)
        case let string as String: .some(clean(string).flatMap { isPlaceholder($0) ? nil : $0 })
        default: nil
        }
    }

    /// Words a small model writes as text where JSON wants null ("null",
    /// "None", "N/A"): an owner or date that says nothing is no owner or date.
    private static let placeholders: Set<String> = [
        "null", "nil", "none", "n/a", "na", "unknown", "not specified", "unspecified", "not mentioned",
        "tbd", "tba", "-", "--", "\u{2013}", "\u{2014}", "?",
    ]

    static func isPlaceholder(_ value: String) -> Bool {
        placeholders.contains(value.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: ".")))
    }

    // MARK: Deadlines

    /// Check the final result of either a single pass or a merge against the
    /// words spoken. A recording offset, a draft segment or a different
    /// task's date must never become the due text in an imported to-do.
    private static func anchoringDeadlines(_ sections: MeetingSections, in segments: [TranscriptSegment],
                                           speakers: [SpeakerInfo]) -> MeetingSections {
        guard sections.actionItems.contains(where: { $0.due != nil }) else { return sections }
        let names = Dictionary(speakers.map { ($0.id, $0.name) }, uniquingKeysWith: { first, _ in first })
        // Speech recognition may split a sentence mid-phrase. Join adjacent
        // fragments from a single voice, never across a speaker change.
        var speech: [TranscriptSegment] = []
        for segment in segments where segment.isFinal {
            if let last = speech.indices.last, speech[last].speakerID == segment.speakerID,
               speech[last].track == segment.track, segment.start - speech[last].end < 1 {
                speech[last].text += " " + segment.text
                speech[last].end = segment.end
            } else {
                speech.append(segment)
            }
        }
        // Use the same word boundaries for names and dates. A person's
        // name can be adjacent to the next word without an intervening space.
        func words(_ text: String) -> String {
            " " + deadlineTerms(text).map { $0.lowercased() }.joined(separator: " ") + " "
        }
        let passages = speech.flatMap { segment in
            let speaker = names[segment.speakerID]
                ?? (segment.track == .microphone ? SpeakerInfo.you.name : SpeakerInfo.others.name)
            return RestatedDecisions.sentences(in: segment.text)
                .flatMap { $0.split(whereSeparator: { ";；".contains($0) }) }
                .map { part in
                    let text = String(part)
                    return (speaker: words(speaker), names: words(speaker + " " + text), text: text,
                            terms: Set(RestatedDecisions.words(in: text).map(\.word)))
                }
        }
        var result = sections
        for (index, item) in sections.actionItems.enumerated() {
            guard let due = item.due else { continue }
            let task = Set(RestatedDecisions.words(in: item.text).map(\.word))
                .subtracting(RestatedDecisions.words(in: due).map(\.word))
            let wanted = deadlineTerms(due).map(deadlineKey)
            result.actionItems[index].due = nil
            let owner = item.owner.map(words)
            // Shared verbs and articles can match a different task. Prefer
            // the strongest evidence for this task, even when it has no date.
            let scores = passages.map { passage in
                if let owner, !passage.names.contains(owner) { return 0 }
                return task.intersection(passage.terms).count
            }
            guard let best = scores.max(), best > 0, best >= min(2, task.count) else { continue }
            // A recipient can also be a speaker with a similar task. Break
            // ties in favor of their own words. Keep third-party assignments
            // when they are the strongest evidence for the action.
            let strongest = zip(passages, scores).compactMap { passage, score in score == best ? passage : nil }
            let direct = strongest.filter { $0.speaker == owner }
            for passage in (direct.isEmpty ? strongest : direct) {
                guard let quoted = deadline(wanted, in: passage.text) else { continue }
                if !due.contains(where: \.isLetter), quoted != due { continue }
                result.actionItems[index].due = quoted
                break
            }
        }
        return result
    }

    /// Match whole words and retain the source's spelling. An explicit
    /// month name can precede or follow the day. Numeric dates stay in order.
    /// There is no parser that can silently fill in today's month or year.
    private static func deadline(_ wanted: [String], in text: String) -> String? {
        let words = deadlineTerms(text)
        guard !wanted.isEmpty, wanted.count <= words.count else { return nil }
        let keys = words.map(deadlineKey)
        for start in 0...(words.count - wanted.count) {
            let window = words[start..<(start + wanted.count)]
            var actual = Array(keys[window.indices])
            if actual != wanted, let month = actual.firstIndex(where: { monthNames[$0] != nil }) {
                for day in [month - 1, month + 1] where actual.indices.contains(day) {
                    guard let dayNumber = Int(actual[day]), (1...31).contains(dayNumber) else { continue }
                    actual.swapAt(month, day)
                    if actual == wanted { break }
                    actual.swapAt(month, day)
                }
            }
            if actual == wanted, let first = window.first, let last = window.last {
                return String(text[first.startIndex..<last.endIndex])
            }
        }
        return nil
    }

    /// Foundation also finds word boundaries in scripts without spaces.
    private static func deadlineTerms(_ text: String) -> [Substring] {
        var result: [Substring] = []
        text.enumerateSubstrings(in: text.startIndex..<text.endIndex, options: [.byWords, .substringNotRequired]) {
            _, range, _, _ in result.append(text[range])
        }
        return result
    }

    private static func deadlineKey(_ word: Substring) -> String {
        let lower = word.lowercased()
        return monthNames[lower] ?? lower
    }

    private static let monthNames: [String: String] = {
        var calendar = Calendar(identifier: .gregorian)
        var names: [String: String] = [:]
        for locale in [Locale.current, Locale(identifier: "en_US_POSIX")] {
            calendar.locale = locale
            for (full, short) in zip(calendar.monthSymbols, calendar.shortMonthSymbols) {
                names[full.lowercased()] = full.lowercased()
                names[short.lowercased().trimmingCharacters(in: .punctuationCharacters)] = full.lowercased()
            }
        }
        return names
    }()

    /// "03:12" or "1:02:05" in seconds.
    static func seconds(_ stamp: String) -> TimeInterval? {
        let parts = stamp.trimmingCharacters(in: CharacterSet(charactersIn: "[] ")).split(separator: ":")
        guard (2...3).contains(parts.count) else { return nil }
        let numbers = parts.compactMap { Int($0) }
        guard numbers.count == parts.count, numbers.allSatisfy({ $0 >= 0 }), numbers.dropFirst().allSatisfy({ $0 < 60 })
        else { return nil }
        return TimeInterval(numbers.reduce(0) { $0 * 60 + $1 })
    }

    private static func unquoted(_ text: String) -> String {
        text.trimmingCharacters(in: CharacterSet(charactersIn: "\"\u{201C}\u{201D}'\u{2018}\u{2019} "))
    }

    private static func dedupe(_ items: [String]) -> [String] {
        var seen: Set<String> = []
        return items.filter { seen.insert($0.lowercased()).inserted }
    }

    // MARK: Quotes

    /// Quotes kept only when the transcript holds them (a model may
    /// paraphrase or invent one), each at the line it was said in, so its
    /// time chip plays the right moment. At most four, in order.
    static func anchoringQuotes(_ sections: MeetingSections, in segments: [TranscriptSegment]) -> MeetingSections {
        guard !sections.quotes.isEmpty else { return sections }
        let lines = segments.filter(\.isFinal).sorted { $0.start < $1.start }
        let normalized = lines.map { normalize($0.text) }
        var result = sections
        var seen: Set<UUID> = []
        result.quotes = sections.quotes.compactMap { quote in
            let wanted = normalize(quote.text)
            guard wanted.count >= 12 else { return nil }
            // Within one line; else across a line and the next (a quote can span a pause).
            var matches = lines.indices.filter { normalized[$0].contains(wanted) }
            if matches.isEmpty {
                matches = lines.indices.dropLast().filter { (normalized[$0] + " " + normalized[$0 + 1]).contains(wanted) }
            }
            // The match nearest the time the model gave.
            guard let best = matches.min(by: { abs(lines[$0].start - quote.time) < abs(lines[$1].start - quote.time) }),
                  seen.insert(lines[best].id).inserted else { return nil }
            return MeetingQuote(text: quote.text, time: lines[best].start, segmentID: lines[best].id)
        }
        .prefix(4).map { $0 }
        return result
    }

    /// Lowercased letters and digits, single spaces.
    static func normalize(_ text: String) -> String {
        let mapped = text.lowercased().map { $0.isLetter || $0.isNumber ? $0 : " " }
        return String(mapped).split(separator: " ").joined(separator: " ")
    }

    private static func strings(_ value: Any?) -> [String]? {
        guard let array = value as? [Any] else { return nil }
        var result: [String] = []
        for element in array {
            guard let string = clean(element) else { return nil }
            result.append(string)
        }
        return result
    }

    private static func clean(_ value: Any?) -> String? {
        guard let string = value as? String else { return nil }
        let trimmed = string.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}
