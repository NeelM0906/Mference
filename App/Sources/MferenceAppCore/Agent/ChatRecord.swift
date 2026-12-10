import Foundation

/// How the call of a stored tool result ended, for its row: a change shows
/// "Draft ready" or "Open in Mail" only when it is `done`.
public enum ToolResultMark: String, Sendable, Hashable, Codable {
    /// The tool ran and worked.
    case done
    /// The tool ran and failed, ran too long, or could not run as called
    /// (unknown tool, bad arguments, refused by the mode or a setting).
    case failed
    /// The person said no.
    case declined
    /// The tool did not run: the answer stopped first, tools were closed
    /// or withdrawn, a hook answered for it, or it was still running when
    /// the answer stopped (until it finishes).
    case notRun

    public init(_ result: ToolCallResult) {
        switch result.status {
        case .ran: self = result.outcome.steps.contains { $0.kind == .failed } ? .failed : .done
        case .timedOut, .badArguments, .unknownTool, .refused: self = .failed
        case .declined: self = .declined
        case .cancelled, .closed, .withdrawn, .stillRunning, .answeredByHook: self = .notRun
        }
    }
}

/// What one chat's model was shown, as an append-only list of events (spec
/// 3.1). The person's messages, the answers, the tool calls and the tool
/// results are the chat's stored messages; the record holds the rest: the
/// system turn's sections, the notes added to a turn (the date, a memory
/// change, tools ending), and every rewrite of what earlier requests held.
/// `ChatRequestBuilder` renders a request from the two, the same way each
/// time, so each request extends the one before unless a rewrite is logged.
///
/// Saved with the chat (`Conversation.recordJSON`, schema V5) after each
/// answer, so a summary survives a relaunch. After a relaunch the engine's
/// cache is cold and the last request is not known: the record carries on,
/// logged as a rewrite ("Restored after relaunch."). A chat with no saved
/// record starts again from its stored messages, logged the same way.
public struct ChatRecord: Sendable, Hashable, Codable {
    /// One part of the system turn.
    public struct Section: Sendable, Hashable, Codable {
        public enum Kind: String, Sendable, Hashable, Codable {
            /// Who the assistant is (`ChatSystemPrompt.base`).
            case base
            /// The tools' instructions.
            case tools
            /// What the person asked Mference to remember, when the chat
            /// started (later changes arrive as notes).
            case memory
            /// Hidden context stored with the chat (Calendar's week).
            case context
        }

        public var kind: Kind
        public var text: String

        public init(kind: Kind, text: String) {
            self.kind = kind
            self.text = text
        }
    }

    public enum Event: Sendable, Hashable, Codable {
        /// The system turn's sections: when the chat first answers (in this
        /// run of the app), and again when the model or its tools change.
        case sections([Section])
        /// A note the model reads at the end of the stored message with
        /// index `after`.
        case note(String, after: Int)
        /// What earlier requests held changes from here on, so the engine's
        /// cached prefix no longer matches; `reason` says why.
        case rewrite(reason: String)
        /// Stored messages from index `from` on were deleted (regenerate,
        /// Answer now): their notes go with them.
        case rewind(from: Int)
        /// A request was sent: its number in this chat.
        case request(Int)
        /// A request beside the chat's own (a summary): its number. It
        /// repeats the last request and adds an instruction, which the next
        /// request leaves out.
        case aside(Int)
        /// The stored messages up to index `through` are replaced, in later
        /// requests, by `text`, a summary of them (they stay in the chat).
        case summary(String, through: Int)
    }

    /// The summary later requests show in place of older messages.
    public struct Summary: Sendable, Hashable, Codable {
        public var text: String
        /// The index of the last stored message it covers.
        public var through: Int
    }

    public private(set) var events: [Event] = []

    /// The sections the system turn holds now.
    public private(set) var sections: [Section] = []
    /// Notes by the index of the stored message they follow, in order.
    public private(set) var notes: [Int: [String]] = [:]
    /// The memory text the model knows (in the memory section or the last
    /// memory note); nil when nothing is remembered.
    private(set) var knownMemory: String?
    /// The date the model was last told.
    private(set) var knownDate: String?
    /// The last request sent, and why the next one may not extend it.
    private(set) var lastRequest: Sent?
    private var pendingReason: String?
    public private(set) var requestCount = 0
    /// The latest summary of older messages, if any.
    public private(set) var summary: Summary?
    /// Repeat reminders by the stored tool result they follow: how many
    /// identical calls in a row the longest one counted.
    private(set) var reminders: [Int: Int] = [:]
    /// How each stored tool result's call ended, by its index. Not part of
    /// what the model is shown.
    private(set) var toolResults: [Int: ToolResultMark] = [:]
    /// The chat's thinking choice for models that have a thinking switch:
    /// nil is the model's default.
    public private(set) var thinking: Bool?
    /// The chat's answers' numbers for the metrics row, kept across a
    /// relaunch (`ChatViewModel` writes them when an answer ends).
    public internal(set) var stats: ChatStats?

    struct Sent: Sendable, Hashable {
        var turns: [ChatTurn]
        var tools: [String]
    }

    public init() {}

    // MARK: Saving

    private enum CodingKeys: String, CodingKey {
        case events, sections, notes, knownMemory, knownDate, requestCount, summary, reminders, toolResults, thinking,
             stats
    }

    /// The last request and a pending reason are not saved: after a
    /// relaunch nothing is cached to extend.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        events = try container.decode([Event].self, forKey: .events)
        sections = try container.decode([Section].self, forKey: .sections)
        notes = try container.decode([Int: [String]].self, forKey: .notes)
        knownMemory = try container.decodeIfPresent(String.self, forKey: .knownMemory)
        knownDate = try container.decodeIfPresent(String.self, forKey: .knownDate)
        requestCount = try container.decode(Int.self, forKey: .requestCount)
        summary = try container.decodeIfPresent(Summary.self, forKey: .summary)
        reminders = try container.decodeIfPresent([Int: Int].self, forKey: .reminders) ?? [:]
        toolResults = try container.decodeIfPresent([Int: ToolResultMark].self, forKey: .toolResults) ?? [:]
        thinking = try container.decodeIfPresent(Bool.self, forKey: .thinking)
        // Saved numbers that no longer read are dropped, not the record.
        stats = try? container.decodeIfPresent(ChatStats.self, forKey: .stats)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(events, forKey: .events)
        try container.encode(sections, forKey: .sections)
        try container.encode(notes, forKey: .notes)
        try container.encodeIfPresent(knownMemory, forKey: .knownMemory)
        try container.encodeIfPresent(knownDate, forKey: .knownDate)
        try container.encode(requestCount, forKey: .requestCount)
        try container.encodeIfPresent(summary, forKey: .summary)
        if !reminders.isEmpty { try container.encode(reminders, forKey: .reminders) }
        if !toolResults.isEmpty { try container.encode(toolResults, forKey: .toolResults) }
        try container.encodeIfPresent(thinking, forKey: .thinking)
        try container.encodeIfPresent(stats, forKey: .stats)
    }

    /// The record saved as JSON, or nil if it cannot be.
    public var saved: Data? { try? JSONEncoder().encode(self) }

    /// A saved record, carrying on after a relaunch: logged as a rewrite,
    /// with notes and a summary past the chat's last stored message
    /// (`lastIndex`) dropped. Nil if `data` does not decode.
    static func restored(from data: Data?, lastIndex: Int) -> ChatRecord? {
        guard let data, var record = try? JSONDecoder().decode(ChatRecord.self, from: data) else { return nil }
        record.notes = record.notes.filter { $0.key <= lastIndex }
        record.reminders = record.reminders.filter { $0.key <= lastIndex }
        record.toolResults = record.toolResults.filter { $0.key <= lastIndex }
        if let through = record.summary?.through, through > lastIndex { record.summary = nil }
        record.events.append(.rewrite(reason: Self.restored))
        return record
    }

    /// Rewrites logged so far, in order.
    public var rewrites: [String] {
        events.compactMap { if case .rewrite(let reason) = $0 { reason } else { nil } }
    }

    // MARK: Changes

    /// Before an answer: the system turn's sections, the date and the
    /// memory as they are now, the newest stored message being the person's
    /// question (`anchor`). The first time the sections are taken as they
    /// are and the date becomes a note; later, a change of model, tools or
    /// stored context takes them again (a rewrite), and a new day or a
    /// memory change becomes a note on the question.
    /// `restoring`: the chat already has answers, from before this run of
    /// the app; what the model was shown then is not known, so this is a
    /// rewrite.
    mutating func prepare(base: String, tools: String?, memory: String?, context: [String],
                          date: String, anchor: Int?, restoring: Bool = false) {
        var fresh = [Section(kind: .base, text: base)]
        if let tools { fresh.append(Section(kind: .tools, text: tools)) }
        if sections.isEmpty {
            if let memory { fresh.append(Section(kind: .memory, text: memory)) }
            fresh += context.map { Section(kind: .context, text: $0) }
            sections = fresh
            knownMemory = memory
            if restoring { events.append(.rewrite(reason: Self.restored)) }
            events.append(.sections(fresh))
        } else {
            let kept = sections.filter { $0.kind == .memory || $0.kind == .context }
            let current = sections.filter { $0.kind == .base || $0.kind == .tools }
            if current != fresh || kept.filter({ $0.kind == .context }).map(\.text) != context {
                let reason = current.first { $0.kind == .base } != fresh.first
                    ? "The model changed." : "Tools were turned on or off."
                sections = fresh + kept.filter { $0.kind == .memory } + context.map { Section(kind: .context, text: $0) }
                events.append(.rewrite(reason: reason))
                events.append(.sections(sections))
            }
            if memory != knownMemory, let anchor {
                add(Self.memoryNote(memory), after: anchor)
                knownMemory = memory
            }
        }
        if date != knownDate, let anchor {
            add(date, after: anchor)
            knownDate = date
        }
    }

    /// A note at the end of the stored message `after`; the same note there
    /// once only.
    mutating func add(_ note: String, after index: Int) {
        guard notes[index]?.contains(note) != true else { return }
        notes[index, default: []].append(note)
        events.append(.note(note, after: index))
    }

    /// The repeat guard's reminder (`ToolRoundGuard.reminder`) after the
    /// stored tool result `index`, for `count` identical calls in a row.
    mutating func addReminder(_ note: String, count: Int, after index: Int) {
        add(note, after: index)
        reminders[index] = max(reminders[index] ?? 0, count)
    }

    /// How many identical calls in a row the repeat reminder after the
    /// stored tool result `index` counted (3, 5 or 8); nil when none follows it.
    public func reminderCount(after index: Int) -> Int? {
        reminders[index]
    }

    /// How the call of the stored tool result `index` ended (again, when a
    /// call still running at a stop finishes).
    mutating func markToolResult(_ mark: ToolResultMark, at index: Int) {
        toolResults[index] = mark
    }

    /// How the call of the stored tool result `index` ended; nil for a
    /// result stored before marks were kept, or one this record never saw.
    public func toolResult(at index: Int) -> ToolResultMark? {
        toolResults[index]
    }

    /// The chat's thinking choice. A change after the chat's first request
    /// changes how the prompt is rendered, so it is logged as a rewrite.
    mutating func setThinking(_ value: Bool?) {
        guard value != thinking else { return }
        thinking = value
        if requestCount > 0 { events.append(.rewrite(reason: Self.thinkingChanged(value))) }
    }

    static func thinkingChanged(_ value: Bool?) -> String {
        switch value {
        case true?: "Thinking was turned on."
        case false?: "Thinking was turned off."
        case nil: "Thinking went back to the model's default."
        }
    }

    /// Stored messages from `index` on were deleted.
    mutating func rewind(from index: Int) {
        notes = notes.filter { $0.key < index }
        reminders = reminders.filter { $0.key < index }
        toolResults = toolResults.filter { $0.key < index }
        if let through = summary?.through, through >= index { summary = nil }
        events.append(.rewind(from: index))
    }

    /// Later requests show `text` in place of the stored messages up to
    /// index `through`; notes on those messages go with them.
    mutating func summarize(_ text: String, through: Int) {
        summary = Summary(text: text, through: through)
        notes = notes.filter { $0.key > through }
        events.append(.summary(text, through: through))
    }

    /// The next request may not extend this one, for `reason` (notes for
    /// one request only, results shortened to fit); logged only if it
    /// does not.
    mutating func expectChange(_ reason: String) {
        pendingReason = pendingReason ?? reason
    }

    /// A request was sent. When it does not extend the one before and
    /// nothing since said why, the rewrite is logged with the reason given
    /// earlier, or as unexplained.
    mutating func sent(turns: [ChatTurn], tools: [String]) {
        let request = Sent(turns: turns, tools: tools)
        if let last = lastRequest, !Self.extends(request, last), !explainedSinceLastRequest {
            events.append(.rewrite(reason: pendingReason ?? Self.unexplained))
        }
        pendingReason = nil
        lastRequest = request
        requestCount += 1
        events.append(.request(requestCount))
    }

    /// A request beside the chat's own was sent (a summary): `turns` are
    /// the last request's, or its start, plus an instruction. The engine
    /// keeps what they share, so the next request is compared with the
    /// last one as before.
    mutating func sentAside() {
        requestCount += 1
        events.append(.aside(requestCount))
    }

    /// The reason logged for a rewrite nothing explained.
    public static let unexplained = "The prompt changed before its end."
    /// The reason logged when a chat from before a relaunch answers again.
    public static let restored = "Restored after relaunch."

    private var explainedSinceLastRequest: Bool {
        for event in events.reversed() {
            switch event {
            case .request: return false
            case .rewrite, .rewind, .sections, .summary: return true
            case .note, .aside: continue
            }
        }
        return false
    }

    static func memoryNote(_ memory: String?) -> String {
        guard let memory else { return "(The person no longer asks you to remember anything about them.)" }
        return "(What the person asks you to remember has changed. It is now:\n" + memory + ")"
    }

    // MARK: Prefix extension

    /// `next` repeats `previous` and only adds to it: the same tools, the
    /// same turns, the last one only grown at its end, then new turns. That
    /// is what lets the engine reuse the prompt it read for `previous`.
    public static func extends(_ next: [ChatTurn], _ previous: [ChatTurn]) -> Bool {
        guard next.count >= previous.count else { return false }
        guard let last = previous.indices.last else { return true }
        for index in previous.indices.dropLast() where next[index] != previous[index] { return false }
        let before = previous[last]
        var grown = next[last]
        if let content = grown.content, content.hasPrefix(before.content ?? "") { grown.content = before.content }
        return grown == before
    }

    static func extends(_ next: Sent, _ previous: Sent) -> Bool {
        next.tools == previous.tools && extends(next.turns, previous.turns)
    }
}

/// Every chat's record, for this run of the app.
@MainActor
public final class ChatRecordBook {
    public private(set) var records: [UUID: ChatRecord] = [:]

    public init() {}

    public subscript(id: UUID) -> ChatRecord? { records[id] }

    func update(_ id: UUID, _ change: (inout ChatRecord) -> Void) {
        change(&records[id, default: ChatRecord()])
    }

    /// The chat's saved record, read once per run of the app (before its
    /// first answer, rewind or summary here).
    func load(_ conversation: Conversation) {
        let id = conversation.id
        guard records[id] == nil, !loaded.contains(id) else { return }
        loaded.insert(id)
        let lastIndex = conversation.messages.map(\.index).max() ?? -1
        if let record = ChatRecord.restored(from: conversation.recordJSON, lastIndex: lastIndex) {
            records[id] = record
        }
    }

    /// Saves the chat's record with it.
    func save(_ conversation: Conversation, in store: ConversationStore) {
        guard let data = records[conversation.id]?.saved, data != conversation.recordJSON else { return }
        try? store.update(conversation) { $0.recordJSON = data }
    }

    private var loaded: Set<UUID> = []

    func remove(_ id: UUID) {
        records[id] = nil
        loaded.remove(id)
    }
}
