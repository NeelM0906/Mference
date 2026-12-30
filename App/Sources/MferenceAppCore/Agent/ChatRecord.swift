import CryptoKit
import Foundation
import SwiftData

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
        case .ran where result.outcome.stoppedBeforeCompletion: self = .notRun
        case .ran:
            let missing = result.requiredLocalCommit.map { result.outcome.localCommit != $0 } ?? false
            self = missing || result.outcome.steps.contains { $0.kind == .failed } ? .failed : .done
        case .timedOut, .badArguments, .unknownTool, .refused: self = .failed
        case .declined: self = .declined
        case .cancelled, .closed, .withdrawn, .stillRunning, .answeredByHook: self = .notRun
        }
    }
}

/// What one chat's model was shown, excluding superseded memory.
/// The person's messages, the answers, the tool calls and the tool
/// results are the chat's stored messages; the record holds the rest: the
/// system turn's sections, notes added to a turn (the date, tools ending),
/// and rewrites of what earlier requests held.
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
            /// Current enabled memories, rebuilt from Settings before answering.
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
        /// A summary request and its number. It renders the selected
        /// history prefix with a separate instruction.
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
        /// Legacy summaries could include later messages past "through".
        fileprivate var prefixOnly: Bool?
    }

    public private(set) var events: [Event] = []

    /// The sections the system turn holds now.
    public private(set) var sections: [Section] = []
    /// Notes by the index of the stored message they follow, in order.
    public private(set) var notes: [Int: [String]] = [:]
    /// A summary can depend on the system prompt. Check its provenance
    /// without keeping another copy of the person's facts in every chat.
    private var memoryDigest: Data?
    private var needsRecordMigration = false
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
    /// The failed ones among them whose tool never started: the call was
    /// refused, or did not fit. Such a send surely sent nothing.
    private var refusedCalls: Set<Int> = []
    /// The chat's thinking choice for models that have a thinking switch:
    /// nil is the model's default.
    public private(set) var thinking: Bool?
    /// The areas of tools the chat has brought in (`find_tools`): each
    /// answer lists them again.
    var toolAreas: ToolAreasInUse { areasAfter.max { $0.key < $1.key }?.value ?? ToolAreasInUse() }
    /// The same by the stored message a change of them followed, so an answer
    /// written again starts with what its question had.
    private var areasAfter: [Int: ToolAreasInUse] = [:]
    /// The chat's answers' numbers for the metrics row, kept across a
    /// relaunch (`ChatViewModel` writes them when an answer ends).
    public internal(set) var stats: ChatStats?

    /// A review edited past its original question boundary. No part of
    /// this one user message grants permission to open a page.
    var editedReviewMessageID: UUID?

    /// Optional picker metadata for comparing the direct reply with the
    /// question. It never supplies personal links or tool permissions.
    var noteReview: NoteReviewIndex?

    /// Set only by the unedited Notes picker at Send. A retry rewinds the
    /// answer's comparison index but keeps the original question's scope.
    struct ExcerptQuestion: Codable, Hashable, Sendable {
        let chat: UUID
        let user: UUID
        let digest: Data
    }
    var excerptQuestion: ExcerptQuestion?

    struct Sent: Sendable, Hashable {
        var turns: [ChatTurn]
        /// Each tool's definition as canonical JSON.
        var tools: [String]
        var document: ChatRequestBuilder.Document?
    }

    public init() {}

    // MARK: Saving

    private enum CodingKeys: String, CodingKey {
        case events, sections, notes, knownMemory, memoryDigest, knownDate, requestCount, summary, reminders, toolResults,
             refusedCalls, thinking,
             toolAreas, stats, editedReviewMessageID, noteReview, excerptQuestion
    }

    /// The last request and a pending reason are not saved: after a
    /// relaunch nothing is cached to extend.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        events = try container.decode([Event].self, forKey: .events)
        sections = try container.decode([Section].self, forKey: .sections)
        notes = try container.decode([Int: [String]].self, forKey: .notes)
        memoryDigest = try container.decodeIfPresent(Data.self, forKey: .memoryDigest)
        knownDate = try container.decodeIfPresent(String.self, forKey: .knownDate)
        requestCount = try container.decode(Int.self, forKey: .requestCount)
        summary = try container.decodeIfPresent(Summary.self, forKey: .summary)
        reminders = try container.decodeIfPresent([Int: Int].self, forKey: .reminders) ?? [:]
        toolResults = try container.decodeIfPresent([Int: ToolResultMark].self, forKey: .toolResults) ?? [:]
        refusedCalls = (try? container.decodeIfPresent(Set<Int>.self, forKey: .refusedCalls)) ?? []
        thinking = try container.decodeIfPresent(Bool.self, forKey: .thinking)
        // Saved areas or numbers that no longer read are dropped, not the record.
        areasAfter = (try? container.decodeIfPresent([Int: ToolAreasInUse].self, forKey: .toolAreas)) ?? [:]
        stats = try? container.decodeIfPresent(ChatStats.self, forKey: .stats)
        editedReviewMessageID = try? container.decodeIfPresent(UUID.self, forKey: .editedReviewMessageID)
        noteReview = try? container.decodeIfPresent(NoteReviewIndex.self, forKey: .noteReview)
        excerptQuestion = try? container.decodeIfPresent(ExcerptQuestion.self, forKey: .excerptQuestion)
        // Older records copied the initial list into section snapshots and
        // appended corrections as notes. Even a compacted note survives in
        // the event log. Drop summaries too, as they may paraphrase a fact.
        if container.contains(.knownMemory) || sections.contains(where: { $0.kind == .memory })
            || notes.values.contains(where: { $0.contains(where: Self.isMemoryNote) })
            || events.contains(where: Self.containsMemory) {
            needsRecordMigration = true
            notes = notes.compactMapValues { values in
                let kept = values.filter { !Self.isMemoryNote($0) }
                return kept.isEmpty ? nil : kept
            }
            events = events.compactMap { event in
                switch event {
                case .sections(let snapshot): .sections(snapshot.filter { $0.kind != .memory })
                case .note(let text, _) where Self.isMemoryNote(text): nil
                default: event
                }
            }
            discardMemory()
        } else if let current = summary, current.prefixOnly != true {
            // Rebuild from the transcript on demand. The old summary could
            // otherwise reintroduce an answer after it has been regenerated.
            needsRecordMigration = true
            summary = nil
            knownDate = nil
            events.removeAll { if case .summary = $0 { true } else { false } }
            events.append(.rewrite(reason: "Rebuilding the summary from its original messages."))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(events, forKey: .events)
        try container.encode(sections.filter { $0.kind != .memory }, forKey: .sections)
        try container.encode(notes, forKey: .notes)
        try container.encodeIfPresent(memoryDigest, forKey: .memoryDigest)
        try container.encodeIfPresent(knownDate, forKey: .knownDate)
        try container.encode(requestCount, forKey: .requestCount)
        try container.encodeIfPresent(summary, forKey: .summary)
        if !reminders.isEmpty { try container.encode(reminders, forKey: .reminders) }
        if !toolResults.isEmpty { try container.encode(toolResults, forKey: .toolResults) }
        if !refusedCalls.isEmpty { try container.encode(refusedCalls, forKey: .refusedCalls) }
        try container.encodeIfPresent(thinking, forKey: .thinking)
        if !areasAfter.isEmpty { try container.encode(areasAfter, forKey: .toolAreas) }
        try container.encodeIfPresent(stats, forKey: .stats)
        try container.encodeIfPresent(editedReviewMessageID, forKey: .editedReviewMessageID)
        try container.encodeIfPresent(noteReview, forKey: .noteReview)
        try container.encodeIfPresent(excerptQuestion, forKey: .excerptQuestion)
    }

    /// The record saved as JSON, or nil if it cannot be.
    public var saved: Data? { try? JSONEncoder().encode(self) }

    /// A saved record, carrying on after a relaunch: logged as a rewrite,
    /// with notes and a summary past the chat's last stored message
    /// (`lastIndex`) dropped. Nil if `data` does not decode.
    static func restored(from data: Data?, lastIndex: Int) -> ChatRecord? {
        guard let data, var record = try? JSONDecoder().decode(ChatRecord.self, from: data) else { return nil }
        if lastIndex < 1 { record.noteReview = nil }
        record.notes = record.notes.filter { $0.key <= lastIndex }
        record.reminders = record.reminders.filter { $0.key <= lastIndex }
        record.toolResults = record.toolResults.filter { $0.key <= lastIndex }
        record.refusedCalls = record.refusedCalls.filter { $0 <= lastIndex }
        record.areasAfter = record.areasAfter.filter { $0.key <= lastIndex }
        if let through = record.summary?.through, through > lastIndex { record.summary = nil }
        record.events.append(.rewrite(reason: Self.restored))
        return record
    }

    /// Rewrites logged so far, in order.
    public var rewrites: [String] {
        events.compactMap { if case .rewrite(let reason) = $0 { reason } else { nil } }
    }

    // MARK: Changes

    static let memoryChanged = "Remembered facts changed."

    private static func isMemoryNote(_ text: String) -> Bool {
        text.hasPrefix("(What the person asks you to remember has changed. It is now:")
            || text == "(The person no longer asks you to remember anything about them.)"
    }

    private static func containsMemory(_ event: Event) -> Bool {
        switch event {
        case .sections(let snapshot): snapshot.contains { $0.kind == .memory }
        case .note(let text, _): isMemoryNote(text)
        default: false
        }
    }

    private static func digest(_ memory: String?) -> Data? {
        memory.map { Data(SHA256.hash(data: Data($0.utf8))) }
    }

    private mutating func discardMemory() {
        sections.removeAll { $0.kind == .memory }
        memoryDigest = nil
        lastRequest = nil
        pendingReason = nil
        summary = nil
        events.removeAll { if case .summary = $0 { true } else { false } }
        // A summary may have replaced the date note on a covered turn.
        knownDate = nil
        events.append(.rewrite(reason: Self.memoryChanged))
    }

    /// Called before a changed memory is committed to the store. Never
    /// rewrite a stored user message, assistant response or tool result.
    static func migrated(_ data: Data, currentMemory: String?) throws -> Data? {
        // An unreadable hidden record cannot be certified free of stale
        // copies. The chat can be rebuilt from its stored messages.
        guard var record = try? JSONDecoder().decode(Self.self, from: data) else { return nil }
        if let digest = record.memoryDigest, digest != Self.digest(currentMemory) {
            record.discardMemory()
        } else if !record.needsRecordMigration {
            return data
        }
        return try JSONEncoder().encode(record)
    }

    /// Rebuild the current section before any request, including a manual
    /// summary. A memory change deliberately breaks the old prompt prefix.
    mutating func refreshMemory(_ memory: String?) {
        guard !sections.isEmpty else { return }
        let digest = Self.digest(memory)
        if memoryDigest != digest {
            if memoryDigest != nil {
                discardMemory()
            } else {
                lastRequest = nil
                pendingReason = nil
                events.append(.rewrite(reason: Self.memoryChanged))
            }
            memoryDigest = digest
        }
        sections.removeAll { $0.kind == .memory }
        if let memory {
            let position = sections.firstIndex { $0.kind == .context } ?? sections.endIndex
            sections.insert(Section(kind: .memory, text: memory), at: position)
        }
    }

    mutating func prepare(base: String, tools: String?, memory: String?, context: [String],
                          date: String, anchor: Int?, restoring: Bool = false, currentQuestion: Bool = true) {
        var fresh = [Section(kind: .base, text: base)]
        if let tools { fresh.append(Section(kind: .tools, text: tools)) }
        fresh += context.map { Section(kind: .context, text: $0) }
        if sections.isEmpty {
            memoryDigest = Self.digest(memory)
            if restoring { events.append(.rewrite(reason: Self.restored)) }
            events.append(.sections(fresh))
        } else if sections.filter({ $0.kind != .memory }) != fresh {
            let reason = sections.first { $0.kind == .base } != fresh.first
                ? "The model changed." : Self.toolsChanged
            events.append(.rewrite(reason: reason))
            events.append(.sections(fresh))
        }
        sections = fresh
        refreshMemory(memory)
        // An idle estimate or another manual summary must leave the
        // completed tail, including any indexed file turn, as it was sent.
        if currentQuestion || summary == nil { noteDate(date, after: anchor) }
    }

    /// Older retries could add a second day to the same question. Only
    /// repair the generated clock in its notes, never the message or file.
    mutating func noteDate(_ date: String, after anchor: Int?) {
        guard let anchor, anchor > (summary?.through ?? -1) else { return }
        let count = notes[anchor]?.count
        notes[anchor]?.removeAll {
            $0 != date && $0.hasPrefix("(Today is ") && $0.hasSuffix(".)") && !$0.contains(where: \.isNewline)
        }
        if date == knownDate, notes[anchor]?.count == count {
            // A summary can replace the only clock for this day. Only an
            // app note still in the request counts, never the summary or file text.
            guard let through = summary?.through,
                  !notes.contains(where: { $0.key > through && $0.value.contains(date) }) else { return }
        }
        add(date, after: anchor)
        knownDate = date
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
    /// call still running at a stop finishes). `started`: whether its tool ran
    /// at all.
    mutating func markToolResult(_ mark: ToolResultMark, at index: Int, started: Bool = true) {
        toolResults[index] = mark
        if mark == .failed, !started { refusedCalls.insert(index) } else { refusedCalls.remove(index) }
    }

    /// Whether the call of the stored tool result `index` failed before its
    /// tool started.
    public func wasRefused(at index: Int) -> Bool { refusedCalls.contains(index) }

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

    /// The chat's areas of tools changed after the stored message `index`.
    mutating func use(_ areas: ToolAreasInUse, after index: Int) {
        areasAfter[index] = areas
    }

    /// Stored messages from `index` on were deleted.
    mutating func rewind(from index: Int) {
        if index <= 1 { noteReview = nil }
        notes = notes.filter { $0.key < index }
        reminders = reminders.filter { $0.key < index }
        toolResults = toolResults.filter { $0.key < index }
        refusedCalls = refusedCalls.filter { $0 < index }
        areasAfter = areasAfter.filter { $0.key < index }
        if let through = summary?.through, through >= index { summary = nil }
        events.append(.rewind(from: index))
    }

    /// Later requests show `text` in place of the stored messages up to
    /// index `through`; notes on those messages go with them.
    mutating func summarize(_ text: String, through: Int) {
        summary = Summary(text: text, through: through, prefixOnly: true)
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
    /// earlier, as a changed tool list, or as unexplained.
    mutating func sent(turns: [ChatTurn], tools: [String], document: ChatRequestBuilder.Document? = nil) {
        let request = Sent(turns: turns, tools: tools, document: document)
        if let last = lastRequest, !Self.extends(request, last), !explainedSinceLastRequest {
            let reason = pendingReason ?? (request.tools == last.tools ? Self.unexplained : Self.toolsChanged)
            events.append(.rewrite(reason: reason))
        }
        pendingReason = nil
        lastRequest = request
        requestCount += 1
        events.append(.request(requestCount))
    }

    /// Do not revive a pre-private render if privacy is toggled twice
    /// without a request in between. Keep the existing rewrite audit.
    mutating func forgetAttachmentRender() {
        lastRequest?.document = nil
    }

    /// A request beside the chat's own was sent (a summary): `turns` are
    /// the last request's, or its start, plus an instruction. The engine
    /// keeps what they share, so the next request is compared with the
    /// last one as before.
    mutating func sentAside() {
        requestCount += 1
        events.append(.aside(requestCount))
    }

    /// The reason logged when the tools a request lists changed.
    static let toolsChanged = "Tools were turned on or off."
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

    private var memoryObserver: (any NSObjectProtocol)?
    private var deferredMemory: (id: UUID, prompt: String?)?

    // Track the actual selected rows, including their original text. A later
    // addition can displace one from the next prompt without revoking it.
    private struct ReadFact: Hashable {
        let id: PersistentIdentifier
        let text: String

        init(_ item: MemoryItem) {
            id = item.persistentModelID
            text = item.text
        }
    }
    private var activeRead: (id: UUID, prompt: String?, facts: Set<ReadFact>)?

    private func enabledRows(in store: ConversationStore) -> [MemoryItem] {
        (try? MemoryStore(context: store.context).items().filter(\.isEnabled)) ?? []
    }

    func readMemory(in store: ConversationStore, for id: UUID) -> String? {
        let rows = enabledRows(in: store)
        let selected = ChatMemoryPrompt.selection(facts: rows.map(\.text))
        activeRead = (id, selected.text, Set(selected.indices.map { ReadFact(rows[$0]) }))
        return selected.text
    }

    isolated deinit {
        if let memoryObserver { NotificationCenter.default.removeObserver(memoryObserver) }
    }

    /// Synchronous with the main-actor write. A pending request must stop
    /// before it can issue another tool round using its old prompt.
    func observeMemory(in store: ConversationStore, reader: @escaping @MainActor () -> UUID?,
                       onChange: @escaping @MainActor (MemoryStore.Change, String?, String?) -> Void) {
        if let memoryObserver { NotificationCenter.default.removeObserver(memoryObserver) }
        let containerID = ObjectIdentifier(store.container)
        memoryObserver = NotificationCenter.default.addObserver(
            forName: MemoryStore.didChange, object: nil, queue: nil
        ) { [weak self, weak store] notification in
            guard notification.object as? ObjectIdentifier == containerID else { return }
            let change = MemoryStore.change(in: notification)
            MainActor.assumeIsolated {
                guard let self, let store else { return }
                let rows = self.enabledRows(in: store)
                let memory = ChatMemoryPrompt.text(facts: rows.map(\.text))
                let active = reader()
                let previous = active.flatMap { self.records[$0]?.sections.first { $0.kind == .memory }?.text }
                // Only defer a revocation alongside pending additions if
                // every row this answer read is still enabled and unchanged.
                let deferRefresh: Bool
                if case .addition = change {
                    deferRefresh = true
                } else if let read = self.activeRead, read.id == active, read.prompt == previous,
                          self.deferredMemory?.id == active, !read.facts.isEmpty {
                    deferRefresh = read.facts.isSubset(of: rows.lazy.map(ReadFact.init))
                } else {
                    deferRefresh = false
                }
                for id in Array(self.records.keys) {
                    if id == active {
                        self.deferredMemory = nil
                        // Never introduce a fact into an answer already running without it.
                        guard previous != nil else { continue }
                        if deferRefresh {
                            self.deferredMemory = (id, memory)
                            continue
                        }
                    }
                    self.records[id]?.refreshMemory(memory)
                }
                // Revocation still invalidates cached state.
                onChange(change, previous, deferRefresh ? previous : memory)
            }
        }
    }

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

    /// Reload the still-committed record, including any intervening memory
    /// invalidation. Never resurrect a stale in-memory prompt or attachment.
    func abandonRetry(in conversation: Conversation, store: ConversationStore) {
        let id = conversation.id
        let thinking = records[id]?.thinking
        remove(id)
        load(conversation)
        if records[id]?.thinking != thinking {
            update(id) { $0.setThinking(thinking) }
            save(conversation, in: store)
        }
    }

    /// Publish a new boundary only after the replacement has been saved.
    /// Keep both the last good summary and all original messages on failure.
    func commitSummary(_ text: String, through: Int, for conversation: Conversation,
                       in store: ConversationStore) throws {
        guard var next = records[conversation.id], !conversation.isDeleted,
              conversation.modelContext != nil else { throw ConversationStoreError.conversationDeleted }
        next.summarize(text, through: through)
        if store.isRetrying(conversation.id) {
            records[conversation.id] = next
            return
        }
        let data = try JSONEncoder().encode(next)
        let previous = conversation.recordJSON
        do {
            try store.update(conversation) { $0.recordJSON = data }
        } catch {
            conversation.recordJSON = previous
            throw error
        }
        records[conversation.id] = next
    }

    /// Publish only after a successful save. This optional index must
    /// never cause a completed answer to fail or replace a retry branch.
    func commitReview(_ review: NoteReviewIndex, for chat: Conversation, in store: ConversationStore) {
        guard var next = records[chat.id], next.editedReviewMessageID == nil,
              !store.isRetrying(chat.id), chat.isPrivate else { return }
        next.noteReview = review
        guard let data = next.saved else { return }
        let old = chat.recordJSON
        do {
            try store.update(chat) { $0.recordJSON = data }
            records[chat.id] = next
        } catch {
            chat.recordJSON = old
        }
    }

    func finishMemoryRead(in id: UUID) {
        if activeRead?.id == id { activeRead = nil }
        guard let pending = deferredMemory, pending.id == id else { return }
        deferredMemory = nil
        records[id]?.refreshMemory(pending.prompt)
    }

    /// A late tool receipt can save mid-answer. Sanitize the durable copy
    /// without changing the prompt used by the remaining tool rounds.
    func save(_ conversation: Conversation, in store: ConversationStore) {
        guard !store.isRetrying(conversation.id), var record = records[conversation.id] else { return }
        if let pending = deferredMemory, pending.id == conversation.id {
            record.refreshMemory(pending.prompt)
        }
        guard let data = record.saved, data != conversation.recordJSON else { return }
        try? store.update(conversation) { $0.recordJSON = data }
    }

    private var loaded: Set<UUID> = []

    func remove(_ id: UUID) {
        if activeRead?.id == id { activeRead = nil }
        if deferredMemory?.id == id { deferredMemory = nil }
        records[id] = nil
        loaded.remove(id)
    }
}
