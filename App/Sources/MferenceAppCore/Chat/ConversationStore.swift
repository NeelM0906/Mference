import Foundation
import SwiftData

/// The chat's view of the SwiftData store. Every message is inserted and
/// saved the moment it is final, so a crash in the engine loses at most the
/// answer being streamed (spec 13).
@MainActor
public final class ConversationStore {
    public let context: ModelContext
    /// A context does not keep its container alive, and SwiftData traps when
    /// a context outlives it; the store holds it for as long as it is used.
    public let container: ModelContainer

    public init(context: ModelContext) {
        self.context = context
        self.container = context.container
    }

    public convenience init(container: ModelContainer) {
        self.init(context: container.mainContext)
    }

    // MARK: Conversations

    /// Every conversation, most recently updated first.
    public func conversations() throws -> [Conversation] {
        try context.fetch(FetchDescriptor<Conversation>(
            sortBy: [SortDescriptor(\.updatedAt, order: .reverse)]))
    }

    public func conversation(id: UUID) throws -> Conversation? {
        var descriptor = FetchDescriptor<Conversation>(predicate: #Predicate { $0.id == id })
        descriptor.fetchLimit = 1
        return try context.fetch(descriptor).first
    }

    @discardableResult
    public func createConversation(model: AppModel, webEnabled: Bool = false, isPrivate: Bool = false,
                                   now: Date = .now) throws -> Conversation {
        let conversation = Conversation(createdAt: now, modelRawValue: model.rawValue,
                                        webEnabled: webEnabled, isPrivate: isPrivate)
        context.insert(conversation)
        try context.save()
        return conversation
    }

    public func update(_ conversation: Conversation, _ change: (Conversation) -> Void) throws {
        // Older private chats may still have hidden facts. Remove them in the
        // same save as either privacy transition so they cannot become visible.
        try commitChatChange(conversation) {
            let wasPrivate = conversation.isPrivate
            change(conversation)
            if conversation.isPrivate != wasPrivate {
                try saveRemovingSources(chatID: conversation.id, messageIDs: Set(conversation.messages.map(\.id)))
            } else {
                try context.save()
            }
        }
    }

    /// Memory cleanup can change several records or throw during the initial
    /// fetch. Keep earlier edits outside the rollback, as in appendReply.
    private func commitChatChange<Value>(_ conversation: Conversation, insertingMessage: Bool = false,
                                         _ change: () throws -> Value) throws -> Value {
        guard conversation.modelContext === context, !conversation.isDeleted else {
            throw ConversationStoreError.conversationDeleted
        }
        if context.hasChanges { try context.save() }
        let id = conversation.id
        let previousMessages = insertingMessage ? conversation.messages : nil
        do {
            return try change()
        } catch {
            // On macOS 26 a failed insert can leave the inverse pointing
            // at an invalid temporary ID. Restore the parent from the
            // committed rows without reading or deleting the failed child.
            if let previousMessages {
                conversation.messages = previousMessages
                context.processPendingChanges()
            }
            context.rollback()
            // After a failed disk save, the in-memory relationship can look
            // restored while the writer still holds an uncommitted message.
            // Re-read on this context before it can save a partial reply.
            _ = try? self.conversation(id: id)
            throw error
        }
    }

    /// An uncommitted question must never be saved by the next chat edit.
    /// Reply retries own a separate transaction that rewinds a saved branch.
    func appendQuestion(to conversation: Conversation, content: String, now: Date,
                        configure: (StoredMessage) throws -> Void) throws -> StoredMessage {
        try append(to: conversation, role: .user, content: content, now: now, configure: configure)
    }

    func setPrivacy(_ value: Bool, in conversation: Conversation, replacingRecord: Data?) throws {
        try update(conversation) {
            if let replacingRecord { $0.recordJSON = replacingRecord }
            $0.isPrivate = value
        }
    }

    public func delete(_ conversation: Conversation) throws {
        try commitChatChange(conversation) {
            let id = conversation.id
            let messageIDs = Set(conversation.messages.map(\.id))
            context.delete(conversation)
            try saveRemovingSources(chatID: id, messageIDs: messageIDs)
        }
    }

    // MemoryStore saves the source change together with any linked facts and
    // rewritten records. It clears the document cache itself when facts existed.
    private func saveRemovingSources(chatID: UUID? = nil, messageIDs: Set<UUID>,
                                     change: MemoryStore.Change = .invalidation,
                                     afterCommit: () -> Void = {}) throws {
        let removed = try MemoryStore(context: context).forget(
            learnedFrom: chatID, includingMessages: messageIDs, change: change, afterCommit: afterCommit)
        if removed == 0 { DocumentCache.clear() }
    }

    // MARK: Messages

    /// The old suffix stays on disk while a retry runs. Only this chat's
    /// runner sees the shortened history and can commit the replacement.
    private struct Retry {
        let first: Int
        let ids: [UUID]
        let resumingGathered: Bool
    }
    private var retries: [UUID: Retry] = [:]

    func beginRetry(in conversation: Conversation, from index: Int, resumingGathered: Bool = false) {
        let rows = conversation.orderedMessages
        guard rows.last.map({ $0.index >= index }) == true else { return }
        retries[conversation.id] = Retry(first: index, ids: rows.map(\.id), resumingGathered: resumingGathered)
    }

    func isRetrying(_ id: UUID) -> Bool { retries[id] != nil }

    /// Regenerating can replace several tool turns as well as the final
    /// answer. Keep that whole suffix if no new answer was written.
    func retryHasAnswer(in conversation: Conversation) -> Bool {
        guard let retry = retries[conversation.id] else { return false }
        return conversation.messages.contains {
            $0.index >= retry.first && $0.role == .assistant && $0.toolCalls.isEmpty
                && !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
    }

    /// Only "Answer from what it read" can move an empty stopped row to
    /// "Answer now". Never discard a saved answer or a longer retry suffix.
    func resumedSearch(in conversation: Conversation) -> StoredMessage? {
        guard let retry = retries[conversation.id], retry.resumingGathered,
              let last = conversation.orderedMessages.last, last.index == retry.first,
              last.role == .assistant, last.finish == .cancelled, last.toolCalls.isEmpty,
              last.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              last.steps.contains(where: { $0.kind != .elapsed }) else { return nil }
        return last
    }

    func history(in conversation: Conversation) -> [StoredMessage] {
        let rows = conversation.orderedMessages
        guard let retry = retries[conversation.id] else { return rows }
        return rows.filter { $0.index < retry.first }
    }

    func abandonRetry(_ id: UUID) -> Bool {
        retries.removeValue(forKey: id) != nil
    }

    /// A saved stream fragment, tool call or steered message starts a new
    /// branch. Replace the old suffix and rewind its record in one save.
    @discardableResult
    func appendReply(to conversation: Conversation, role: ChatTurn.Role, content: String,
                     reasoning: String? = nil, model: AppModel? = nil, now: Date,
                     records: ChatRecordBook, configure: (StoredMessage) -> Void = { _ in }) throws -> StoredMessage {
        guard let retry = retries[conversation.id] else {
            return try append(to: conversation, role: role, content: content, reasoning: reasoning,
                              model: model, now: now, configure: configure)
        }
        let rows = conversation.orderedMessages
        guard conversation.modelContext != nil, !conversation.isDeleted, rows.map(\.id) == retry.ids else {
            throw ConversationStoreError.conversationDeleted
        }
        let record = try records[conversation.id].map { try JSONEncoder().encode($0) }
        let removed = rows.filter { $0.index >= retry.first }
        let messageIDs = Set(removed.map(\.id))
        return try commitChatChange(conversation, insertingMessage: true) {
            for row in removed { context.delete(row) }
            conversation.recordJSON = record
            let saved = try stageMessage(to: conversation, role: role, content: content, reasoning: reasoning,
                                         model: model, now: now) {
                $0.index = retry.first
                configure($0)
            }
            let id = conversation.id
            try saveRemovingSources(messageIDs: messageIDs,
                                    change: .replacement(book: ObjectIdentifier(records), chat: id)) {
                // Synchronous observers must see the committed branch.
                retries[id] = nil
            }
            return saved
        }
    }

    /// Appends a final message and saves at once.
    @discardableResult
    public func append(to conversation: Conversation, role: ChatTurn.Role, content: String,
                       reasoning: String? = nil, model: AppModel? = nil, now: Date = .now,
                       configure: (StoredMessage) throws -> Void = { _ in }) throws -> StoredMessage {
        try commitChatChange(conversation, insertingMessage: true) {
            let message = try stageMessage(to: conversation, role: role, content: content, reasoning: reasoning,
                                           model: model, now: now, configure: configure)
            try context.save()
            return message
        }
    }

    private func stageMessage(to conversation: Conversation, role: ChatTurn.Role, content: String,
                              reasoning: String?, model: AppModel?, now: Date,
                              configure: (StoredMessage) throws -> Void) throws -> StoredMessage {
        guard conversation.modelContext != nil, !conversation.isDeleted else {
            throw ConversationStoreError.conversationDeleted
        }
        let next = (conversation.messages.map(\.index).max() ?? -1) + 1
        let message = StoredMessage(index: next, role: role, content: content,
                                    reasoning: reasoning?.isEmpty == true ? nil : reasoning,
                                    modelRawValue: model?.rawValue, createdAt: now)
        try configure(message)
        context.insert(message)
        conversation.messages.append(message)
        conversation.updatedAt = now
        if role == .user, conversation.title == Conversation.defaultTitle {
            conversation.title = Self.title(from: content)
            // Files sent without a message: the first file names the chat.
            if conversation.title == Conversation.defaultTitle, let file = message.attachments.first {
                conversation.title = Self.title(from: file.filename)
            }
        }
        return message
    }

    /// Permanent removal only. A staged retry keeps the committed source rows.
    public func deleteMessages(in conversation: Conversation, from index: Int) throws {
        try commitChatChange(conversation) {
            let removed = conversation.messages.filter { $0.index >= index }
            let messageIDs = Set(removed.map(\.id))
            for message in removed { context.delete(message) }
            try saveRemovingSources(messageIDs: messageIDs)
        }
    }

    /// The history sent to the model, in order, reasoning included (engine
    /// contract). Tool calls and tool results of earlier answers are left
    /// out: their page text would grow the history without bound, and their
    /// source numbers restart with each answer. Earlier answers also lose
    /// their "[n]" markers for the same reason. The answer being written keeps
    /// all of its tool turns. A user message's attachments are written into
    /// its turn (`ChatAttachment.modelContent`): the newest message's files get
    /// the model's full attachment budget, earlier ones a quarter of it.
    /// With `seesImages` (Quick or Deep with image understanding), a user
    /// message's pictures also go along as pixels, in every turn, so prompt
    /// reuse holds across the chat; their text stays in the turn too.
    public func turns(for conversation: Conversation, seesImages: Bool = false) -> [ChatTurn] {
        let ordered = history(in: conversation)
        let lastUser = ordered.lastIndex { $0.role == .user } ?? -1
        let model = conversation.model
        return ordered.enumerated().compactMap { offset, message in
            if message.role == .user, message.attachmentsJSON != nil {
                var turn = message.turn
                let budget = offset == lastUser ? ChatAttachment.characterBudget(for: model)
                                                : ChatAttachment.earlierCharacterBudget(for: model)
                let attachments = message.attachments
                let rendered = ChatAttachment.renderedContent(
                    message: message.content, attachments: attachments, budget: budget, seesImages: seesImages)
                turn.content = rendered.content
                turn.hasPartialFileText = rendered.partial
                if seesImages { turn.images = ChatAttachment.images(of: attachments) }
                return turn
            }
            guard offset < lastUser else { return message.turn }
            switch message.role {
            case .tool:
                return nil
            case .assistant where !message.toolCalls.isEmpty:
                return nil
            case .assistant:
                var turn = message.turn
                let numbers = Set(message.citations.map(\.number))
                if !numbers.isEmpty, let content = turn.content {
                    turn.content = CitationMarkers.segments(content, valid: numbers).compactMap {
                        if case .text(let text) = $0 { return text }
                        return nil
                    }.joined()
                }
                return turn
            default:
                return message.turn
            }
        }
    }

    /// Enabled memory items, for the sidebar card.
    /// The enabled memories, newest change first, for the model's context.
    public func rememberedFacts() -> [String] {
        (try? MemoryStore(context: context).enabledFacts()) ?? []
    }

    public func rememberedCount() -> Int {
        rememberedFacts().count
    }

    // MARK: Titles

    /// A provisional title from the first message: its first line, at most
    /// about six words. (Apple's model may retitle later, L12.)
    nonisolated public static func title(from text: String) -> String {
        let line = text.split(whereSeparator: \.isNewline).first.map(String.init) ?? text
        let words = line.split(whereSeparator: \.isWhitespace)
        guard !words.isEmpty else { return Conversation.defaultTitle }
        var title = words.prefix(6).joined(separator: " ")
        if title.count > 48 { title = String(title.prefix(47)) + "…" }
        else if words.count > 6 { title += "…" }
        return title
    }
}

public enum ConversationStoreError: Error, Sendable, Hashable {
    /// The chat was deleted while something was still writing to it.
    case conversationDeleted
}

extension Conversation {
    /// The schema's default title; replaced by the first message.
    public static let defaultTitle = "New chat"
}

/// Sidebar grouping (mockup 02: Today, then earlier chats; Private last).
public struct ConversationGroups: Sendable, Hashable {
    public struct Row: Sendable, Hashable, Identifiable {
        public var id: UUID
        public var title: String
        public var updatedAt: Date
        public var isPrivate: Bool

        public init(id: UUID, title: String, updatedAt: Date, isPrivate: Bool) {
            self.id = id
            self.title = title
            self.updatedAt = updatedAt
            self.isPrivate = isPrivate
        }
    }

    public struct Group: Sendable, Hashable, Identifiable {
        public var title: String
        public var rows: [Row]
        public var isPrivate: Bool
        public var id: String { title }
    }

    public var groups: [Group]

    public init(rows: [Row], now: Date = .now, calendar: Calendar = .current) {
        let shared = rows.filter { !$0.isPrivate }.sorted { $0.updatedAt > $1.updatedAt }
        let startOfToday = calendar.startOfDay(for: now)
        let startOfWeek = calendar.date(byAdding: .day, value: -7, to: startOfToday) ?? startOfToday
        let today = shared.filter { $0.updatedAt >= startOfToday }
        let week = shared.filter { $0.updatedAt < startOfToday && $0.updatedAt >= startOfWeek }
        let earlier = shared.filter { $0.updatedAt < startOfWeek }
        let privateRows = rows.filter(\.isPrivate).sorted { $0.updatedAt > $1.updatedAt }
        groups = [
            Group(title: "Today", rows: today, isPrivate: false),
            Group(title: "Previous 7 days", rows: week, isPrivate: false),
            Group(title: "Earlier", rows: earlier, isPrivate: false),
            Group(title: "Private", rows: privateRows, isPrivate: true),
        ].filter { !$0.rows.isEmpty }
    }
}
