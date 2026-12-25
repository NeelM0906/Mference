import Foundation
import SwiftData

/// Where a remembered fact came from (Settings > Memory, "where learned").
public enum MemorySource: Sendable, Hashable {
    /// Typed in Settings by the person.
    case manual
    /// Learned in a chat. The store looks the chat up itself: a private or
    /// missing chat never feeds memory, whatever the caller believes.
    case chat(id: UUID)
    /// An explicitly reviewed user message, never an assistant response.
    case message(id: UUID)
    /// Learned from mail; `label` describes it ("14 sent emails").
    case mail(id: UUID?, label: String)
    /// Learned from a confirmed scan.
    case scan(id: UUID, title: String)

    var kind: String {
        switch self {
        case .manual: "manual"
        case .chat: "chat"
        case .message: "message"
        case .mail: "mail"
        case .scan: "scan"
        }
    }

    var sourceID: UUID? {
        switch self {
        case .manual: nil
        case .chat(let id), .message(let id): id
        case .mail(let id, _): id
        case .scan(let id, _): id
        }
    }

    var label: String? {
        switch self {
        case .manual, .chat, .message: nil
        case .mail(_, let label): label
        case .scan(_, let title): title
        }
    }
}

/// What Mference remembers about the person, kept on this Mac (spec 4.4,
/// A4): add, edit, delete, switch off, and where each item was learned.
///
/// Private chats never feed memory: `learn(_:from:)` reads the chat's own
/// `isPrivate` and refuses private or unknown chats, and the chat store calls
/// `forget(learnedFrom:)` when a chat is made private or deleted, removing
/// what it taught. A fact the person switched off stays off: only adding it
/// by hand switches it on again.
@MainActor
public final class MemoryStore {
    /// Posted synchronously after the facts and affected records are durable.
    /// The payload identifies the kind of change without carrying memory text.
    static let didChange = Notification.Name("Mference.memoryRemovedOrReplaced")
    enum Change: Sendable {
        case addition
        case invalidation
        case replacement(book: ObjectIdentifier, chat: UUID)

        func requiresInterruption(book: ObjectIdentifier, chat: UUID,
                                  memoryUsed: String?, currentMemory: String?) -> Bool {
            guard let memoryUsed, memoryUsed != currentMemory else { return false }
            switch self {
            case .addition: return false
            case .invalidation: return true
            case .replacement(let owner, let id): return book != owner || chat != id
            }
        }
    }

    nonisolated static func change(in notification: Notification) -> Change {
        notification.userInfo?["change"] as? Change ?? .invalidation
    }

    private func publish(_ change: Change) {
        DocumentCache.clear()
        NotificationCenter.default.post(name: Self.didChange, object: ObjectIdentifier(context.container),
                                        userInfo: ["change": change])
    }

    public let context: ModelContext
    /// Held so an in-memory container lives as long as the store.
    private let container: ModelContainer?
    private var saveEnabled: @MainActor (ModelContext) throws -> Void = { try $0.save() }

    public init(context: ModelContext) {
        self.context = context
        self.container = nil
    }

    convenience init(context: ModelContext, saveEnabled: @escaping @MainActor (ModelContext) throws -> Void) {
        self.init(context: context)
        self.saveEnabled = saveEnabled
    }

    /// Uses the container's main context and keeps the container alive.
    public init(container: ModelContainer) {
        self.context = container.mainContext
        self.container = container
    }

    /// Validate the local sources before exposing a fact or its saved title.
    /// Older stores may contain rows that missed a privacy or deletion event.
    /// Reading the list never modifies those rows.
    public func items() throws -> [MemoryItem] {
        let rows = try context.fetch(FetchDescriptor<MemoryItem>(
            sortBy: [SortDescriptor(\.updatedAt, order: .reverse)])).filter { !$0.isDeleted }
        let chatIDs = rows.compactMap { $0.sourceKind == "chat" ? $0.sourceID : nil }
        let messageIDs = rows.compactMap { $0.sourceKind == "message" ? $0.sourceID : nil }
        let scanIDs = rows.compactMap { $0.sourceKind == "scan" ? $0.sourceID : nil }
        var chats = Set<UUID>()
        var messages = Set<UUID>()
        var scans = Set<UUID>()
        if !chatIDs.isEmpty {
            let matches = FetchDescriptor<Conversation>(predicate: #Predicate { chatIDs.contains($0.id) })
            chats = Set(try context.fetch(matches).filter { !$0.isPrivate && !$0.isDeleted }.map(\.id))
        }
        if !messageIDs.isEmpty {
            let matches = FetchDescriptor<StoredMessage>(predicate: #Predicate { messageIDs.contains($0.id) })
            for row in try context.fetch(matches) where Self.hasUserSource(row) {
                messages.insert(row.id)
            }
        }
        if !scanIDs.isEmpty {
            let matches = FetchDescriptor<ScanRecord>(predicate: #Predicate { scanIDs.contains($0.id) })
            scans = Set(try context.fetch(matches).filter { $0.isConfirmed && !$0.isDeleted }.map(\.id))
        }
        return rows.filter { item in
            switch item.sourceKind {
            case "chat": item.sourceID.map { chats.contains($0) } ?? false
            case "message": item.sourceID.map { messages.contains($0) } ?? false
            case "scan": item.sourceID.map { scans.contains($0) } ?? false
            case "manual", "mail": true
            default: false
            }
        }
    }

    /// The enabled facts, for the model's context.
    public func enabledFacts() throws -> [String] {
        try items().filter(\.isEnabled).map(\.text)
    }

    public func count() throws -> Int {
        try items().count
    }

    /// Adds a fact the person typed. Returns the existing item when the same
    /// fact (ignoring case and surrounding spaces) is already remembered.
    @discardableResult
    public func add(_ text: String, now: Date = .now) throws -> MemoryItem? {
        try insert(text, source: .manual, now: now)
    }

    /// Remembers a fact the app learned. Returns nil, and stores nothing,
    /// for a private or unknown chat, an empty fact, or a fact the person
    /// switched off. A fact already remembered keeps its original source.
    @discardableResult
    public func learn(_ text: String, from source: MemorySource, now: Date = .now) throws -> MemoryItem? {
        var label = source.label
        switch source {
        case .chat(let id):
            let match = FetchDescriptor<Conversation>(predicate: #Predicate { $0.id == id })
            guard let conversation = try context.fetch(match).first,
                  !conversation.isDeleted, !conversation.isPrivate else { return nil }
            label = conversation.title
        case .message(let id):
            guard let row = try ordinaryMessage(id: id), let chat = row.conversation else { return nil }
            label = chat.title
        case .scan(let id, _):
            let match = FetchDescriptor<ScanRecord>(predicate: #Predicate { $0.id == id })
            guard let scan = try context.fetch(match).first, !scan.isDeleted, scan.isConfirmed else { return nil }
            label = scan.title
        case .manual, .mail: break
        }
        return try insert(text, source: source, label: label, now: now)
    }

    private func insert(_ text: String, source: MemorySource, label: String? = nil,
                        now: Date) throws -> MemoryItem? {
        let trimmed = Self.normalized(text)
        guard !trimmed.isEmpty else { return nil }
        guard ChatMemoryPrompt.text(facts: [trimmed]) != nil else { throw EditError.tooLong }
        let key = trimmed.lowercased()
        if let existing = try items().first(where: { $0.text.lowercased() == key }) {
            // Only the person turns a switched-off fact back on.
            guard source == .manual else { return existing.isEnabled ? existing : nil }
            if !existing.isEnabled {
                try updateFact(existing, text: existing.text, enabled: true, now: now)
            }
            return existing
        }
        let item = MemoryItem(text: trimmed, sourceKind: source.kind, sourceID: source.sourceID,
                              sourceLabel: label ?? source.label, createdAt: now)
        let id = item.id
        context.insert(item)
        do {
            try saveFactChange(.addition)
        } catch {
            // A failed explicit save must not appear later through autosave.
            context.delete(item)
            // Refresh the writer without rolling back independent pending edits.
            _ = try? context.fetch(FetchDescriptor<MemoryItem>(predicate: #Predicate { $0.id == id }))
            throw error
        }
        return item
    }

    public enum EditError: LocalizedError, Equatable {
        case duplicate, unavailable, tooLong

        public var errorDescription: String? {
            switch self {
            case .duplicate: "This memory already exists. Edit the other memory or choose different wording."
            case .unavailable: "This memory is no longer available."
            case .tooLong: "Shorten this memory so it fits in a chat."
            }
        }
    }

    /// Keep the original source binding so later revocation still applies.
    public func edit(_ item: MemoryItem, text: String, now: Date = .now) throws {
        let visible = try items()
        guard visible.contains(where: { $0 === item }) else { throw EditError.unavailable }
        let trimmed = Self.normalized(text)
        guard !trimmed.isEmpty else { return try delete(item) }
        guard ChatMemoryPrompt.text(facts: [trimmed]) != nil else { throw EditError.tooLong }
        guard item.text != trimmed else { return }
        let key = trimmed.lowercased()
        guard !visible.contains(where: { $0 !== item && $0.text.lowercased() == key }) else {
            throw EditError.duplicate
        }
        try updateFact(item, text: trimmed, enabled: item.isEnabled, now: now)
    }

    public func setEnabled(_ item: MemoryItem, _ enabled: Bool, now: Date = .now) throws {
        guard try items().contains(where: { $0 === item }) else { throw EditError.unavailable }
        guard item.isEnabled != enabled else { return }
        try updateFact(item, text: item.text, enabled: enabled, now: now)
    }

    private func updateFact(_ item: MemoryItem, text: String, enabled: Bool, now: Date) throws {
        let previous = (text: item.text, enabled: item.isEnabled, date: item.updatedAt)
        item.text = text
        item.isEnabled = enabled
        item.updatedAt = now
        do {
            if previous.enabled { try saveFactChange(.invalidation) }
            else if enabled { try saveFactChange(.addition, enabling: true) }
            else { try context.save() } // Editing a paused item cannot change a prompt.
        } catch {
            item.text = previous.text
            item.isEnabled = previous.enabled
            item.updatedAt = previous.date
            throw error
        }
    }

    public func delete(_ item: MemoryItem) throws {
        guard item.modelContext === context, !item.isDeleted else { throw EditError.unavailable }
        try deleteFacts([item])
    }

    /// Removes everything learned from one chat, mail or scan; returns how
    /// many items went. The chat store calls it when a chat is made private
    /// or deleted.
    @discardableResult
    public func forget(learnedFrom id: UUID) throws -> Int {
        let matches = try context.fetch(FetchDescriptor<MemoryItem>()).filter { $0.sourceID == id }
        try deleteFacts(matches)
        return matches.count
    }

    // The conversation transaction owns rollback. Never flush its staged
    // row deletions before the replacement and memory cleanup are both ready.
    @discardableResult
    func forget(learnedFrom id: UUID? = nil, includingMessages messageIDs: Set<UUID>,
                change: Change = .invalidation, afterCommit: () -> Void = {}) throws -> Int {
        let matches = try context.fetch(FetchDescriptor<MemoryItem>()).filter { item in
            guard let source = item.sourceID else { return false }
            return source == id || (item.sourceKind == "message" && messageIDs.contains(source))
        }
        try saveRemoval(matches, change: change, afterCommit: afterCommit)
        return matches.count
    }

    public func deleteAll() throws {
        try deleteFacts(context.fetch(FetchDescriptor<MemoryItem>()))
    }

    private func deleteFacts(_ matches: [MemoryItem]) throws {
        guard !matches.isEmpty else { return }
        if context.hasChanges { try context.save() }
        do {
            try saveRemoval(matches, change: .invalidation, afterCommit: {})
        } catch {
            context.rollback()
            // On macOS 26 the first read after a rollback still gives the
            // rejected state: the next try would find nothing to delete.
            _ = try? context.fetch(FetchDescriptor<MemoryItem>())
            throw error
        }
    }

    private func saveRemoval(_ matches: [MemoryItem], change: Change, afterCommit: () -> Void) throws {
        let affectsPrompt = matches.contains(where: \.isEnabled)
        for item in matches { context.delete(item) }
        if !matches.isEmpty { try migrateChatRecords() }
        else { try context.save() } // Also commits a replacement with no matching fact.
        afterCommit()
        if affectsPrompt { publish(change) }
        else if !matches.isEmpty { DocumentCache.clear() }
    }

    /// Includes chats that have never been opened in this process. This is
    /// also the idempotent migration for old recordJSON on app launch.
    func migrateChatRecords() throws {
        try saveRewrittenRecords {
            if context.hasChanges { try context.save() }
        }
    }

    private func saveFactChange(_ change: Change, enabling: Bool = false) throws {
        try saveRewrittenRecords {
            if enabling { try saveEnabled(context) }
            else { try context.save() }
        }
        publish(change)
    }

    // Rollback alone can leave the live record showing an uncommitted
    // rewrite. Restore its exact previous bytes, including independent edits.
    private func saveRewrittenRecords(_ save: () throws -> Void) throws {
        var previous: [(Conversation, Data)] = []
        do {
            try rewriteRecords { previous.append(($0, $1)) }
            try save()
        } catch {
            for (chat, data) in previous { chat.recordJSON = data }
            throw error
        }
    }

    private func rewriteRecords(_ beforeChange: (Conversation, Data) -> Void) throws {
        let memory = ChatMemoryPrompt.text(facts: try enabledFacts())
        let records = FetchDescriptor<Conversation>(predicate: #Predicate { $0.recordJSON != nil })
        for chat in try context.fetch(records) where !chat.isDeleted {
            guard let data = chat.recordJSON else { continue }
            let sanitized = try ChatRecord.migrated(data, currentMemory: memory)
            if sanitized != data {
                beforeChange(chat, data)
                chat.recordJSON = sanitized
            }
        }
    }

    /// "From chat, Sep 10", "From Mail, Sep 14", "Added by you, Sep 2".
    public static func whereLearned(_ item: MemoryItem, locale: Locale = .current,
                                    timeZone: TimeZone = .current) -> String {
        let style = Date.FormatStyle(locale: locale, calendar: Calendar(identifier: .gregorian), timeZone: timeZone)
            .month(.abbreviated).day()
        let date = item.createdAt.formatted(style)
        let origin = switch item.sourceKind {
        case "chat", "message": "From chat"
        case "mail": "From Mail"
        case "scan": "From a scan"
        default: "Added by you"
        }
        return "\(origin), \(date)"
    }

    /// The label is a snapshot. A chat can be renamed after the fact was saved.
    public static func provenance(_ item: MemoryItem) -> String {
        let origin = whereLearned(item)
        guard item.sourceKind != "manual", let label = item.sourceLabel else { return origin }
        let text = normalized(label)
        guard !text.isEmpty else { return origin }
        return "\(origin) · Saved source “\(text)”"
    }

    static func normalized(_ text: String) -> String {
        text.split(whereSeparator: \.isNewline).joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
