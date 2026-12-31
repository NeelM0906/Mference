import CoreData
import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Synchronization
import Testing

// Keep both the configuration and its fault local to a single test container.
private final class SelectionFault71: Sendable {
    enum Failure: Error { case rejectedSelection }
    private struct State: Sendable {
        var target: PersistentIdentifier?
        var rejectMemoryFetch = false
        var messageSavesBeforeFailure: Int?
        var rejected = 0
    }
    private let state = Mutex(State())
    var count: Int { state.withLock { $0.rejected } }
    func arm(_ target: PersistentIdentifier) { state.withLock { $0.target = target } }
    func rejectNextMemoryFetch() { state.withLock { $0.rejectMemoryFetch = true } }
    func checkMemoryFetch() throws {
        let reject = state.withLock { state -> Bool in
            guard state.rejectMemoryFetch else { return false }
            state.rejectMemoryFetch = false
            state.rejected += 1
            return true
        }
        if reject { throw Failure.rejectedSelection }
    }
    func rejectMessageSave(after count: Int) {
        state.withLock { $0.messageSavesBeforeFailure = count }
    }
    func shouldReject(insertingMessage: Bool, modified: [PersistentIdentifier]) -> Bool {
        state.withLock { state -> Bool in
            if let left = state.messageSavesBeforeFailure {
                guard insertingMessage else { return false }
                if left > 0 {
                    state.messageSavesBeforeFailure = left - 1
                    return false
                }
                state.messageSavesBeforeFailure = nil
                state.rejected += 1
                return true
            }
            guard let target = state.target, modified.contains(target) else { return false }
            state.target = nil
            state.rejected += 1
            return true
        }
    }
}

/// The retry tests need SwiftData's actual relationship and rollback behavior.
/// Make only this fixture's temporary disk store read-only for the matching save.
/// The next save must succeed through the very same context and object references.
@MainActor
private final class SelectionDisk71 {
    private let directory = URL.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
    let store: ConversationStore
    private let database: NSPersistentStore
    private var observer: (any NSObjectProtocol)?

    init(fault: SelectionFault71) throws {
        let url = directory.appending(path: "chat.store")
        // Observe only during synchronous creation of the disposable store.
        final class Capture: @unchecked Sendable { var database: NSPersistentStore? }
        let capture = Capture()
        let token = NotificationCenter.default.addObserver(forName: .NSPersistentStoreCoordinatorStoresDidChange,
                                                            object: nil, queue: nil) { note in
            guard let added = note.userInfo?[NSAddedPersistentStoresKey] as? [NSPersistentStore],
                  let matching = added.first(where: { $0.url == url }) else { return }
            capture.database = matching
        }
        defer { NotificationCenter.default.removeObserver(token) }
        store = ConversationStore(container: try AppModelContainer.make(at: url))
        database = try #require(capture.database)
        let owner = ObjectIdentifier(store.context)
        observer = NotificationCenter.default.addObserver(forName: ModelContext.willSave, object: nil, queue: nil) {
            [weak self] notice in
            guard let writer = notice.object as? ModelContext, ObjectIdentifier(writer) == owner else { return }
            MainActor.assumeIsolated {
                guard let self else { return }
                let context = self.store.context
                self.database.isReadOnly = fault.shouldReject(
                    insertingMessage: context.insertedModelsArray.contains { $0 is StoredMessage },
                    modified: (context.changedModelsArray + context.deletedModelsArray).map(\.persistentModelID))
            }
        }
    }

    isolated deinit {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        try? FileManager.default.removeItem(at: directory)
    }
}

private final class SelectionStore71: DataStore {
    typealias Snapshot = DefaultSnapshot

    struct Configuration: DataStoreConfiguration {
        typealias Store = SelectionStore71
        let name = "Selection-" + UUID().uuidString
        var schema: Schema?
        let fault: SelectionFault71
        static func == (lhs: Self, rhs: Self) -> Bool { lhs.name == rhs.name }
        func hash(into hasher: inout Hasher) { hasher.combine(name) }
    }

    let configuration: Configuration
    // ModelContainer owns this single, per-fixture store. Never instantiate
    // DefaultStore outside its container. Only committed snapshots are shared.
    private let rows = Mutex<[PersistentIdentifier: Snapshot]>([:])
    var identifier: String { configuration.name }
    let schema: Schema

    init(_ configuration: Configuration, migrationPlan: (any SchemaMigrationPlan.Type)?) throws {
        guard let schema = configuration.schema else { throw DataStoreError.unsupportedFeature }
        self.configuration = configuration
        self.schema = schema
    }

    func save(_ request: DataStoreSaveChangesRequest<Snapshot>) throws -> DataStoreSaveChangesResult<Snapshot> {
        let message = Schema.entityName(for: StoredMessage.self)
        if configuration.fault.shouldReject(
            insertingMessage: request.inserted.contains { $0.persistentIdentifier.entityName == message },
            modified: (request.updated + request.deleted).map(\.persistentIdentifier)) {
            throw SelectionFault71.Failure.rejectedSelection
        }
        // Allocate every permanent ID before copying either side of a relationship.
        var ids: [PersistentIdentifier: PersistentIdentifier] = [:]
        for row in request.inserted {
            let old = row.persistentIdentifier
            ids[old] = try PersistentIdentifier.identifier(for: identifier, entityName: old.entityName,
                                                           primaryKey: UUID().uuidString)
        }
        // SwiftData must roll back to the same permanent relationship IDs
        // a fresh reader gets, including a parent's newly inserted children.
        var saved: [PersistentIdentifier: Snapshot] = [:]
        for row in request.inserted + request.updated {
            let id = ids[row.persistentIdentifier] ?? row.persistentIdentifier
            saved[id] = row.copy(persistentIdentifier: id, remappedIdentifiers: ids)
        }
        for row in request.deleted { saved.removeValue(forKey: row.persistentIdentifier) }
        rows.withLock { committed in
            committed.merge(saved) { _, replacement in replacement }
            for row in request.deleted { committed.removeValue(forKey: row.persistentIdentifier) }
        }
        return DataStoreSaveChangesResult(for: identifier, remappedIdentifiers: ids,
                                          snapshotsToReregister: saved)
    }

    func fetch<T: PersistentModel>(_ request: DataStoreFetchRequest<T>) throws -> DataStoreFetchResult<T, Snapshot> {
        let descriptor = request.descriptor
        // SwiftData evaluates expressions on materialized models.
        if descriptor.predicate != nil { throw DataStoreError.preferInMemoryFilter }
        if !descriptor.sortBy.isEmpty { throw DataStoreError.preferInMemorySort }
        let entity = Schema.entityName(for: T.self)
        if entity == Schema.entityName(for: MemoryItem.self) { try configuration.fault.checkMemoryFetch() }
        let committed = rows.withLock { $0 }
        let matches = committed.values.filter { $0.persistentIdentifier.entityName == entity }
        // A deferred ID predicate may still carry fetchLimit = 1. Supply every
        // candidate for SwiftData to filter. This fixture never requests pages.
        return DataStoreFetchResult(descriptor: descriptor, fetchedSnapshots: matches,
                                    relatedSnapshots: committed.filter { $0.key.entityName != entity })
    }

    func cachedSnapshots(for ids: [PersistentIdentifier], editingState: EditingState) throws -> [PersistentIdentifier: Snapshot] {
        let keys = Set(ids)
        return rows.withLock { $0.filter { keys.contains($0.key) } }
    }
}

@MainActor
@Suite struct SelectionDurability71Tests {
    @MainActor private final class Fixture {
        let fault = SelectionFault71()
        let store: ConversationStore

        private let disk: SelectionDisk71?

        init(custom: Bool = false) throws {
            if custom {
                disk = nil
                let schema = Schema(versionedSchema: MferenceCurrentSchema.self)
                let config = SelectionStore71.Configuration(schema: schema, fault: fault)
                store = ConversationStore(container: try ModelContainer(for: schema, configurations: [config]))
            } else {
                let disk = try SelectionDisk71(fault: fault)
                self.disk = disk
                store = disk.store
            }
            store.context.autosaveEnabled = false
        }

        func persisted(_ id: UUID) throws -> AppModel? {
            let reader = ConversationStore(context: ModelContext(store.container))
            return try reader.conversation(id: id)?.model
        }
    }

    private func onMemoryCommit(_ store: ConversationStore,
                                _ changed: @escaping @MainActor () -> Void) -> any NSObjectProtocol {
        let container = ObjectIdentifier(store.container)
        return NotificationCenter.default.addObserver(forName: MemoryStore.didChange, object: nil, queue: nil) { note in
            guard note.object as? ObjectIdentifier == container else { return }
            MainActor.assumeIsolated { changed() }
        }
    }

    @Test(arguments: ["question", "answer", "receipt"])
    func rejectedMessageIsAbsentAfterTheNextSave(_ kind: String) throws {
        let f = try Fixture()
        let store = f.store
        let chat = try store.createConversation(model: .gemma4_12b)
        let id = chat.id
        let original = try store.append(to: chat, role: .user, content: "Earlier")
        f.fault.rejectMessageSave(after: 0)
        var rejected = false
        do {
            switch kind {
            case "question":
                _ = try store.appendQuestion(to: chat, content: "Rejected", now: .now) { _ in }
            case "answer":
                try store.appendReply(to: chat, role: .assistant, content: "Rejected", now: .now,
                                      records: ChatRecordBook())
            default:
                try store.append(to: chat, role: .tool, content: "Rejected") { $0.toolCallID = "rejected" }
            }
        } catch { rejected = true }
        try #require(rejected && f.fault.count == 1)
        #expect(!store.context.hasChanges)
        // Compare object identity before attempting to read any message fields.
        // A discarded temporary row must no longer be in the inverse link.
        try #require(chat.messages.map(ObjectIdentifier.init) == [ObjectIdentifier(original)])
        // Fetching this chat before saving can hide a stale pending insertion.
        // Keep the same live object as the runner does after a rejected steer.
        let next = try store.append(to: chat, role: .assistant, content: "Next")
        try #require(Set(chat.messages.map(ObjectIdentifier.init)) == [ObjectIdentifier(original), ObjectIdentifier(next)])
        #expect(chat.orderedMessages.map(\.id) == [original.id, next.id])
        let url = try #require(store.container.configurations.first?.url)
        let reader = ConversationStore(container: try AppModelContainer.make(at: url))
        let rows = try #require(try reader.conversation(id: id)).orderedMessages
        #expect(rows.map(\.id) == [original.id, next.id])
        #expect(rows.map(\.index) == [0, 1])
        #expect(try reader.context.fetchCount(FetchDescriptor<StoredMessage>()) == 2)
    }

    /// The same for a rejected cut, and for a rejected delete of the whole chat.
    @Test(arguments: [false, true])
    func rejectedRemovalKeepsTheLiveRows(whole: Bool) throws {
        let f = try Fixture()
        let store = f.store
        let chat = try store.createConversation(model: .gemma4_12b)
        let other = try store.createConversation(model: .gemma4_12b)
        let rows = try ["One", "Two", "Three"].map { try store.append(to: chat, role: .user, content: $0) }
        let apart = try store.append(to: other, role: .user, content: "Apart")
        f.fault.arm(whole ? chat.persistentModelID : rows[1].persistentModelID)
        var rejected = false
        do {
            if whole { try store.delete(chat) } else { try store.deleteMessages(in: chat, from: 1) }
        } catch { rejected = true }
        try #require(rejected && f.fault.count == 1)
        #expect(!store.context.hasChanges && !chat.isDeleted)
        try #require(Set(chat.messages.map(ObjectIdentifier.init)) == Set(rows.map(ObjectIdentifier.init)))
        let next = try store.append(to: chat, role: .assistant, content: "Next")
        #expect(chat.orderedMessages.map(\.id) == rows.map(\.id) + [next.id])
        #expect(other.messages.map(ObjectIdentifier.init) == [ObjectIdentifier(apart)])
        let reader = ConversationStore(context: ModelContext(store.container))
        let saved = try #require(try reader.conversation(id: chat.id)).orderedMessages
        #expect(saved.map(\.id) == rows.map(\.id) + [next.id])
    }

    /// A receipt that could not be settled on disk must not look settled.
    @Test func rejectedEditOfAMessageIsUndoneInTheLiveChat() throws {
        let f = try Fixture()
        let store = f.store
        let chat = try store.createConversation(model: .gemma4_12b)
        try store.append(to: chat, role: .user, content: "Earlier")
        let receipt = try store.append(to: chat, role: .tool, content: "Pending") { $0.finishRawValue = "pending" }
        try store.update(chat) { $0.recordJSON = Data("before".utf8) }
        f.fault.arm(receipt.persistentModelID)
        var rejected = false
        do {
            try store.update(chat) {
                (receipt.content, receipt.finishRawValue) = ("Settled", "settled")
                $0.recordJSON = Data("after".utf8)
            }
        } catch { rejected = true }
        try #require(rejected && f.fault.count == 1)
        #expect(!store.context.hasChanges)
        #expect(receipt.content == "Pending" && receipt.finishRawValue == "pending")
        #expect(chat.recordJSON == Data("before".utf8))
        let next = try store.append(to: chat, role: .assistant, content: "Next")
        let reader = ConversationStore(context: ModelContext(store.container))
        let saved = try #require(try reader.conversation(id: chat.id))
        #expect(saved.orderedMessages.map(\.content) == ["Earlier", "Pending", "Next"])
        #expect(saved.orderedMessages.last?.id == next.id && saved.recordJSON == Data("before".utf8))
    }

    @Test(arguments: ["linked", "paused", "none"])
    func replacementSavesLinkedFactsWithTheNewBranch(_ mode: String) throws {
        let f = try Fixture()
        let store = f.store
        let memory = MemoryStore(context: store.context)
        let source = try store.createConversation(model: .gemma4_12b)
        let other = try store.createConversation(model: .gemma4_12b)
        let first = try store.append(to: source, role: .user, content: "Earlier")
        let second = try store.append(to: source, role: .user, content: "Replace")
        let tail = try store.append(to: source, role: .user, content: "Also replace")
        let id = source.id, otherID = other.id
        let oldIDs = [first.id, second.id, tail.id]
        try memory.learn("Keep", from: .message(id: first.id))
        if mode == "linked" { try memory.learn("Live", from: .message(id: second.id)) }
        if mode != "none" {
            let paused = try #require(try memory.learn("Paused", from: .message(id: tail.id)))
            try memory.setEnabled(paused, false)
        }
        var original = ChatRecord()
        original.prepare(base: "Base", tools: nil, memory: ChatMemoryPrompt.text(facts: store.rememberedFacts()),
                         context: [], date: "Today", anchor: 0)
        original.summarize("Earlier memory summary", through: 1)
        let blob = try #require(original.saved)
        try store.update(other) { $0.recordJSON = blob }
        func raw() throws -> Set<String> {
            let reader = ModelContext(store.container)
            return Set(try reader.fetch(FetchDescriptor<MemoryItem>()).map(\.text))
        }
        let facts = try raw()
        try #require(facts.count == (mode == "linked" ? 3 : mode == "paused" ? 2 : 1))
        let book = ChatRecordBook()
        var events = 0
        let observer = onMemoryCommit(store) {
            events += 1
            #expect(!store.isRetrying(id))
            do {
                let reader = ConversationStore(context: ModelContext(store.container))
                #expect(try reader.conversation(id: id)?.orderedMessages.last?.content == "Replacement")
                #expect(try raw() == ["Keep"])
            } catch { Issue.record(error) }
        }
        defer { NotificationCenter.default.removeObserver(observer) }
        store.beginRetry(in: source, from: second.index)
        other.title = "Independent edit"
        f.fault.arm(second.persistentModelID)
        var failed = false
        do {
            try store.appendReply(to: source, role: .assistant, content: "Rejected", now: .now, records: book)
        } catch { failed = true }
        try #require(failed && f.fault.count == 1 && store.isRetrying(id))
        #expect(events == 0)
        #expect(try raw() == facts)
        let rejected = ConversationStore(context: ModelContext(store.container))
        let previous = try #require(try rejected.conversation(id: id))
        #expect(previous.orderedMessages.map(\.id) == oldIDs)
        #expect(try rejected.conversation(id: otherID)?.recordJSON == blob)
        #expect(try rejected.conversation(id: otherID)?.title == "Independent edit")
        let replacement = try store.appendReply(to: source, role: .assistant, content: "Replacement",
                                                now: .now, records: book)
        #expect(!store.isRetrying(id))
        let reader = ConversationStore(context: ModelContext(store.container))
        let saved = try #require(try reader.conversation(id: id))
        #expect(saved.orderedMessages.map(\.id) == [oldIDs[0], replacement.id])
        #expect(try raw() == ["Keep"])
        #expect(events == (mode == "linked" ? 1 : 0))
        let record = try #require(try reader.conversation(id: otherID)?.recordJSON)
        #expect(String(decoding: record, as: UTF8.self).contains("Earlier memory summary") == (mode != "linked"))
    }

    @Test func onlyACommittedChangeToTheReadFactCancelsThePendingApproval() async throws {
        let f = try Fixture()
        let store = f.store
        let memory = MemoryStore(context: store.context)
        let composed = "Caf\u{00E9} token"
        let decomposed = "Cafe\u{0301} token"
        let fact = try #require(try memory.add(composed))
        let original = fact.text
        let equivalent = original.utf8.elementsEqual(composed.utf8) ? decomposed : composed
        try #require(original == equivalent && !original.utf8.elementsEqual(equivalent.utf8))
        let row = fact.persistentModelID
        let date = fact.updatedAt
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.note("one")]),
            .init(content: "New answer.")
        ])
        let chat = ChatViewModel(service: service, store: store, plugins: [NotesPlugin(log: log)])
        chat.draft = "Note groceries"
        chat.send()
        defer { chat.stop() }
        let active = try #require(chat.selectedID)
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: active))
        try #require(service.requests.first?.turns.first?.content?.contains(original) == true)
        try memory.add("Another pending setting")
        var events = 0
        let observer = onMemoryCommit(store) { events += 1 }
        defer { NotificationCenter.default.removeObserver(observer) }

        // The supported edit API treats equivalent spellings as a no-op.
        try memory.edit(fact, text: equivalent, now: date.addingTimeInterval(1))
        try #require(events == 0 && fact.updatedAt == date)
        try #require(fact.text.utf8.elementsEqual(original.utf8))
        try #require(chat.toolApprovals.current(for: active)?.id == card.id)

        let changed = "Different token"
        f.fault.arm(row)
        var rejected = false
        do { try memory.edit(fact, text: changed) } catch { rejected = true }
        try #require(rejected && f.fault.count == 1 && events == 0)
        try #require(fact.persistentModelID == row && fact.updatedAt == date)
        try #require(fact.text.utf8.elementsEqual(original.utf8))
        try #require(chat.toolApprovals.current(for: active)?.id == card.id)

        try memory.edit(fact, text: changed)
        try #require(events == 1 && fact.persistentModelID == row)
        try #require(chat.toolApprovals.current(for: active) == nil)
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1 && log.titles.isEmpty)
        let live = chat.chatRecords[active]?.sections.first { $0.kind == .memory }?.text
        #expect(live?.contains(original) != true)
        let fresh = ConversationStore(context: ModelContext(store.container))
        let saved = try #require(try fresh.conversation(id: active))
        let record = try #require(saved.recordJSON)
        let restored = try JSONDecoder().decode(ChatRecord.self, from: record)
        #expect(!restored.sections.contains { $0.kind == .memory && $0.text.contains(original) })
        chat.draft = "What is current?"
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2)
        let next = try #require(service.requests[1].turns.first?.content)
        #expect(next.contains(changed) && next.contains("Another pending setting"))
        #expect(!next.contains(original) && log.titles.isEmpty)
    }

    @Test(arguments: ["insert", "enable", "readd", "edit", "disable", "delete", "forget", "all"])
    func memoryWritePublishesOnlyAfterCommitAndKeepsPendingWork(_ operation: String) throws {
        let f = try Fixture()
        let store = f.store
        let memory = MemoryStore(context: store.context)
        let source = try store.createConversation(model: .gemma4_12b)
        let other = try store.createConversation(model: .gemma4_12b)
        let independent = try store.createConversation(model: .gemma4_12b)
        let sourceID = source.id, otherID = other.id, independentID = independent.id
        try memory.add("Keep")
        let fact = try #require(try memory.learn("Original", from: .chat(id: sourceID)))
        if operation == "enable" || operation == "readd" { try memory.setEnabled(fact, false) }
        let initial = Set(try memory.enabledFacts())
        let initialDate = fact.updatedAt
        var record = ChatRecord()
        record.prepare(base: "Base", tools: nil, memory: ChatMemoryPrompt.text(facts: store.rememberedFacts()),
                       context: [], date: "Today", anchor: 0)
        record.summarize("Before mutation", through: 1)
        let blob = try #require(record.saved)
        try store.update(other) { $0.recordJSON = blob }
        let expected: Set<String>
        switch operation {
        case "insert": expected = ["Keep", "Original", "Added"]
        case "edit": expected = ["Keep", "Edited"]
        case "enable", "readd": expected = ["Keep", "Original"]
        case "all": expected = []
        default: expected = ["Keep"]
        }
        var events = 0
        let observer = onMemoryCommit(store) {
            events += 1
            do {
                let fresh = ConversationStore(context: ModelContext(store.container))
                let actual = try MemoryStore(context: fresh.context).enabledFacts()
                #expect(Set(actual) == expected)
                #expect(try fresh.conversation(id: otherID)?.recordJSON != blob)
            } catch { Issue.record(error) }
        }
        defer { NotificationCenter.default.removeObserver(observer) }
        func change() throws {
            switch operation {
            case "insert": try memory.add("Added")
            case "enable": try memory.setEnabled(fact, true)
            case "readd": try memory.add("Original")
            case "edit": try memory.edit(fact, text: "Edited")
            case "disable": try memory.setEnabled(fact, false)
            case "delete": try memory.delete(fact)
            case "forget": try memory.forget(learnedFrom: sourceID)
            default: try memory.deleteAll()
            }
        }
        independent.title = "Pending label"
        // The added fact and stale summary must be committed together.
        f.fault.arm(operation == "insert" ? other.persistentModelID : fact.persistentModelID)
        var failed = false
        do { try change() } catch { failed = true }
        try #require(failed && f.fault.count == 1)
        #expect(events == 0)
        #expect(independent.title == "Pending label")
        #expect(fact.updatedAt == initialDate && fact.text == "Original")
        #expect(other.recordJSON == blob)
        try store.context.save()
        let reader = ConversationStore(context: ModelContext(store.container))
        let unchanged = try MemoryStore(context: reader.context).enabledFacts()
        #expect(Set(unchanged) == initial)
        #expect(try reader.conversation(id: independentID)?.title == "Pending label")
        #expect(try reader.conversation(id: otherID)?.recordJSON == blob)
        try change()
        #expect(events == 1)
        let final = try memory.enabledFacts()
        #expect(Set(final) == expected)
    }

    @Test(arguments: ["private", "direct", "delete", "suffix"])
    func rejectedMemorySourceRemovalCanCommitExactlyOnce(_ operation: String) throws {
        let f = try Fixture()
        let store = f.store
        let memory = MemoryStore(context: store.context)
        let chat = try store.createConversation(model: .gemma4_12b)
        let other = try store.createConversation(model: .gemma4_12b)
        let first = try store.append(to: chat, role: .user, content: "First preference")
        let last = try store.append(to: chat, role: .user, content: "Second preference")
        let id = chat.id, otherID = other.id, cut = last.index
        let rowIDs = [first.id, last.id]
        try memory.learn("Whole chat", from: .chat(id: id))
        try memory.learn("Earlier", from: .message(id: first.id))
        try memory.learn("Later", from: .message(id: last.id))
        let paused = try #require(try memory.learn("Paused", from: .message(id: last.id)))
        try memory.setEnabled(paused, false)
        try memory.add("Independent")
        var record = ChatRecord()
        record.prepare(base: "Base", tools: nil, memory: ChatMemoryPrompt.text(facts: store.rememberedFacts()),
                       context: [], date: "Today", anchor: 0)
        record.summarize("Derived from later", through: 1)
        let before = try #require(record.saved)
        try store.update(other) { $0.recordJSON = before }

        func rawFacts(_ reader: ConversationStore) throws -> Set<String> {
            let rows = try reader.context.fetch(FetchDescriptor<MemoryItem>())
            return Set(rows.map(\.text))
        }
        func remove(_ source: Conversation) throws {
            switch operation {
            case "private": try store.setPrivacy(true, in: source, replacingRecord: nil)
            case "direct": try store.update(source) { $0.isPrivate = true }
            case "delete": try store.delete(source)
            default: try store.deleteMessages(in: source, from: cut)
            }
        }

        let all: Set<String> = ["Whole chat", "Earlier", "Later", "Paused", "Independent"]
        try #require(try rawFacts(store) == all)
        other.title = "Earlier separate edit"
        f.fault.arm(operation == "suffix" ? last.persistentModelID : chat.persistentModelID)
        var threw = false
        do { try remove(chat) } catch { threw = true }
        try #require(threw && f.fault.count == 1)
        let rejected = ConversationStore(context: ModelContext(store.container))
        let old = try #require(try rejected.conversation(id: id))
        #expect(!old.isPrivate && old.orderedMessages.map(\.id) == rowIDs)
        #expect(try rawFacts(rejected) == all)
        let otherAfterFailure = try #require(try rejected.conversation(id: otherID))
        #expect(otherAfterFailure.title == "Earlier separate edit")
        #expect(otherAfterFailure.recordJSON == before)
        // A later save must not complete any rejected deletion.
        try store.context.save()
        let restored = try #require(try store.conversation(id: id))
        try #require(!restored.isPrivate && restored.orderedMessages.map(\.id) == rowIDs)
        try remove(restored)

        let applied = ConversationStore(context: ModelContext(store.container))
        let expected: Set<String> = operation == "suffix" ? ["Whole chat", "Earlier", "Independent"] : ["Independent"]
        #expect(try rawFacts(applied) == expected)
        #expect(applied.rememberedCount() == expected.count)
        let surviving = try applied.conversation(id: id)
        if operation == "delete" {
            #expect(surviving == nil)
        } else if operation == "suffix" {
            #expect(surviving?.orderedMessages.map(\.id) == [rowIDs[0]])
        } else {
            #expect(surviving?.isPrivate == true)
        }
        let independent = try #require(try applied.conversation(id: otherID))
        #expect(independent.title == "Earlier separate edit")
        let cleaned = try #require(independent.recordJSON)
        #expect(!String(decoding: cleaned, as: UTF8.self).contains("Derived from later"))
        #expect(f.fault.count == 1)
    }

    @Test func twoCommittedChatsKeepTheirOwnMessagesAcrossContexts() throws {
        let f = try Fixture()
        let first = try f.store.createConversation(model: .gemma4_12b)
        let second = try f.store.createConversation(model: .minicpm5_15b)
        try f.store.append(to: first, role: .user, content: "Amber", now: Date(timeIntervalSince1970: 100))
        try f.store.append(to: second, role: .user, content: "Blue", now: Date(timeIntervalSince1970: 200))
        let reader = ConversationStore(context: ModelContext(f.store.container))
        let sorted = try reader.conversations()
        #expect(sorted.map(\.id) == [second.id, first.id])
        for (id, word) in [(first.id, "Amber"), (second.id, "Blue")] {
            let fresh = ConversationStore(context: ModelContext(f.store.container))
            let stored = try #require(try fresh.conversation(id: id))
            #expect(stored.id == id)
            #expect(stored.orderedMessages.map(\.content) == [word])
            #expect(stored.orderedMessages.first?.conversation?.id == id)
        }
        #expect(f.fault.count == 0)
    }

    @Test func discardedFailedPrivateReviewCannotJoinTheNextQuestion() async throws {
        let f = try Fixture()
        let engine = ScriptedEngineService(replies: [.init(content: "Green.")])
        let chat = ChatViewModel(service: engine, store: f.store)
        let marker = "Synthetic amber specimen"
        try #require(chat.prepareReview(goal: "Quote the specimen label.", sources: [marker]) { true })
        let review = chat.draft
        f.fault.rejectMessageSave(after: 0) // Allow conversation creation, reject its first user row.
        chat.send()
        let id = try #require(chat.selectedID)
        try #require(f.fault.count == 1 && engine.requests.isEmpty && chat.isPrivate)
        try #require(chat.errorMessage != nil && chat.draft == review)
        #expect(try savedTexts(id, in: f).isEmpty)
        #expect(chat.selectedConversation?.orderedMessages.isEmpty == true)

        // Explicitly clear the unsent text. No rollback or storage cleanup by the test.
        chat.draft = ""
        chat.setPrivate(false)
        try #require(!chat.isPrivate)
        #expect(try savedTexts(id, in: f).isEmpty)
        let question = "Name one color of grass."
        chat.draft = question
        chat.send()
        await chat.waitUntilIdle()
        try #require(engine.requests.count == 1)
        let sent = engine.requests[0].turns
        #expect(!sent.contains { $0.content?.contains(marker) == true })
        #expect(try savedTexts(id, in: f) == [question, "Green."])
    }

    @Test(arguments: [0, 1])
    func failedActiveSteerRetainsOnlyTheUncommittedSuffix(_ committed: Int) async throws {
        let f = try Fixture()
        let call = ChatPipelineTests.search("lookup", query: "desk")
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call])],
                                           fallback: .init(content: "Acknowledged."))
        let chat = ChatViewModel(service: engine, store: f.store, tools: StubToolbox())
        chat.newChat(isPrivate: true)
        chat.setWebEnabled(true) // Only the scripted StubToolbox is installed.
        let opening = "Check the desk listing."
        chat.draft = opening
        chat.send()
        let id = try #require(chat.selectedID)
        try #require(chat.isGenerating && chat.isPrivate && chat.webEnabled)
        for text in ["Only include narrow desks.", "Prefer a maple finish."] {
            chat.draft = text
            try #require(chat.canQueue)
            chat.send()
        }
        let batch = chat.queuedMessages
        try #require(batch.count == 2)
        for item in batch { chat.steer(item.id) }
        try #require(chat.queuedMessages.isEmpty && chat.isGenerating)
        chat.draft = "Unsent scratch text"
        // No suspension since Send. First the proposal and its read, then the steers.
        f.fault.rejectMessageSave(after: 2 + committed)
        await chat.waitUntilIdle()
        try #require(f.fault.count == 1 && engine.requests.count == 1)
        let reader = ConversationStore(context: ModelContext(f.store.container))
        let rows = try #require(try reader.conversation(id: id)).orderedMessages
        try #require(rows.filter { $0.role == .tool }.compactMap(\.toolCallID) == [call.id])
        let accepted = [opening] + batch.prefix(committed).map(\.text)
        let pending = Array(batch.dropFirst(committed))
        #expect(rows.filter { $0.role == .user }.map(\.content) == accepted)
        #expect(chat.queuedMessages.map(\.id) == pending.map(\.id))
        #expect(chat.queuedMessages.map(\.text) == pending.map(\.text))
        #expect(chat.queueConversationID == id && chat.draft == "Unsent scratch text")

        // An independent answer must not retry the failed turn or consume its suffix.
        chat.setWebEnabled(false)
        let other = "Use a new question instead."
        chat.draft = other
        chat.send()
        await chat.waitUntilIdle()
        #expect(engine.requests.count == 2)
        #expect(chat.queuedMessages.map(\.id) == pending.map(\.id))
        let fresh = ConversationStore(context: ModelContext(f.store.container))
        let latest = try #require(try fresh.conversation(id: id)).orderedMessages
        #expect(latest.filter { $0.role == .user }.map(\.content) == accepted + [other])
        let later = engine.requests.dropFirst().flatMap(\.turns).compactMap(\.content)
        for item in pending { #expect(!later.contains { $0.contains(item.text) }) }
    }

    @Test func rejectedDeleteRollsBackBeforeAnUnrelatedEditAndFreshDelete() throws {
        let f = try Fixture()
        let target = try f.store.createConversation(model: .gemma4_12b)
        let other = try f.store.createConversation(model: .minicpm5_15b)
        let id = target.id
        let otherID = other.id
        let oldTitle = other.title
        let context = f.store.context
        try #require(!context.hasChanges)
        f.fault.arm(target.persistentModelID)
        context.delete(target)
        var rejected = false
        do { try context.save() } catch { rejected = true }
        try #require(rejected && f.fault.count == 1)
        context.rollback()

        let afterFailure = ConversationStore(context: ModelContext(f.store.container))
        #expect(try afterFailure.conversation(id: id)?.id == id)
        #expect(try afterFailure.conversation(id: otherID)?.title == oldTitle)
        let editable = try #require(try f.store.conversation(id: otherID))
        try f.store.update(editable) { $0.title = "Independent edit" }
        let afterEdit = ConversationStore(context: ModelContext(f.store.container))
        #expect(try afterEdit.conversation(id: id)?.id == id)
        #expect(try afterEdit.conversation(id: otherID)?.title == "Independent edit")

        let restored = try #require(try f.store.conversation(id: id))
        context.delete(restored)
        try context.save()
        let afterDelete = ConversationStore(context: ModelContext(f.store.container))
        #expect(try afterDelete.conversation(id: id) == nil)
        #expect(try afterDelete.conversation(id: otherID)?.title == "Independent edit")
        #expect(f.fault.count == 1)
    }

    @Test func oneRealContextSaveThrowsAndTheNextCanCommit() throws {
        let f = try Fixture(custom: true)
        let saved = try f.store.createConversation(model: .gemma4_12b)
        try #require(try f.persisted(saved.id) == .gemma4_12b)
        f.fault.arm(saved.persistentModelID)
        var threw = false
        do {
            try f.store.update(saved) { $0.model = .minicpm5_15b }
        } catch {
            threw = true
        }
        try #require(threw && f.fault.count == 1)
        #expect(try f.persisted(saved.id) == .gemma4_12b)
        f.store.context.rollback()
        try f.store.update(saved) { $0.model = .minicpm5_15b }
        #expect(try f.persisted(saved.id) == .minicpm5_15b)
        #expect(f.fault.count == 1)
    }

    @Test func failedRetiredModelSaveKeepsTheAnswerUntilPicoIsSelected() async throws {
        let f = try Fixture()
        let saved = try f.store.createConversation(model: .quick)
        try f.store.append(to: saved, role: .user, content: "Which day?")
        let answer = try f.store.append(to: saved, role: .assistant, content: "Friday", model: .quick)
        let originalID = answer.id
        let engine = ScriptedEngineService(options: [
            ModelOption(model: .k2Horizon_3_7b, availability: .ready)
        ], replies: [.init(content: "Saturday")])
        let chat = ChatViewModel(service: engine, store: f.store)
        chat.start()
        defer { chat.stopObserving() }
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        f.fault.arm(saved.persistentModelID)
        chat.select(saved.id)
        try #require(f.fault.count == 1)
        chat.draft = "And next week?"
        #expect(chat.model == .quick && saved.model == .quick)
        #expect(try f.persisted(saved.id) == .quick)
        #expect(chat.modelNote?.contains("Couldn’t save") == true)
        #expect(!chat.canSend && !chat.canRequestReply)
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(engine.requests.isEmpty)
        #expect(saved.orderedMessages.last?.id == originalID)
        #expect(chat.draft == "And next week?")

        chat.selectModel(.k2Horizon_3_7b)
        try #require(chat.canSend && chat.modelNote == nil)
        #expect(try f.persisted(saved.id) == .k2Horizon_3_7b)
        chat.send()
        await chat.waitUntilIdle()
        #expect(engine.requests.map(\.model) == [.k2Horizon_3_7b])
        let reader = ConversationStore(context: ModelContext(f.store.container))
        let rows = try #require(try reader.conversation(id: saved.id)).orderedMessages
        #expect(rows.first { $0.id == originalID }?.model == .quick)
        #expect(rows.last?.model == .k2Horizon_3_7b && rows.last?.content == "Saturday")
    }

    @Test(arguments: [false, true])
    func failedPickerSavePreservesTheCurrentConversation(_ oversized: Bool) async throws {
        let f = try Fixture()
        let saved = try f.store.createConversation(model: .gemma4_12b)
        let file = ChatAttachment(filename: "index.txt", kind: .document, byteCount: 9, text: "Ink: blue")
        try f.store.append(to: saved, role: .user, content: "Which ink?") { $0.attachments = [file] }
        var reply = ScriptedEngineService.Reply(content: "Blue.")
        if oversized {
            reply = .init(content: "", error: .requestTooLarge("Synthetic limit."))
            reply.updates = [.prepared(promptTokens: 4119, window: 4096)]
        }
        let engine = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 4096),
            ModelOption(model: .minicpm5_15b, availability: .ready, contextLength: 16384)
        ], replies: [reply])
        let chat = ChatViewModel(service: engine, store: f.store)
        chat.start()
        defer { chat.stopObserving() }
        let deadline = ContinuousClock.now + .seconds(5)
        while chat.isReadingFirstModelList && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        chat.select(saved.id)
        try #require(chat.canRequestReply && chat.model == .gemma4_12b)
        chat.regenerate()
        await chat.waitUntilIdle()
        try #require(engine.requests.count == 1)
        let before = chat.messages.map(\.id)
        let notice = chat.errorMessage
        if oversized {
            try #require(notice != nil && chat.messages.last?.role == .user)
        } else {
            try #require(notice == nil && chat.messages.last?.content == "Blue.")
        }

        chat.draft = "My unsent edit"
        f.fault.arm(saved.persistentModelID)
        chat.selectModel(.minicpm5_15b)
        try #require(f.fault.count == 1)
        #expect(chat.model == .gemma4_12b && saved.model == .gemma4_12b)
        #expect(try f.persisted(saved.id) == .gemma4_12b)
        #expect(chat.errorMessage == notice && !chat.canRetryAfterError)
        #expect(chat.modelNote?.contains(AppModel.minicpm5_15b.shortName) == true)
        #expect(chat.messages.map(\.id) == before && chat.draft == "My unsent edit")
        // A later unrelated save must not commit the unsuccessful pick.
        try f.store.update(saved) { $0.title = "Ink sample" }
        #expect(try f.persisted(saved.id) == .gemma4_12b)
        chat.selectModel(.minicpm5_15b)
        #expect(try f.persisted(saved.id) == .minicpm5_15b)
        #expect(chat.model == .minicpm5_15b && chat.modelNote == nil)
        #expect(chat.messages.map(\.id) == before && chat.draft == "My unsent edit")
        #expect(saved.orderedMessages.first?.attachments == [file])
        #expect(engine.requests.count == 1)
    }

    @Test(arguments: [false, true])
    func waitingSwitchNeedsACommittedChoice(_ reject: Bool) async throws {
        let f = try Fixture()
        let gate = FakeEngineLatch()
        let engine = AppServices.fakeEngine(installed: [.gemma4_12b, .minicpm5_15b],
            scripts: [AppModel.minicpm5_15b.modelID: FakeEngineScript(loadStarted: FakeEngineLatch(), loadGate: gate)],
            physicalMemory: 16 << 30)
        let chat = ChatViewModel(service: engine, store: f.store)
        chat.start()
        var released = false
        defer {
            if !released { gate.open() }
            chat.stopObserving()
        }
        let deadline = ContinuousClock.now + .seconds(5)
        while chat.isReadingFirstModelList && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        chat.selectModel(.minicpm5_15b)
        try #require(chat.canRequestReply && chat.model == .minicpm5_15b)
        chat.draft = "Name a tree."
        chat.send()
        let loading = ContinuousClock.now + .seconds(5)
        while !chat.canUseGemmaInstead && ContinuousClock.now < loading {
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(chat.canUseGemmaInstead && chat.isGenerating)
        let saved = try #require(chat.selectedConversation)
        try #require(try f.persisted(saved.id) == .minicpm5_15b)
        if reject { f.fault.arm(saved.persistentModelID) }
        chat.useGemmaInstead()
        let scheduled = chat.gemmaRetryTask
        let intended: AppModel = reject ? .minicpm5_15b : .gemma4_12b
        try #require(f.fault.count == (reject ? 1 : 0))
        #expect((scheduled == nil) == reject)
        #expect(chat.model == intended && saved.model == intended)
        #expect(try f.persisted(saved.id) == intended)
        if reject { #expect(chat.modelNote?.contains(AppModel.gemma4_12b.shortName) == true) }
        gate.open()
        released = true
        await scheduled?.value
        await chat.waitUntilIdle()
        let replies = chat.messages.filter { $0.role == .assistant && !$0.content.isEmpty }
        #expect(replies.count == 1 && replies.first?.model == intended)
        #expect(chat.messages.filter { $0.role == .user }.count == 1)
        #expect(try f.persisted(saved.id) == intended)
    }

    @MainActor
    private func open(_ saved: Conversation, in fixture: Fixture) -> ChatViewModel {
        let chat = ChatViewModel(service: ScriptedEngineService(), store: fixture.store)
        chat.reloadConversations()
        chat.select(saved.id)
        chat.draft = "Unsent text"
        return chat
    }

    private struct SavedChat: Equatable {
        var isPrivate: Bool
        var title: String
    }

    private func persistedChat(_ id: UUID, in fixture: Fixture) throws -> SavedChat? {
        let reader = ConversationStore(context: ModelContext(fixture.store.container))
        guard let chat = try reader.conversation(id: id) else { return nil }
        return SavedChat(isPrivate: chat.isPrivate, title: chat.title)
    }

    @Test(arguments: [false, true], ["fetch", "save"])
    func privacyCleanupMustCommitBeforeEitherTransition(_ wasPrivate: Bool, _ failure: String) throws {
        let f = try Fixture(custom: failure == "fetch")
        let store = f.store
        let memory = MemoryStore(context: store.context)
        let source = try store.createConversation(model: .gemma4_12b)
        let other = try store.createConversation(model: .gemma4_12b)
        let row = try store.append(to: source, role: .user, content: "Original question")
        let id = source.id, otherID = other.id, rowID = row.id
        let fact = try #require(try memory.learn("Previous fact", from: .message(id: rowID)))
        try memory.add("Independent fact")
        if wasPrivate {
            source.isPrivate = true // Old data still contains a hidden source row.
            try store.context.save()
        }
        let chat = open(source, in: f)
        var events = 0
        let observer = onMemoryCommit(store) { events += 1 }
        defer { NotificationCenter.default.removeObserver(observer) }
        other.title = "Independent pending edit"
        if failure == "fetch" { f.fault.rejectNextMemoryFetch() }
        else { f.fault.arm(fact.persistentModelID) }
        chat.setPrivate(!wasPrivate)
        try #require(chat.privacyChangeFailed && f.fault.count == 1)
        #expect(events == 0 && chat.isPrivate == wasPrivate)
        #expect(chat.selectedID == id && chat.draft == "Unsent text")
        #expect(chat.selectedConversation?.isPrivate == wasPrivate)
        try store.context.save()
        let before = ConversationStore(context: ModelContext(store.container))
        #expect(try before.conversation(id: id)?.isPrivate == wasPrivate)
        #expect(try before.conversation(id: otherID)?.title == "Independent pending edit")
        #expect(try before.context.fetch(FetchDescriptor<MemoryItem>()).count == 2)
        #expect(before.rememberedFacts().contains("Previous fact") == !wasPrivate)

        chat.setPrivate(!wasPrivate)
        try #require(!chat.privacyChangeFailed && chat.isPrivate != wasPrivate)
        #expect(events == 1 && f.fault.count == 1)
        let after = ConversationStore(context: ModelContext(store.container))
        let saved = try #require(try after.conversation(id: id))
        #expect(saved.isPrivate != wasPrivate && saved.orderedMessages.map(\.id) == [rowID])
        #expect(try after.context.fetch(FetchDescriptor<MemoryItem>()).map(\.text) == ["Independent fact"])
    }

    @Test(arguments: [false, true])
    func aRejectedPrivacyChangeCannotBeSavedLater(_ wasPrivate: Bool) throws {
        let f = try Fixture()
        let saved = try f.store.createConversation(model: .gemma4_12b, isPrivate: wasPrivate)
        let id = saved.id
        try f.store.append(to: saved, role: .user, content: "Keep this question.")
        let chat = open(saved, in: f)
        let groups = chat.groups
        let messages = chat.messages.map(\.id)
        let session = chat.reviewSession
        chat.errorMessage = "Previous answer status"
        f.fault.arm(saved.persistentModelID)
        chat.setPrivate(!wasPrivate)
        try #require(f.fault.count == 1)
        #expect(chat.privacyChangeFailed && !chat.deletionFailed)
        #expect(chat.selectedID == id && chat.isPrivate == wasPrivate)
        #expect(chat.selectedConversation?.isPrivate == wasPrivate)
        #expect(chat.groups == groups && chat.reviewSession == session)
        #expect(chat.draft == "Unsent text" && chat.messages.map(\.id) == messages)
        #expect(chat.errorMessage == "Previous answer status")
        #expect(try persistedChat(id, in: f)?.isPrivate == wasPrivate)
        // A later successful save must never finish the failed request.
        try f.store.context.save()
        #expect(try persistedChat(id, in: f)?.isPrivate == wasPrivate)
        chat.setPrivate(!wasPrivate)
        #expect(!chat.privacyChangeFailed)
        #expect(chat.isPrivate != wasPrivate && chat.selectedID == id)
        #expect(try persistedChat(id, in: f)?.isPrivate == !wasPrivate)
    }

    @Test(arguments: [false, true])
    func aFailedDeleteLeavesTheConversationAndItsDraftIntact(_ foreground: Bool) async throws {
        let f = try Fixture()
        let saved = try f.store.createConversation(model: .gemma4_12b, isPrivate: true)
        let id = saved.id
        try f.store.append(to: saved, role: .user, content: "Keep the old history.")
        let other = try f.store.createConversation(model: .gemma4_12b)
        let chat = open(saved, in: f)
        if !foreground {
            chat.select(other.id)
            chat.draft = "Unrelated edit"
        }
        let groups = chat.groups
        let selection = chat.selectedID
        let messages = chat.messages.map(\.id)
        chat.errorMessage = "Earlier status"
        f.fault.arm(saved.persistentModelID)
        await chat.delete(id)
        try #require(f.fault.count == 1)
        #expect(chat.deletionFailed && !chat.privacyChangeFailed)
        #expect(chat.selectedID == selection && chat.groups == groups)
        #expect(chat.draft == (foreground ? "Unsent text" : "Unrelated edit"))
        #expect(chat.messages.map(\.id) == messages && chat.errorMessage == "Earlier status")
        #expect(try f.store.conversation(id: id) != nil)
        try f.store.context.save()
        let reader = ConversationStore(context: ModelContext(f.store.container))
        let original = try #require(try reader.conversation(id: id))
        #expect(original.orderedMessages.map(\.content) == ["Keep the old history."])
        chat.select(id)
        #expect(chat.draft == "Unsent text" && chat.isPrivate)
        await chat.delete(id)
        #expect(!chat.deletionFailed)
        #expect(try persistedChat(id, in: f) == nil)
        #expect(try persistedChat(other.id, in: f) != nil)
        #expect(chat.selectedID == nil)
    }

    @Test(arguments: [false, true])
    func aRejectedChangeKeepsLearnedFactsAndUnrelatedEdits(_ deleteChat: Bool) async throws {
        let f = try Fixture()
        let saved = try f.store.createConversation(model: .gemma4_12b)
        let id = saved.id
        let other = try f.store.createConversation(model: .gemma4_12b)
        let memory = MemoryStore(container: f.store.container)
        try memory.learn("Synthetic event is Monday", from: .chat(id: id))
        let chat = open(saved, in: f)
        let otherID = other.id
        other.title = "Unrelated unsaved edit"
        f.fault.arm(saved.persistentModelID)
        if deleteChat { await chat.delete(id) } else { chat.setPrivate(true) }
        try #require(f.fault.count == 1)
        #expect(chat.isPrivate == false && chat.selectedID == id && chat.draft == "Unsent text")
        #expect(try memory.items().map(\.text) == ["Synthetic event is Monday"])
        #expect(try f.store.conversation(id: otherID)?.title == "Unrelated unsaved edit")
        try f.store.context.save()
        #expect(try persistedChat(otherID, in: f)?.title == "Unrelated unsaved edit")
        #expect(try persistedChat(id, in: f)?.isPrivate == false)
        if deleteChat { await chat.delete(id) } else { chat.setPrivate(true) }
        #expect(try memory.items().isEmpty)
        let final = try persistedChat(id, in: f)
        if deleteChat { #expect(final == nil) } else { #expect(final?.isPrivate == true) }
    }

    @Test(arguments: [false, true])
    func anUnrelatedRejectedSaveStopsBeforeChangingTheChat(_ deleteChat: Bool) async throws {
        let f = try Fixture()
        let saved = try f.store.createConversation(model: .gemma4_12b)
        let id = saved.id
        let other = try f.store.createConversation(model: .gemma4_12b)
        let chat = open(saved, in: f)
        other.title = "Still editing"
        f.fault.arm(other.persistentModelID)
        if deleteChat { await chat.delete(id) } else { chat.setPrivate(true) }
        try #require(f.fault.count == 1)
        #expect(chat.selectedID == id && !chat.isPrivate && chat.draft == "Unsent text")
        #expect(other.title == "Still editing")
        try f.store.context.save()
        #expect(try persistedChat(other.id, in: f)?.title == "Still editing")
        #expect(try persistedChat(id, in: f)?.isPrivate == false)
    }

    private func savedTexts(_ id: UUID, in f: Fixture) throws -> [String] {
        let fresh = ConversationStore(context: ModelContext(f.store.container))
        return try fresh.conversation(id: id)?.orderedMessages.map(\.content) ?? []
    }

    @Test(arguments: [false, true])
    func rejectedSendDoesNotFollowTheNextPrivacyChange(_ queued: Bool) async throws {
        let f = try Fixture()
        let engine = ScriptedEngineService(replies: [], fallback: .init(content: "Checked."))
        let chat = ChatViewModel(service: engine, store: f.store)
        let saved = try f.store.createConversation(model: .gemma4_12b)
        let id = saved.id
        try f.store.append(to: saved, role: .user, content: "Earlier question")
        try f.store.append(to: saved, role: .assistant, content: "Earlier reply")
        chat.select(id)
        let text = "Do not save this until I ask again"
        if queued {
            chat.regenerate()
            try #require(f.store.isRetrying(id))
            chat.draft = text
            chat.send()
            chat.stop()
            await chat.waitUntilIdle()
            try #require(!f.store.isRetrying(id))
        } else {
            chat.draft = text
            try #require(chat.canSend)
        }
        let kept = try savedTexts(id, in: f)
        let requests = engine.requests.count
        let ids = chat.queuedMessages.map(\.id)
        if queued { try #require(ids.count == 1) }
        f.fault.arm(saved.persistentModelID)
        if queued { chat.steer(ids[0]) } else { chat.send() }
        await chat.waitUntilIdle()
        try #require(f.fault.count == 1)
        #expect(chat.errorMessage != nil && !chat.canRetryAfterError)
        #expect(engine.requests.count == requests)
        #expect(!chat.messages.contains { $0.content == text })
        #expect(!saved.orderedMessages.contains { $0.content == text })
        #expect(try savedTexts(id, in: f) == kept)
        #expect(chat.queuedMessages.map(\.id) == ids)
        if !queued { #expect(chat.draft == text) }
        chat.setPrivate(true)
        try #require(chat.isPrivate)
        #expect(try savedTexts(id, in: f) == kept)
        if queued {
            guard chat.queuedMessages.map(\.id) == ids else {
                Issue.record("The rejected message left its queue.")
                return
            }
            // A separate answer must not release this failed row on completion.
            chat.draft = "Different question"
            chat.send()
            await chat.waitUntilIdle()
            #expect(engine.requests.count == requests + 1)
            #expect(chat.queuedMessages.map(\.id) == ids)
            chat.steer(ids[0])
        } else {
            chat.send()
        }
        await chat.waitUntilIdle()
        #expect(chat.queuedMessages.isEmpty)
        let texts = try savedTexts(id, in: f)
        #expect(texts.filter { $0 == text }.count == 1)
        #expect(engine.requests.count == requests + (queued ? 2 : 1))
    }
}

extension SelectionDurability71Tests {
    @Test func failedOffscreenQueueMustReturnTheVisibleChatsStoppedRow() async throws {
        let f = try Fixture()
        let engine = ScriptedEngineService(fallback: .init(content: "Checked."))
        let chat = ChatViewModel(service: engine, store: f.store)
        let a = try f.store.createConversation(model: .gemma4_12b, isPrivate: true)
        try f.store.append(to: a, role: .user, content: "Original A")
        try f.store.append(to: a, role: .assistant, content: "Prior A")
        chat.select(a.id)
        chat.regenerate()
        chat.draft = "Keep in A"
        chat.send()
        let held = try #require(chat.queuedMessages.first)
        chat.stop()
        await chat.waitUntilIdle()
        try #require(chat.queuedMessages == [held])
        let b = try f.store.createConversation(model: .gemma4_12b)
        chat.select(b.id)
        chat.draft = "Original B"
        chat.send()
        chat.draft = "Keep in B"
        chat.send()
        let pending = try #require(chat.queuedMessages.first)
        try #require(chat.queueConversationID == b.id && pending.text == "Keep in B")
        chat.select(a.id)
        // The automatic queue drain follows the last reply/stats save.
        // Arm only when B becomes idle, before its next question is inserted.
        let target = b.persistentModelID
        var armed = false
        chat.now = { [weak chat] in
            if !armed, let chat, !chat.isGenerating, chat.queueConversationID == b.id {
                armed = true
                f.fault.arm(target)
            }
            return .now
        }
        await chat.waitUntilIdle()
        chat.now = { .now }
        try #require(f.fault.count == 1)
        try #require(try savedTexts(b.id, in: f) == ["Original B", "Checked."])
        #expect(chat.selectedID == a.id && chat.errorMessage == nil)
        #expect(chat.queueConversationID == a.id && chat.queuedMessages == [held])
        chat.select(b.id)
        #expect(chat.queueConversationID == b.id && chat.queuedMessages == [pending])
        chat.select(a.id)
        #expect(chat.queueConversationID == a.id && chat.queuedMessages == [held])
        #expect(!engine.requests.flatMap(\.turns).contains { $0.content == held.text || $0.content == pending.text })
    }

    @Test func aRejectedInFlightSteerCannotCommitWithThePartialReplyOrLoseItsSuccessor() async throws {
        let f = try Fixture()
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.search("s1", query: "ink")]),
            .init(content: "The example is blue [1].")
        ])
        let chat = ChatViewModel(service: engine, store: f.store, tools: StubToolbox())
        // Simulate the first Command-Return that queued-identity68 now sends
        // through chat.steer even if another chat had one parked row.
        let a = try f.store.createConversation(model: .gemma4_12b, isPrivate: true)
        try f.store.append(to: a, role: .user, content: "Original A")
        try f.store.append(to: a, role: .assistant, content: "Prior A")
        chat.select(a.id)
        chat.regenerate()
        chat.draft = "Keep in A"
        chat.send()
        chat.stop()
        await chat.waitUntilIdle()
        try #require(chat.queuedMessages.count == 1 && engine.requests.isEmpty)
        let b = try f.store.createConversation(model: .gemma4_12b, webEnabled: true)
        chat.select(b.id)
        chat.draft = "Look up the ink"
        chat.send()
        var ids = [UUID]()
        let texts = ["Keep these words", "Keep the second edit too"]
        for text in texts {
            chat.draft = text
            chat.send()
            let row = try #require(chat.queuedMessages.last)
            ids.append(row.id)
            chat.steer(row.id)
        }
        let target = b.persistentModelID
        var armed = false
        chat.now = {
            // The fake search result has committed. The next append is the
            // first steered question, before another model request can run.
            if !armed, b.orderedMessages.last?.role == .tool {
                armed = true
                f.fault.arm(target)
            }
            return .now
        }
        await chat.waitUntilIdle()
        chat.now = { .now }
        try #require(f.fault.count == 1 && engine.requests.count == 1)
        #expect(chat.queuedMessages.map(\.id) == ids && chat.queueConversationID == b.id)
        #expect(chat.queuedMessages.map(\.text) == texts)
        #expect(!chat.messages.contains { texts.contains($0.content) })
        try f.store.context.save()
        let saved = try savedTexts(b.id, in: f)
        #expect(!saved.contains { texts.contains($0) })
    }
}

// The fixture rejects a real save. Both controls use the same rollback
// with a synthetic throw after staging the same inverse link and timestamp.
extension SelectionDurability71Tests {
    @Test(arguments: ["fixtureSave", "fixtureThrow", "stockMemory", "stockDisk"], [0, 1])
    func steerReceiptAcrossRollback71(_ route: String, _ committed: Int) throws {
        enum Injected: Error { case staged }
        let disk = URL.temporaryDirectory.appending(path: "SteerReceipt-\(UUID().uuidString)", directoryHint: .isDirectory)
        if route == "stockDisk" { try FileManager.default.createDirectory(at: disk, withIntermediateDirectories: false) }
        defer { if route == "stockDisk" { try? FileManager.default.removeItem(at: disk) } }
        let fixture: Fixture? = route.hasPrefix("fixture") ? try Fixture() : nil
        let store: ConversationStore
        if let fixture {
            store = fixture.store
        } else {
            let schema = Schema(versionedSchema: MferenceCurrentSchema.self)
            let config = route == "stockDisk"
                ? ModelConfiguration(schema: schema, url: disk.appending(path: "control.store"), cloudKitDatabase: .none)
                : ModelConfiguration(schema: schema, isStoredInMemoryOnly: true, groupContainer: .none, cloudKitDatabase: .none)
            store = ConversationStore(container: try ModelContainer(for: schema, migrationPlan: MferenceMigrationPlan.self,
                                                                    configurations: config))
        }
        store.context.autosaveEnabled = false
        let chat = try store.createConversation(model: .gemma4_12b, webEnabled: true, isPrivate: true)
        let id = chat.id
        let call = ChatPipelineTests.search("lookup", query: "desk")
        let records = ChatRecordBook()
        let opening = try store.appendQuestion(to: chat, content: "Check the desk listing.", now: .now) { _ in }
        let proposal = try store.appendReply(to: chat, role: .assistant, content: "", now: .now, records: records) {
            $0.toolCalls = [call]
        }
        let receipt = try store.append(to: chat, role: .tool, content: "Synthetic result") {
            $0.toolName = call.name
            $0.toolCallID = call.id
        }
        var expected = [opening.id, proposal.id, receipt.id]
        if committed == 1 {
            let first = try store.appendQuestion(to: chat, content: "Narrow desks.", now: .now) { _ in }
            expected.append(first.id)
        }
        try #require(!store.context.hasChanges)

        // Each direction is read in its own fresh context. Do not prime the
        // conversation lookup by loading its child rows in the same reader.
        @MainActor func check(_ stage: String, _ ids: [UUID]) throws {
            let forward = ConversationStore(context: ModelContext(store.container))
            guard let parent = try forward.conversation(id: id) else { throw Injected.staged }
            let linked = parent.orderedMessages
            let reverse = ModelContext(store.container)
            let direct = try reverse.fetch(FetchDescriptor<StoredMessage>()).sorted { $0.index < $1.index }
            let relation = linked.filter { $0.role == .tool }.compactMap(\.toolCallID)
            let raw = direct.filter { $0.role == .tool }.compactMap(\.toolCallID)
            print("receipt71 \(route)/\(committed) \(stage) linked=\(linked.map(\.index)) direct=\(direct.map(\.index)) linkedIDs=\(relation) directIDs=\(raw)")
            #expect(linked.map(\.id) == ids, "linked \(stage)")
            #expect(direct.map(\.id) == ids, "direct \(stage)")
            #expect(relation == [call.id] && raw == [call.id], "receipt \(stage)")
            #expect(direct.allSatisfy { $0.conversation?.id == id }, "inverse \(stage)")
        }
        try check("before", expected)
        let when = Date.now
        if route == "fixtureSave" { fixture?.fault.rejectMessageSave(after: 0) }
        var rejected = false
        do {
            _ = try store.appendQuestion(to: chat, content: "Uncommitted steer.", now: when) { row in
                if route != "fixtureSave" {
                    // Reproduce append's pending state exactly. The product
                    // commitChatChange catch must perform the only rollback.
                    store.context.insert(row)
                    row.conversation = chat
                    chat.updatedAt = when
                    throw Injected.staged
                }
            }
        } catch Injected.staged {
            rejected = route != "fixtureSave"
        } catch {
            rejected = route == "fixtureSave" && fixture?.fault.count == 1
        }
        try #require(rejected)
        #expect(!store.context.hasChanges)
        try check("rolledBack", expected)
        let partial = try store.appendReply(to: chat, role: .assistant, content: "", now: .now, records: records) {
            $0.finishRawValue = ChatFinish.failed.rawValue
        }
        expected.append(partial.id)
        try check("partial", expected)
        try store.update(chat) { $0.recordJSON = Data("{}".utf8) }
        try check("metadata", expected)
    }
}
