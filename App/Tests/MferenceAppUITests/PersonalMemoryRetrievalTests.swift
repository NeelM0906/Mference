#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

/// The scripted service records the real app request. These checks verify
/// prompt inclusion and saved provenance, without inferring engine replay.
@MainActor
@Suite struct PersonalMemoryRetrievalTests {
    private func ask(_ chats: ConversationStore, in id: UUID) async throws -> [ChatTurn] {
        let service = ScriptedEngineService(fallback: .init(content: "Okay."))
        let chat = ChatViewModel(service: service, store: chats)
        chat.select(id)
        try #require(chat.selectedID == id)
        // Reopening alone does not prove any fact was included in a request.
        #expect(chat.chatRecords[id]?.lastRequest == nil)
        #expect(chat.chatRecords[id]?.sections.contains(where: { $0.kind == .memory }) != true)
        chat.draft = "What should we check next?"
        chat.send()
        await chat.waitUntilIdle()
        try #require(chat.errorMessage == nil && service.requests.count == 1)
        let request = try #require(service.requests.first)
        let header = try #require(request.turns.first)
        #expect(header.role == .system)
        let record = try #require(chat.chatRecords[id])
        #expect(record.lastRequest?.turns == request.turns)
        #expect(header.content == record.sections.map(\.text).joined(separator: "\n\n"))
        return request.turns
    }

    @Test func aCorrectionKeepsItsSourceButADeletedFactCannotReturnAfterRelaunch() async throws {
        let folder = URL.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(path: "Mference.store")
        let old = "Cedar quote OLD-571"
        let corrected = "Cedar quote CURRENT-283"
        let sourceID: UUID
        let rowID: UUID
        let targetID: UUID
        let memoryID: UUID
        let provenance: String
        do {
            let container = try AppServices.openStore(at: file)
            let chats = ConversationStore(container: container)
            let source = try chats.createConversation(model: .gemma4_12b)
            sourceID = source.id
            try chats.update(source) { $0.title = "Cedar renewal" }
            let row = try chats.append(to: source, role: .user, content: old)
            rowID = row.id
            let item = try #require(ChatMessageItem.items(from: [row]).first)
            let memory = MemoryStore(container: container)
            let result = try memory.remember(item, in: sourceID, text: old)
            try #require(result == .saved)
            let target = try chats.createConversation(model: .gemma4_12b)
            targetID = target.id
            let turns = try await ask(chats, in: targetID)
            #expect(turns.first?.content?.contains(old) == true)
            let list = LiveMemoryListModel(store: memory)
            let entry = try #require(list.memories.first)
            memoryID = entry.id
            provenance = entry.source
            #expect(entry.isEnabled && entry.source.contains("Cedar renewal"))
            #expect(SettingsView.save(.existing(entry), text: corrected, in: list) == nil)
            try chats.update(source) { $0.title = "Renamed after saving" }
        }
        do {
            let container = try AppServices.openStore(at: file)
            let chats = ConversationStore(context: ModelContext(container))
            let memory = MemoryStore(context: chats.context)
            let list = LiveMemoryListModel(store: memory)
            let entry = try #require(list.memories.first)
            #expect(entry.id == memoryID && entry.text == corrected && entry.isEnabled)
            #expect(entry.source == provenance)
            #expect(!entry.source.contains("Renamed after saving"))
            let saved = try #require(try memory.items().first)
            #expect(saved.id == entry.id && saved.sourceKind == "message" && saved.sourceID == rowID)
            #expect(entry.source == MemoryStore.provenance(saved))
            let turns = try await ask(chats, in: targetID)
            #expect(turns.first?.content?.contains(corrected) == true)
            for marker in [old, "Cedar renewal", "Renamed after saving", rowID.uuidString] {
                #expect(!turns.contains { $0.content?.contains(marker) == true })
            }

            // Record a summary derived from the corrected fact in another
            // chat so forgetting must also remove that hidden copy.
            let target = try #require(try chats.conversation(id: targetID))
            let records = ChatRecordBook()
            records.load(target)
            try records.commitSummary("Derived from " + corrected, through: 1, for: target, in: chats)
            let summarized = try #require(target.recordJSON)
            try #require(String(decoding: summarized, as: UTF8.self).contains(corrected))
            SettingsView.confirmDelete(entry, in: list)
            #expect(list.lastError == nil && list.memories.isEmpty)
        }
        do {
            let container = try AppServices.openStore(at: file)
            let chats = ConversationStore(context: ModelContext(container))
            let list = LiveMemoryListModel(store: MemoryStore(context: chats.context))
            #expect(list.lastError == nil && list.memories.isEmpty)
            #expect(try chats.context.fetchCount(FetchDescriptor<MemoryItem>()) == 0)
            let source = try #require(try chats.conversation(id: sourceID))
            #expect(source.orderedMessages.first?.content == old)
            let data = try #require(try chats.conversation(id: targetID)?.recordJSON)
            #expect(!String(decoding: data, as: UTF8.self).contains(corrected))
            let turns = try await ask(chats, in: targetID)
            for marker in [old, corrected] {
                #expect(!turns.contains { $0.content?.contains(marker) == true })
            }
        }
    }

    @Test(arguments: [true, false])
    func revokingAChatSourceRemovesItsFactFromTheNextRequest(_ makePrivate: Bool) async throws {
        let container = try AppModelContainer.inMemory()
        let chats = ConversationStore(container: container)
        let source = try chats.createConversation(model: .gemma4_12b)
        let target = try chats.createConversation(model: .gemma4_12b)
        let text = "Renewal SOURCE-381"
        let row = try chats.append(to: source, role: .user, content: text)
        let item = try #require(ChatMessageItem.items(from: [row]).first)
        let memory = MemoryStore(container: container)
        let result = try memory.remember(item, in: source.id, text: text)
        try #require(result == .saved)
        try memory.add("Retain MANUAL-713")
        let before = try await ask(chats, in: target.id)
        try #require(before.first?.content?.contains(text) == true)

        if makePrivate { try chats.update(source) { $0.isPrivate = true } }
        else { try chats.delete(source) }
        let fresh = ConversationStore(context: ModelContext(container))
        let list = LiveMemoryListModel(store: MemoryStore(context: fresh.context))
        #expect(list.memories.map(\.text) == ["Retain MANUAL-713"])
        let after = try await ask(fresh, in: target.id)
        #expect(after.first?.content?.contains("MANUAL-713") == true)
        #expect(!after.contains { $0.content?.contains(text) == true })
    }

    @Test func enabledAndIncludedAreDifferentWhenThePromptIsFull() async throws {
        let container = try AppModelContainer.inMemory()
        let memory = MemoryStore(container: container)
        let chats = ConversationStore(container: container)
        let target = try chats.createConversation(model: .gemma4_12b)
        for index in 0...ChatMemoryPrompt.maxFacts {
            try memory.add("Preference [\(index)]", now: Date(timeIntervalSince1970: Double(index)))
        }
        let list = LiveMemoryListModel(store: memory)
        let oldest = try #require(list.memories.last)
        let newest = try #require(list.memories.first)
        #expect(oldest.isEnabled && newest.isEnabled)
        let before = try await ask(chats, in: target.id)
        #expect(before.first?.content?.contains(newest.text) == true)
        #expect(before.first?.content?.contains(oldest.text) == false)

        list.setEnabled(newest.id, false)
        let fresh = ConversationStore(context: ModelContext(container))
        let reopened = LiveMemoryListModel(store: MemoryStore(context: fresh.context))
        #expect(reopened.memories.first { $0.id == newest.id }?.isEnabled == false)
        let after = try await ask(fresh, in: target.id)
        #expect(after.first?.content?.contains(oldest.text) == true)
        #expect(!after.contains { $0.content?.contains(newest.text) == true })

        reopened.setEnabled(newest.id, true)
        #expect(reopened.lastError == nil)
        let enabled = ConversationStore(context: ModelContext(container))
        let restored = try await ask(enabled, in: target.id)
        #expect(restored.first?.content?.contains(newest.text) == true)
        #expect(restored.first?.content?.contains(oldest.text) == false)
    }
}
#endif
