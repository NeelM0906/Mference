import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct PersonalMemoryTests {
    @Test func correctionKeepsItsOriginalSourceAndCannotDuplicateAPausedFact() throws {
        let memory = MemoryStore(container: try AppModelContainer.inMemory())
        let chat = Conversation(title: "Cedar\nrenewal")
        memory.context.insert(chat)
        try memory.context.save()
        let fact = try #require(try memory.learn("Cedar costs $150", from: .chat(id: chat.id)))
        let other = try #require(try memory.add("Cedar costs $110"))
        try memory.setEnabled(other, false)
        try memory.edit(fact, text: "Cedar costs $120")
        #expect(fact.sourceID == chat.id)
        #expect(MemoryStore.provenance(fact).contains("Cedar renewal"))
        #expect(throws: MemoryStore.EditError.duplicate) {
            try memory.edit(fact, text: "  cedar costs $110  ")
        }
        #expect(try memory.enabledFacts() == ["Cedar costs $120"])
        #expect(!other.isEnabled)
        try ConversationStore(context: memory.context).update(chat) { $0.isPrivate = true }
        #expect(try memory.items().map(\.id) == [other.id])
    }

    @Test func legacyUnavailableSourcesStayOutOfPromptsAndSummariesWithoutDeletingData() throws {
        let container = try AppModelContainer.inMemory()
        let memory = MemoryStore(container: container)
        let chats = ConversationStore(container: container)
        let first = try chats.createConversation(model: .gemma4_12b)
        let second = try chats.createConversation(model: .gemma4_12b)
        let other = try chats.createConversation(model: .gemma4_12b)
        try memory.add("Keep this")
        try memory.learn("Old decision", from: .chat(id: first.id))
        try memory.learn("Old price", from: .chat(id: second.id))
        var record = ChatRecord()
        record.prepare(base: "Base", tools: nil, memory: ChatMemoryPrompt.text(facts: chats.rememberedFacts()),
                       context: [], date: "Today", anchor: 0)
        record.summarize("Old summary", through: 1)
        other.recordJSON = record.saved
        // Simulate older data that bypassed ConversationStore's normal forget path.
        first.isPrivate = true
        memory.context.delete(second)
        try memory.context.save()
        #expect(chats.rememberedFacts() == ["Keep this"])
        #expect(try memory.items().map(\.text) == ["Keep this"])
        #expect(try memory.count() == 1)
        try memory.migrateChatRecords()
        let data = try #require(other.recordJSON)
        #expect(!String(decoding: data, as: UTF8.self).contains("Old summary"))
        #expect(try memory.context.fetchCount(FetchDescriptor<MemoryItem>()) == 3)
        #expect(chats.rememberedFacts() == ["Keep this"])
    }

    @Test func reopeningAndMakingALegacyChatPublicCannotRestoreItsFactsInAnotherChat() async throws {
        let container = try AppModelContainer.inMemory()
        let writer = ConversationStore(container: container)
        let memory = MemoryStore(context: writer.context)
        let source = try writer.createConversation(model: .gemma4_12b)
        let other = try writer.createConversation(model: .gemma4_12b)
        let row = try writer.append(to: source, role: .user, content: "Keep this original question.")
        let sourceID = source.id, otherID = other.id, rowID = row.id
        let chatFact = "Legacy marigold token"
        let rowFact = "Legacy basalt token"
        let keep = "Independent birch token"
        try memory.learn(chatFact, from: .chat(id: sourceID))
        try memory.learn(rowFact, from: .message(id: rowID))
        let paused = try #require(try memory.learn("Paused pebble token", from: .message(id: rowID)))
        try memory.setEnabled(paused, false)
        try memory.add(keep)
        // Simulate a prior version that saved privacy without cleaning up facts.
        source.isPrivate = true
        try writer.context.save()

        let reopened = ConversationStore(context: ModelContext(container))
        let visible = MemoryStore(context: reopened.context)
        try visible.migrateChatRecords()
        try #require(try visible.enabledFacts() == [keep])
        try #require(try reopened.context.fetchCount(FetchDescriptor<MemoryItem>()) == 4)
        let service = ScriptedEngineService(replies: [.init(content: "Recorded.")])
        let chat = ChatViewModel(service: service, store: reopened)
        chat.select(sourceID)
        try #require(chat.isPrivate && chat.selectedID == sourceID)
        chat.setPrivate(false)
        try #require(!chat.isPrivate && !chat.privacyChangeFailed)
        #expect(try visible.enabledFacts() == [keep])
        let fresh = ConversationStore(context: ModelContext(container))
        let saved = try #require(try fresh.conversation(id: sourceID))
        #expect(!saved.isPrivate && saved.orderedMessages.map(\.id) == [rowID])
        #expect(try fresh.context.fetch(FetchDescriptor<MemoryItem>()).map(\.text) == [keep])

        chat.select(otherID)
        chat.draft = "What preferences are available?"
        chat.send()
        await chat.waitUntilIdle()
        try #require(chat.selectedID == otherID && service.requests.count == 1)
        let system = try #require(service.requests[0].turns.first?.content)
        #expect(system.contains(keep))
        #expect(!system.contains(chatFact) && !system.contains(rowFact))
    }

    @Test func onlyConfirmedScansSupplyFactsAndTheirSavedLabel() throws {
        let memory = MemoryStore(container: try AppModelContainer.inMemory())
        let scan = ScanRecord(kind: "receipt", title: "Cedar receipt", recognizedText: "Test")
        memory.context.insert(scan)
        try memory.context.save()
        let source = MemorySource.scan(id: scan.id, title: "Other receipt")
        #expect(try memory.learn("Paid $120", from: source) == nil)
        scan.isConfirmed = true
        try memory.context.save()
        let fact = try #require(try memory.learn("Paid $120", from: source))
        #expect(fact.sourceLabel == "Cedar receipt")
        #expect(MemoryStore.provenance(fact).contains("Cedar receipt"))
        memory.context.delete(scan)
        try memory.context.save()
        #expect(try memory.enabledFacts().isEmpty)
        #expect(throws: MemoryStore.EditError.unavailable) { try memory.edit(fact, text: "Stale edit") }
        #expect(throws: MemoryStore.EditError.unavailable) { try memory.setEnabled(fact, true) }
        #expect(try memory.learn("Paid $120", from: source) == nil)
        try memory.deleteAll()
        #expect(try memory.context.fetchCount(FetchDescriptor<MemoryItem>()) == 0)
    }
}
