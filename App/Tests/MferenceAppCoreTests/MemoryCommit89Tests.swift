import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct MemoryCommit89Tests {
    // The task has been scheduled, but has not read any prompt yet. A source
    // change on this actor must not cancel it or let a stale fact reach it.
    @Test(arguments: ["insert", "enable", "delete"])
    func aMemoryCommitBeforeTheFirstRequestLeavesTheAnswerRunning(_ mode: String) async throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let memory = MemoryStore(context: store.context)
        let text = "Synthetic blue ticket"
        let fact = try #require(try memory.add(text))
        if mode == "enable" { try memory.setEnabled(fact, false) }
        let service = ScriptedEngineService(replies: [.init(content: "Recorded.")])
        let chat = ChatViewModel(service: service, store: store)
        chat.draft = "What do you remember?"
        chat.send()
        try #require(chat.isGenerating && service.requests.isEmpty)
        let extra = "Synthetic purple ticket"
        switch mode {
        case "insert": try memory.add(extra)
        case "enable": try memory.setEnabled(fact, true)
        default: try memory.delete(fact)
        }
        await chat.waitUntilIdle()
        try #require(service.requests.count == 1)
        let system = try #require(service.requests[0].turns.first?.content)
        #expect(system.contains(text) == (mode != "delete"))
        #expect(system.contains(extra) == (mode == "insert"))
        #expect(chat.messages.last?.content == "Recorded.")
        #expect(chat.rememberedCount == store.rememberedCount())
    }

    @Test(arguments: ["added", "unrelated", "consumed", "consumedWithAddition"])
    func aMemoryCommitRespectsTheActiveAnswerWhileAnotherChatIsSelected(_ path: String) async throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let memory = MemoryStore(context: store.context)
        let source = try store.createConversation(model: .gemma4_12b)
        let fact = "Synthetic indigo label"
        if path != "unrelated" { try memory.add("Existing setting") }
        let consumed = path == "consumed" || path == "consumedWithAddition"
        if consumed { try memory.learn(fact, from: .chat(id: source.id)) }
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.note("one")]),
            .init(content: "Declined.")
        ])
        let chat = ChatViewModel(service: service, store: store, plugins: [NotesPlugin(log: log)])
        chat.draft = "Note groceries"
        chat.send()
        defer { chat.stop() }
        let active = try #require(chat.selectedID)
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: active))
        let prompt = try #require(service.requests.first?.turns.first?.content)
        try #require(prompt.contains(fact) == consumed)
        chat.select(source.id)
        chat.draft = "Keep this draft"
        try #require(chat.isGenerating && chat.generatingConversationID == active)
        if path == "consumedWithAddition" {
            try memory.add("Another pending setting")
            try #require(chat.toolApprovals.current(for: active)?.id == card.id)
        } else if !consumed {
            try memory.learn(fact, from: .chat(id: source.id))
            #expect(chat.toolApprovals.current(for: active)?.id == card.id)
            #expect(chat.rememberedCount == store.rememberedCount())
        }
        if path != "added" { try memory.forget(learnedFrom: source.id) }
        if consumed {
            try #require(chat.toolApprovals.current(for: active) == nil)
        } else {
            try #require(chat.toolApprovals.current(for: active)?.id == card.id)
            try #require(chat.toolApprovals.answer(card.id, with: .decline))
        }
        await chat.waitUntilIdle()
        #expect(chat.selectedID == source.id && chat.draft == "Keep this draft")
        #expect(service.requests.count == (consumed ? 1 : 2))
        #expect(log.titles.isEmpty && chat.toolApprovals.pending.isEmpty)
    }

    @Test func replacementExemptsOnlyTheCommittingBookAndChat() {
        let first = ChatRecordBook(), second = ChatRecordBook()
        let source = UUID()
        let change = MemoryStore.Change.replacement(book: ObjectIdentifier(first), chat: source)
        func affected(_ book: ChatRecordBook, _ id: UUID) -> Bool {
            change.requiresInterruption(book: ObjectIdentifier(book), chat: id,
                                        memoryUsed: "Previous", currentMemory: nil)
        }
        #expect(!affected(first, source))
        #expect(affected(first, UUID()))
        #expect(affected(second, source))
    }

    // The only fact removed came in after the prompt was read. Keeping another
    // addition should make no difference to the pending approval in this chat.
    @Test(arguments: [false, true])
    func makingAnotherChatPrivatePreservesApprovalWhenOnlyNewFactsChanged(keepAnother: Bool) async throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let memory = MemoryStore(context: store.context)
        let source = try store.createConversation(model: .gemma4_12b)
        let original = "Existing green label"
        let removed = "Later silver label"
        let kept = "Later orange label"
        try memory.add(original)
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.note("one")]),
            .init(content: "Declined."),
            .init(content: "New turn.")
        ])
        let chat = ChatViewModel(service: service, store: store, plugins: [NotesPlugin(log: log)])
        chat.draft = "Note groceries"
        chat.send()
        defer { chat.stop() }
        let active = try #require(chat.selectedID)
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: active))
        let first = try #require(service.requests.first?.turns.first?.content)
        try #require(first.contains(original) && !first.contains(removed) && !first.contains(kept))
        chat.select(source.id)
        chat.draft = "Leave this text here"
        try memory.learn(removed, from: .chat(id: source.id))
        if keepAnother { try memory.add(kept) }
        try #require(store.rememberedFacts().contains(removed))
        try #require(chat.toolApprovals.current(for: active)?.id == card.id)
        chat.setPrivate(true)
        try #require(chat.isPrivate && source.isPrivate && !chat.privacyChangeFailed)
        let remaining = store.rememberedFacts()
        try #require(remaining.contains(original) && !remaining.contains(removed))
        try #require(remaining.contains(kept) == keepAnother)
        #expect(chat.rememberedCount == remaining.count)
        try #require(chat.toolApprovals.current(for: active)?.id == card.id)
        try #require(chat.toolApprovals.answer(card.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(chat.selectedID == source.id && chat.draft == "Leave this text here")
        #expect(log.titles.isEmpty && chat.toolApprovals.pending.isEmpty)
        try #require(service.requests.count == 2)
        let second = try #require(service.requests[1].turns.first?.content)
        #expect(second.contains(original) && !second.contains(removed) && !second.contains(kept))
        chat.select(active)
        chat.draft = "What labels are current?"
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 3)
        let next = try #require(service.requests[2].turns.first?.content)
        #expect(next.contains(original) && !next.contains(removed))
        #expect(next.contains(kept) == keepAnother)
    }

    @Test func makingTheFailedChatPrivateKeepsItsRetryAndRefreshesItsPrompt() async throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let memory = MemoryStore(context: store.context)
        let source = try store.createConversation(model: .gemma4_12b)
        let removed = "Retired copper label"
        try memory.learn(removed, from: .chat(id: source.id))
        let service = ScriptedEngineService(replies: [
            .init(content: "", error: .busy), .init(content: "Recovered.")
        ])
        let chat = ChatViewModel(service: service, store: store)
        chat.select(source.id)
        chat.draft = "Describe a square."
        chat.send()
        await chat.waitUntilIdle()
        let error = try #require(chat.errorMessage)
        let tail = try #require(chat.messages.last?.id)
        let selection = chat.modelSelectionID
        try #require(chat.canRetryAfterError && chat.canRequestReply)
        try #require(service.requests.first?.turns.first?.content?.contains(removed) == true)
        chat.setPrivate(true)
        try #require(chat.isPrivate && source.isPrivate && !chat.privacyChangeFailed)
        try #require(chat.errorMessage == error && chat.messages.last?.id == tail)
        try #require(chat.canRetryAfterError && chat.canRequestReply)
        #expect(chat.modelSelectionID == selection && source.model == chat.model)
        #expect(source.orderedMessages.last?.id == tail)
        chat.regenerate()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2)
        let retry = service.requests[1]
        #expect(retry.options.privatePrefixScope == source.id)
        try #require(!retry.turns.isEmpty)
        #expect(!retry.turns.contains { $0.content?.contains(removed) == true })
        #expect(chat.messages.last?.content == "Recovered.")
        #expect(chat.errorMessage == nil && chat.selectedID == source.id)
    }
}
