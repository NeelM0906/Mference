#if DEBUG
import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct CompletedTailClockTests {
    @Test func idleEstimateAndSecondSummaryLeaveTheAnsweredFileUntouched() async throws {
        let now = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let clock = ChatSystemPrompt.dateNote(now: now)
        let model = AppModel.gemma4_12b
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let thread = try store.createConversation(model: model, now: now)
        try store.append(to: thread, role: .user, content: "Open.", now: now)
        try store.append(to: thread, role: .assistant, content: "Ready.", now: now)
        let text = String(repeating: "Cafe\u{301} schedule\n", count: 700)
        let file = try store.append(to: thread, role: .user, content: "Is this due today?", now: now) {
            $0.attachments = [.init(filename: "agenda.txt", kind: .document, byteCount: Int64(text.utf8.count), text: text)]
        }
        let bytes = try #require(file.attachmentsJSON)
        try #require(ChatSystemPrompt.dateAnchor(for: file) == file.index)
        try store.append(to: thread, role: .assistant, content: "Earlier reply.", now: now)
        var record = ChatRecord()
        record.prepare(base: ChatSystemPrompt.base(model: model), tools: nil, memory: nil,
                       context: [], date: clock, anchor: 0)
        record.summarize("Earlier exchange.", through: 1)
        try store.update(thread) { $0.recordJSON = record.saved }
        let budget = ContextBudget(model: model, listed: 0)
        let prior = ChatRequestBuilder.request(messages: thread.orderedMessages, record: record, model: model,
                                                seesImages: false, budget: budget, characters: budget.characters)
        try #require(prior.document?.message == file.id && prior.turns.count == 4)
        let usage = ContextUsage.measured(prior.turns, tools: [], budget: budget, record: record, shortened: [])
        let engine = ScriptedEngineService()
        let chat = ChatViewModel(service: engine, store: store)
        chat.now = { now }
        chat.select(thread.id)
        #expect(chat.contextUsage?.conversation == usage.conversation)
        // Just one retained exchange. A second summary is ineligible.
        chat.summarizeNow()
        await chat.waitUntilIdle()
        try #require(chat.errorMessage != nil && engine.requests.isEmpty)
        #expect(chat.chatRecords[thread.id]?.notes[file.index] == nil)
        chat.draft = "What date is tomorrow?"
        chat.send()
        await chat.waitUntilIdle()
        try #require(chat.errorMessage == nil && engine.requests.count == 1)
        let turns = engine.requests[0].turns
        try #require(turns.count == 5)
        #expect(turns[2].content.map { Data($0.utf8) } == prior.turns[2].content.map { Data($0.utf8) })
        #expect(turns[4].content == "What date is tomorrow?\n\n" + clock)
        #expect(chat.chatRecords[thread.id]?.lastRequest?.document == prior.document)
        #expect(file.attachmentsJSON == bytes)
    }
}
#endif
