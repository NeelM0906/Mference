import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct ChatRequestDateTests {
    @Test func steeringKeepsEachSendTimeAndLeavesTheQueueInOrder() async throws {
        let first = try #require(AppleChangeTools.dateTime("2031-04-17T23:55"))
        let second = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let third = try #require(AppleChangeTools.dateTime("2031-04-19T00:05"))
        let delivery = try #require(AppleChangeTools.dateTime("2031-04-20T00:05"))
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.search("read", query: "first")]),
            .init(content: "First reply"), .init(content: "Second reply")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, tools: StubToolbox())
        chat.setWebEnabled(true)
        // All three Sends happen before the first scripted tool round runs.
        chat.now = { first }
        chat.draft = "Check this"
        chat.send()
        chat.now = { second }
        let request = "Schedule a walkthrough tomorrow at 14:30."
        chat.draft = request
        chat.send()
        let pending = try #require(chat.queuedMessages.first)
        chat.now = { third }
        chat.draft = "And today?"
        chat.send()
        chat.steer(pending.id)
        #expect(chat.queuedMessages.map(\.text) == ["And today?"])
        chat.now = { delivery }
        await chat.waitUntilIdle()

        let conversation = try #require(chat.selectedConversation)
        let users = conversation.orderedMessages.filter { $0.role == .user }
        try #require(engine.requests.count == 3 && users.count == 3)
        #expect(users.map(\.createdAt) == [first, second, third])
        #expect(conversation.updatedAt == delivery)
        #expect(engine.requests[0].turns.last?.content == "Check this\n\n" + ChatSystemPrompt.dateNote(now: first))
        #expect(engine.requests[1].turns.last?.content == request + "\n\n" + ChatSystemPrompt.dateNote(now: second))
        #expect(engine.requests[2].turns.last?.content == "And today?\n\n" + ChatSystemPrompt.dateNote(now: third))
        let wrongDay = toolCall("create_event", ["title": "Walkthrough", "start": "2031-04-21T14:30"])
        #expect(ChatWriteIntent.uncertainTime(wrongDay, in: users[1].content, requestedAt: users[1].createdAt))
        #expect(chat.queuedMessages.isEmpty)
    }

    @Test func aHeldFileKeepsItsSendDateAfterStopAndALaterTurn() async throws {
        let folder = try FindTempFolder()
        let file = try folder.write("Dispatch.txt", "ALDER")
        let sent = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let later = try #require(AppleChangeTools.dateTime("2031-04-19T00:05"))
        let engine = ScriptedEngineService(replies: [
            .init(content: "Never shown", delay: .seconds(30)), .init(content: "Current"),
            .init(content: "Held"), .init(content: "New")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine)
        chat.now = { sent }
        chat.draft = "Hello"
        chat.send()
        try await ChatPipelineTests.waitUntil { !engine.requests.isEmpty }
        let question = "Has the deadline passed as of today?"
        chat.draft = question
        chat.attach([file])
        await chat.waitForAttachments()
        chat.send()
        let held = try #require(chat.queuedMessages.first)
        chat.stop()
        await chat.waitUntilIdle()

        chat.now = { later }
        await ChatPipelineTests.ask(chat, "What is the date?")
        #expect(chat.queuedMessages.map(\.id) == [held.id])
        chat.steer(held.id)
        await chat.waitUntilIdle()
        await ChatPipelineTests.ask(chat, "What is the date now?")
        try #require(engine.requests.count == 4)
        let content = try #require(engine.requests[2].turns.last?.content)
        #expect(content.contains("ALDER") && content.hasSuffix(question + "\n\n" + ChatSystemPrompt.dateNote(now: sent)))
        #expect(engine.requests[3].turns.last?.content?.hasSuffix(ChatSystemPrompt.dateNote(now: later)) == true)
        let row = try #require(chat.selectedConversation?.orderedMessages.first { $0.content == question })
        #expect(row.createdAt == sent && row.attachments == held.attachments)
        #expect(chat.queuedMessages.isEmpty)
    }

    @Test func scriptedAppleRetryUsesTheSavedQuestionDay() async throws {
        let sent = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let later = try #require(AppleChangeTools.dateTime("2031-04-19T00:05"))
        let engine = ScriptedEngineService(replies: [.init(content: "Yesterday"), .init(content: "Today")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine)
        let saved = try chat.store.createConversation(model: .apple, now: sent)
        try chat.store.append(to: saved, role: .user, content: "Which day?", now: sent)
        try chat.store.append(to: saved, role: .assistant, content: "Old", now: sent)
        chat.now = { later }
        chat.select(saved.id)
        chat.regenerate()
        await chat.waitUntilIdle()
        await ChatPipelineTests.ask(chat, "And today?")
        try #require(engine.requests.count == 2)
        #expect(engine.requests[0].turns.first?.content == ChatSystemPrompt.text(model: .apple, now: sent))
        #expect(engine.requests[1].turns.first?.content == ChatSystemPrompt.text(model: .apple, now: later))
    }

    @Test func diskRetryRepairsOnlyTheClockAndKeepsAttachmentBytes() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: "Mference.store")
        let sent = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let later = try #require(AppleChangeTools.dateTime("2031-04-19T00:05"))
        let day = ChatSystemPrompt.dateNote(now: sent)
        let otherDay = ChatSystemPrompt.dateNote(now: later)
        let question = "Has the deadline passed as of today?"
        let id: UUID
        let bytes: Data
        do {
            let store = ConversationStore(container: try AppModelContainer.make(at: file))
            let chat = try store.createConversation(model: .gemma4_12b, isPrivate: true, now: sent)
            id = chat.id
            let user = try store.append(to: chat, role: .user, content: question, now: sent) {
                $0.attachments = [.init(filename: "Notes.txt", kind: .document, byteCount: 5, text: "ALDER")]
            }
            bytes = try #require(user.attachmentsJSON)
            try store.append(to: chat, role: .assistant, content: "First", now: later)
            var record = ChatRecord()
            for value in [day, otherDay] {
                record.prepare(base: ChatSystemPrompt.base(model: .gemma4_12b), tools: nil, memory: nil,
                               context: [], date: value, anchor: user.index)
            }
            // Mimic a stored record from before date deduplication.
            record.add(day, after: user.index)
            record.add(otherDay, after: user.index)
            record.add("Keep this note", after: user.index)
            try store.update(chat) { $0.recordJSON = record.saved }
        }
        do {
            let store = ConversationStore(container: try AppModelContainer.make(at: file))
            let engine = ScriptedEngineService(replies: [.init(content: "Replacement"), .init(content: "Third")])
            let chat = ChatViewModel(service: engine, store: store)
            chat.now = { later }
            chat.select(id)
            chat.regenerate()
            await chat.waitUntilIdle()
            await ChatPipelineTests.ask(chat, "What day is it now?")
            try #require(engine.requests.count == 2)
            let content = try #require(engine.requests[0].turns.last?.content)
            #expect(content.contains("ALDER") && content.contains("Keep this note"))
            #expect(content.components(separatedBy: day).count == 2 && !content.contains(otherDay))
            #expect(engine.requests[1].turns.last?.content == "What day is it now?\n\n" + otherDay)
        }
        let reader = ConversationStore(container: try AppModelContainer.make(at: file))
        let chat = try #require(try reader.conversation(id: id))
        #expect(chat.orderedMessages.first?.attachmentsJSON == bytes)
        #expect(chat.orderedMessages.first?.content == question)
        let json = try #require(chat.recordJSON)
        let record = try JSONDecoder().decode(ChatRecord.self, from: json)
        #expect(record.notes[0]?.filter { $0 == day || $0 == otherDay } == [day])
        #expect(record.notes[0]?.contains("Keep this note") == true)
    }
}
