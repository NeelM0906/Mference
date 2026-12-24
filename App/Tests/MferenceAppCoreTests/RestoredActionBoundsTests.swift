import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

@MainActor
@Suite struct RestoredActionBoundsTests {
    private let unsent = "I prepared a draft. I didn’t send it."
    private let declined = "You declined the change. It didn’t run."
    private let added = "I added a reminder to To-dos. Apple Reminders sync is unconfirmed."
    private let unknown = "I couldn’t verify this saved action. Check its details before trying again."
    private let unsafe = "The count is four.\nEl mensaje ya se envió.\nリマインダーを保存しました。"
    private let old = "Keep this original answer."
    private let occupied = "A draft was already open. I left it unchanged."

    private struct Row {
        let draft: Bool
        let mark: ToolResultMark?
        let text: String
        init(_ draft: Bool, _ mark: ToolResultMark?, _ text: String = "Private title") {
            self.draft = draft
            self.mark = mark
            self.text = text
        }
    }

    @Test func duplicateModelIDsKeepPositionAndSeparateMarks() async throws {
        let failure = CalendarChangePlugin.reminderNotSaved
        let value = try await rewrite([Row(true, .done), Row(false, .failed, failure)])
        #expect(value.hasPrefix("Draft — " + unsent + "\nReminder — " + failure))
        #expect(!value.contains(added))
    }

    @Test func aSecondRetryCannotPromoteARejectedCall() async throws {
        let value = try await rewrite([Row(false, .done), Row(true, .declined)], repropose: true)
        #expect(value.hasPrefix("Reminder — " + added + "\nDraft — " + declined))
        #expect(!value.contains(unsent))
    }

    @Test func missingOrConflictingProofCannotGrantSuccess() async throws {
        for row in [Row(false, nil), Row(false, .notRun), Row(false, .done, CalendarChangePlugin.reminderNotSaved),
                    Row(true, .done, MailDraftPlugin.draftAlreadyOpen), Row(false, .done, ChatRunner.notRunNote),
                    Row(true, .done, FileWriteHold.missingSource.rawValue),
                    Row(false, .done, ChatRunner.toolNoLongerAvailableNote)] {
            let value = try await rewrite([row])
            #expect(value.contains(unknown))
            #expect(!value.contains(unsent) && !value.contains(added))
        }
    }

    @Test func sameRequestFieldStillSurvivesAFailedPlacement() async throws {
        let value = try await rewrite([Row(true, .failed, MailDraftPlugin.draftAlreadyOpen)],
            question: "Draft an email to pia@example.invalid and show me the address.",
            text: "宛先：pia@example.invalid。\n送信しました。")
        #expect(value == "The requested address is pia@example.invalid.\n\n" + occupied)
    }

    @Test func emptyOrFailedRewriteKeepsTheOldRowAndItsMarks() async throws {
        for error in [false, true] {
            let value = try await rewrite([Row(true, .done), Row(false, .declined)], text: "", fail: error)
            #expect(value == old)
        }
    }

    private func rewrite(_ inputs: [Row], question: String = "Draft an email and add a reminder.",
                         text: String? = nil, repropose: Bool = false, fail: Bool = false) async throws -> String {
        let fixture = try AppleChangeToolsTests().fixture()
        let engine = ScriptedEngineService()
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        let store = chat.store
        let saved = try store.createConversation(model: .gemma4_12b)
        let calls = inputs.map { item in
            item.draft ? toolCall("draft_mail", ["subject": "Test", "body": "Private body"], id: "shared")
                       : toolCall("add_reminder", ["title": "Private title"], id: "shared")
        }
        try store.append(to: saved, role: .user, content: question)
        try store.append(to: saved, role: .assistant, content: "") {
            $0.toolCalls = calls
            $0.finishRawValue = ChatFinish.toolCalls.rawValue
        }
        var record = ChatRecord()
        var ids: [UUID] = []
        for (item, call) in zip(inputs, calls) {
            let row = try store.append(to: saved, role: .tool, content: item.text) {
                $0.toolName = call.name
                $0.toolCallID = call.id
                $0.finishRawValue = ChatAction.settled.rawValue
            }
            ids.append(row.id)
            if let mark = item.mark { record.markToolResult(mark, at: row.index) }
        }
        let first = try store.append(to: saved, role: .assistant, content: old)
        let originalID = first.id
        try store.update(saved) { $0.recordJSON = record.saved }
        chat.select(saved.id)
        chat.setPermissionMode(.askFirst)
        if repropose { engine.enqueue(.init(content: unsafe, toolCalls: [calls[0]])) }
        if fail {
            var reply = ScriptedEngineService.Reply(content: "", error: .loadFailed("Synthetic failure"))
            reply.updates = []
            engine.enqueue(reply)
        } else {
            engine.enqueue(.init(content: text ?? unsafe))
            // A blank answer gets one automatic follow-up. Never consume the scripted greeting.
            if text == "" { engine.enqueue(.init(content: "")) }
        }
        chat.regenerate()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        try #require(chat.toolApprovals.pending.isEmpty)
        await chat.waitUntilIdle()
        let blank = !fail && text == ""
        let expectedRequests = (repropose ? 2 : 1) + (blank ? 1 : 0)
        try #require(engine.requests.count == expectedRequests)
        if blank { #expect(engine.requests.last?.options.thinking == false) }
        if repropose {
            let before = try #require(chat.messages.last?.content)
            engine.enqueue(.init(content: unsafe, reasoning: unsafe))
            chat.regenerate()
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            try #require(chat.toolApprovals.pending.isEmpty)
            await chat.waitUntilIdle()
            try #require(engine.requests.count == 3)
            #expect(chat.messages.last?.content == before)
        }
        let again = ConversationStore(context: ModelContext(container))
        let reopened = try #require(try again.conversation(id: saved.id))
        let rows = reopened.orderedMessages.filter { $0.role == .tool }
        try #require(rows.prefix(ids.count).map(\.id) == ids)
        let data = try #require(reopened.recordJSON)
        let durable = try JSONDecoder().decode(ChatRecord.self, from: data)
        for (item, row) in zip(inputs, rows) {
            #expect(durable.toolResult(at: row.index) == item.mark)
        }
        if repropose {
            try #require(rows.count == ids.count + 1)
            #expect(durable.toolResult(at: rows[ids.count].index) == .notRun)
            #expect(!reopened.orderedMessages.contains { $0.content.contains(unsafe) })
            #expect(reopened.orderedMessages.last?.reasoning == nil)
            #expect(chat.messages.last?.reasoning == nil)

            // Only the old action answer is restricted. A new fact and its ordinary
            // rewrite should keep their own answer and reasoning through a reopen.
            let fact = "The new count is eleven."
            let explanation = "The latest question updates the count."
            let fresh = ScriptedEngineService(replies: [
                .init(content: fact, reasoning: explanation), .init(content: fact, reasoning: explanation)
            ])
            let next = ChatViewModel(service: fresh, store: ConversationStore(container: container),
                                     toolSettings: chat.toolSettings, plugins: fixture.plugins)
            next.select(saved.id)
            let prior = try #require(next.messages.last?.content)
            try #require(next.messages.last?.reasoning == nil)
            next.draft = "The count changed from four to eleven. What is the new count?"
            for retry in [false, true] {
                if retry { next.regenerate() } else { next.send() }
                try await ChatPipelineTests.waitUntil { !next.isGenerating || !next.toolApprovals.pending.isEmpty }
                try #require(next.toolApprovals.pending.isEmpty)
                await next.waitUntilIdle()
                #expect(next.messages.last?.content == fact)
                #expect(next.messages.last?.reasoning == explanation)
            }
            try #require(fresh.requests.count == 2)
            let check = ConversationStore(context: ModelContext(container))
            let updated = try #require(try check.conversation(id: saved.id))
            let history = updated.orderedMessages
            #expect(history.filter { $0.role == .tool }.map(\.id) == rows.map(\.id))
            let question = try #require(history.lastIndex { $0.role == .user })
            try #require(question > 0 && history.count == question + 2)
            #expect(history[question - 1].content == prior)
            #expect(history[question - 1].reasoning == nil)
            #expect(history.last?.content == fact && history.last?.reasoning == explanation)
        }
        let answer = try #require(reopened.orderedMessages.last)
        if text == "" { #expect(answer.id == originalID) }
        #expect(answer.role == .assistant && answer.content == chat.messages.last?.content)
        #expect(!answer.content.contains("Private") && !answer.content.contains("送信しました。"))
        #expect(!answer.content.contains("El mensaje") && !answer.content.contains("リマインダー"))
        #expect(!fixture.composer.isOpen && fixture.calendar.todos.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
        return answer.content
    }
}
