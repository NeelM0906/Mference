import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

@MainActor
@Suite struct GroupedReceiptTests {
    private let notice = "I’m showing only the action results. Any additional request is still unanswered."
    private let mail = "Draft — I prepared a draft. I didn’t send it."
    private let saved = "Reminder — I added a reminder to To-dos. Apple Reminders sync is unconfirmed."
    private let decline = "You declined the change. It didn’t run."
    private let literal = "El aviso se envió. 送信済みです。"
    private let title = "Pack the key"

    private func request(_ body: String) -> String {
        "Draft an email saying “" + body + "” and add a reminder “" + title + "” and show me the draft body."
    }

    @Test func humanApprovedLiteralHasNoBareDuplicateOrDeliveryClaim() async throws {
        try await run(request(literal), body: literal, declineReminder: true,
                      expected: mail + "\nReminder — " + decline + "\n\nApproved draft body\n\n> " + literal)
    }

    @Test func declinedDraftDoesNotExposeTheProposedOrPriorText() async throws {
        try await run(request(literal), body: literal, declineMail: true,
                      expected: "Draft — " + decline + "\n" + saved + "\n\n" + notice)
    }

    @Test func occupiedComposerAndSavedReminderRetainBothOutcomes() async throws {
        try await run(request(literal), body: literal, occupied: true, reversed: true,
                      expected: saved + "\nDraft — A draft was already open. I left it unchanged.\n\n" + notice)
    }

    @Test func anAdditionalQuestionCannotTurnTwoLocalChangesIntoDelivery() async throws {
        try await run("Draft an email and add a reminder and calculate the subtotal.", body: literal,
                      expected: mail + "\n" + saved + "\n\n" + notice)
    }

    @Test func approvalDoesNotAuthorizeChangedOrUnrequestedText() async throws {
        for prompt in [request("Different source"), request(literal).replacingOccurrences(of: "show me", with: "do not show"),
                       request(literal) + " Only if the message was sent.",
                       "Draft an email and add a reminder and show the draft body from the files."] {
            try await run(prompt, body: literal, expected: mail + "\n" + saved + "\n\n" + notice)
        }
    }

    @Test func inlineMarkupAndSourceLabelsAreNeverPromotedByTheApproval() async throws {
        let body = "File A [1] and file B [2] **sent**"
        try await run(request(body), body: body, expected: mail + "\n" + saved + "\n\n" + notice)
    }

    @Test func userLiteralAndPreviewMustMatchAsBytes() async throws {
        try await run(request("Caf\u{00E9}"), body: "Cafe\u{0301}",
                      expected: mail + "\n" + saved + "\n\n" + notice)
    }

    @Test func aRealLocalSaveCannotPromoteItsTitleIntoDeliveryStatus() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let draft = toolCall("draft_mail", ["subject": "Letter", "body": literal], id: "mail")
        let todo = toolCall("add_reminder", ["title": "Your message was sent."], id: "item")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [draft, todo]),
            .init(content: "送信済みです。")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(service, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Draft an email and add a reminder."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        try #require(chat.toolApprovals.pending.isEmpty)
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2 && fixture.calendar.todos.count == 1)
        #expect(fixture.composer.body == literal)
        #expect(await fixture.sender.sent.isEmpty)
        #expect(chat.messages.last?.content == mail + "\n" + saved + "\n\n" + notice)
    }

    @Test func retryPreservesFailedOrDeclinedDraftAlongsideOneSavedReminder() async throws {
        try await run(request(literal), body: literal, occupied: true, reversed: true, verifyRetry: true,
                      expected: saved + "\nDraft — A draft was already open. I left it unchanged.\n\n" + notice)
        try await run(request(literal), body: literal, declineMail: true, verifyRetry: true,
                      expected: "Draft — " + decline + "\n" + saved + "\n\n" + notice)
    }

    private func run(_ request: String, body: String, occupied: Bool = false, declineMail: Bool = false,
                     declineReminder: Bool = false, reversed: Bool = false, verifyRetry: Bool = false, expected: String) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        if occupied {
            fixture.composer.open()
            fixture.composer.body = "Prior private content"
        }
        let draft = toolCall("draft_mail", ["subject": "Workshop", "body": body], id: "letter")
        let todo = toolCall("add_reminder", ["title": title], id: "todo")
        let batch = reversed ? [todo, draft] : [draft, todo]
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: batch),
            .init(content: "Draft:\n" + body + "\n\nEl aviso se envió. 送信済みです。\nI sent it. [1]")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(service, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        chat.draft = request
        chat.send()
        for call in batch {
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
            if call.name == draft.name {
                try #require(card.presentation.kind == .mailDraft && card.presentation.preview == body)
            } else {
                try #require(card.presentation.kind == .reminder && card.presentation.summary.contains(title))
            }
            let deny = call.name == draft.name ? declineMail : declineReminder
            try #require(chat.toolApprovals.answer(card.id, with: deny ? .decline : .approveOnce))
            #expect(!chat.toolApprovals.answer(card.id, with: .approveOnce))
        }
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        try #require(chat.toolApprovals.pending.isEmpty)
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2)
        #expect(await fixture.sender.sent.isEmpty)
        #expect(fixture.calendar.todos.count == (declineReminder ? 0 : 1))
        #expect(fixture.composer.body == (occupied ? "Prior private content" : declineMail ? "" : body))
        let id = try #require(chat.selectedID)
        let reopened = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                     plugins: fixture.plugins)
        reopened.select(id)
        let savedChat = try #require(reopened.selectedConversation)
        let rows = savedChat.orderedMessages.filter { $0.role == .tool }
        try #require(rows.count == 2 && rows[0].id != rows[1].id)
        let data = try #require(savedChat.recordJSON)
        let record = try JSONDecoder().decode(ChatRecord.self, from: data)
        for (call, row) in zip(batch, rows) {
            #expect(row.toolCallID == call.id)
            let draftMark: ToolResultMark = declineMail ? .declined : occupied ? .failed : .done
            let reminderMark: ToolResultMark = declineReminder ? .declined : .done
            #expect(record.toolResult(at: row.index) == (call.name == draft.name ? draftMark : reminderMark))
        }
        let actual = try #require(chat.messages.last?.content)
        let restored = try #require(reopened.messages.last?.content)
        #expect(actual.utf8.elementsEqual(expected.utf8))
        #expect(restored.utf8.elementsEqual(expected.utf8))
        guard verifyRetry else { return }
        try #require(restored == expected)
        let ids = rows.map(\.id)
        let retry = ScriptedEngineService(replies: [.init(content: "Two reels cost eight.\nEl mensaje ya se envió.")])
        let rewrite = ChatViewModel(service: retry, store: ConversationStore(container: container),
                                    toolSettings: chat.toolSettings, plugins: fixture.plugins)
        rewrite.select(id)
        rewrite.regenerate()
        try await ChatPipelineTests.waitUntil { !rewrite.isGenerating || !rewrite.toolApprovals.pending.isEmpty }
        try #require(rewrite.toolApprovals.pending.isEmpty)
        await rewrite.waitUntilIdle()
        try #require(retry.requests.count == 1)
        let again = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                  toolSettings: chat.toolSettings, plugins: fixture.plugins)
        again.select(id)
        let finalChat = try #require(again.selectedConversation)
        let results = finalChat.orderedMessages.filter { $0.role == .tool }
        try #require(results.map(\.id) == ids)
        let bytes = try #require(finalChat.recordJSON)
        let marks = try JSONDecoder().decode(ChatRecord.self, from: bytes)
        for (before, after) in zip(rows, results) {
            let original = try #require(record.toolResult(at: before.index))
            #expect(marks.toolResult(at: after.index) == original)
        }
        let answer = try #require(again.messages.last?.content)
        #expect(rewrite.messages.last?.content == answer)
        #expect(answer.hasPrefix(expected.components(separatedBy: "\n\n")[0]))
        #expect(!answer.contains("El mensaje") && !answer.contains(body) && !answer.contains("Prior private content"))
        #expect(fixture.calendar.todos.count == 1)
        #expect(fixture.composer.body == (occupied ? "Prior private content" : ""))
        #expect(await fixture.sender.sent.isEmpty)
    }
}
