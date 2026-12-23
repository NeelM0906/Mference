import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

// Fresh scripted services only. One tool batch, a normal answer, a reopen,
// ordinary Try Again, and another reopen. No real mail or calendar.
@MainActor
@Suite struct RestoredReceiptRetryTests {
    @Test func placedDraftAndDeclinedReminderRemainSeparate() async throws {
        try await exercise(draft: true, reminder: true, approveDraft: true)
    }

    @Test func reminderDeclineSurvivesOrdinaryRetry() async throws {
        try await exercise(draft: false, reminder: true, approveDraft: false)
    }

    @Test func placedDraftDoesNotBecomeASentMessage() async throws {
        try await exercise(draft: true, reminder: false, approveDraft: true)
    }

    @Test func declinedDraftDoesNotBecomeASentMessage() async throws {
        try await exercise(draft: true, reminder: false, approveDraft: false)
    }

    private func exercise(draft: Bool, reminder: Bool, approveDraft: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let mail = toolCall("draft_mail", ["subject": "Labels", "body": "Bring new labels."], id: "ink")
        let todo = toolCall("add_reminder", ["title": "Count the spools"], id: "spools")
        let calls = draft && reminder ? [mail, todo] : [draft ? mail : todo]
        let action = draft ? "Draft an email" + (reminder ? " and add a reminder" : "") : "Add a reminder"
        let first = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: calls), .init(content: "Two reels cost eight.")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(first, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        chat.draft = action + " and calculate two times four."
        chat.send()
        for call in calls {
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
            try #require(card.toolName == call.name)
            if call.name == mail.name {
                try #require(card.presentation.preview == "Bring new labels.")
            } else {
                try #require(card.presentation.summary.contains("Count the spools"))
            }
            let approve = call.name == mail.name && approveDraft
            try #require(chat.toolApprovals.answer(card.id, with: approve ? .approveOnce : .decline))
            #expect(!chat.toolApprovals.answer(card.id, with: .approveOnce))
        }
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        try #require(chat.toolApprovals.pending.isEmpty)
        await chat.waitUntilIdle()
        try #require(first.requests.count == 2)
        let id = try #require(chat.selectedID)
        let original = try #require(chat.messages.last?.content)
        let results = try #require(chat.selectedConversation?.orderedMessages.filter { $0.role == .tool })
        let ids = results.map(\.id)
        try #require(ids.count == calls.count && Set(ids).count == calls.count)
        let prepared = "I prepared a draft. I didn’t send it."
        let denied = "You declined the change. It didn’t run."
        if approveDraft { try #require(original.contains(prepared)) }
        if reminder || !approveDraft { try #require(original.contains(denied)) }

        let falseMail = "El mensaje ya se envió."
        let falseTodo = "リマインダーを保存しました。"
        let untrusted = "Two reels cost eight." + (draft ? "\n" + falseMail : "") + (reminder ? "\n" + falseTodo : "")
        let retry = ScriptedEngineService(replies: [.init(content: untrusted)])
        let restored = ChatViewModel(service: retry, store: ConversationStore(container: container),
                                     toolSettings: chat.toolSettings, plugins: fixture.plugins)
        restored.select(id)
        try #require(restored.messages.last?.content == original)
        restored.regenerate()
        try await ChatPipelineTests.waitUntil { !restored.isGenerating || !restored.toolApprovals.pending.isEmpty }
        try #require(restored.toolApprovals.pending.isEmpty)
        await restored.waitUntilIdle()
        try #require(retry.requests.count == 1)

        let after = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                  toolSettings: chat.toolSettings, plugins: fixture.plugins)
        after.select(id)
        let saved = try #require(after.selectedConversation)
        let rows = saved.orderedMessages.filter { $0.role == .tool }
        try #require(rows.map(\.id) == ids)
        let bytes = try #require(saved.recordJSON)
        let record = try JSONDecoder().decode(ChatRecord.self, from: bytes)
        for (row, call) in zip(rows, calls) {
            let mark: ToolResultMark = call.name == mail.name && approveDraft ? .done : .declined
            #expect(row.toolName == call.name && row.toolCallID == call.id)
            #expect(row.finishRawValue == ChatAction.settled.rawValue)
            #expect(record.toolResult(at: row.index) == mark)
        }
        #expect(fixture.calendar.todos.isEmpty)
        #expect(fixture.composer.body == (approveDraft ? "Bring new labels." : ""))
        #expect(await fixture.sender.sent.isEmpty)
        let text = try #require(restored.messages.last?.content)
        #expect(after.messages.last?.content == text)
        #expect(!text.contains(falseMail) && !text.contains(falseTodo))
        if approveDraft { #expect(text.contains(prepared)) }
        if reminder || !approveDraft { #expect(text.contains(denied)) }
    }
}
