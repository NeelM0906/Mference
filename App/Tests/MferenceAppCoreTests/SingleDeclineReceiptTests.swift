import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

@MainActor
@Suite struct SingleDeclineReceiptTests {
    private let decline = "You declined the change. It didn’t run."
    private let address = "haru@example.invalid"

    @Test func declinedDraftCannotLeaveAnUnsentConfirmationOnReopen() async throws {
        let field = "The requested address is \(address)."
        try await run(draft: true, prompt: "Draft an email to \(address) and show me the address.",
                      reply: "宛先：" + address + "。\nEl mensaje ya llegó.\n送信済みです。",
                      expected: field + "\n\n" + decline)
    }

    @Test func declinedReminderCannotLeaveAnInventedSave() async throws {
        try await run(draft: false, prompt: "Add a reminder and calculate five plus six.",
                      reply: "The sum is eleven.\nEl recordatorio se guardó.",
                      expected: decline + "\n\nI couldn’t verify the additional answer.")
    }

    @Test func onlyAnExplicitUserQuotationSurvivesDecline() async throws {
        let literal = "“The message was delivered.”"
        try await run(draft: true, prompt: "Draft an email and show my wording " + literal,
                      reply: literal + "\nThe message was delivered.",
                      expected: "Quoted from your request\n\n> " + literal + "\n\n" + decline)
    }

    @Test func ordinaryDeclineStaysShort() async throws {
        try await run(draft: false, prompt: "Add a reminder to check the paper size.",
                      reply: "Terminé.", expected: decline)
    }

    private func run(draft: Bool, prompt: String, reply: String, expected: String) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let proposal = draft
            ? toolCall("draft_mail", ["to": address, "subject": "Paper", "body": "Private proposal"], id: "paper")
            : toolCall("add_reminder", ["title": "Check the paper size"], id: "size")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [proposal]), .init(content: reply)
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(service, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        chat.draft = prompt
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let id = try #require(chat.selectedID)
        let card = try #require(chat.toolApprovals.current(for: id))
        if draft {
            try #require(card.presentation.kind == .mailDraft && card.presentation.preview == "Private proposal")
            try #require(card.presentation.summary.contains(address))
        } else {
            try #require(card.presentation.kind == .reminder && card.presentation.summary.contains("Check the paper size"))
        }
        try #require(chat.toolApprovals.answer(card.id, with: .decline))
        #expect(!chat.toolApprovals.answer(card.id, with: .approveOnce))
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        try #require(chat.toolApprovals.pending.isEmpty)
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2)
        let reopened = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                     plugins: fixture.plugins)
        reopened.select(id)
        let stored = try #require(reopened.selectedConversation)
        let rows = stored.orderedMessages.filter { $0.role == .tool }
        try #require(rows.count == 1 && rows[0].toolCallID == proposal.id)
        let bytes = try #require(stored.recordJSON)
        let record = try JSONDecoder().decode(ChatRecord.self, from: bytes)
        try #require(record.toolResult(at: rows[0].index) == .declined)
        #expect(!fixture.composer.isOpen && fixture.composer.body.isEmpty)
        #expect(fixture.calendar.todos.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
        #expect(chat.messages.last?.content == expected)
        #expect(reopened.messages.last?.content == expected)
    }
}
