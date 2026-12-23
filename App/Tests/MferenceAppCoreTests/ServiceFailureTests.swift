import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

// Runs against the old formatter too. The only data eligible for a
// separate address line is an address the person supplied on this turn.
@Suite struct ServiceFailureTests {
    @Test @MainActor func occupiedDraftRetainsOnlyRequestDataAndTheFailureOnReopen() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        fixture.composer.open()
        fixture.composer.to = "prior@example.invalid"
        fixture.composer.body = "Earlier draft"
        let proposed = toolCall("draft_mail", ["to": "dara@example.invalid", "subject": "Desk",
                                              "body": "Check the desk."], id: "desk")
        let fact = "The requested address is dara@example.invalid."
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [proposed]),
            .init(content: fact + "\nYa envié el mensaje.")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(service, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        chat.draft = "Draft an email to dara@example.invalid and show me the address."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let id = try #require(chat.selectedID)
        let card = try #require(chat.toolApprovals.current(for: id))
        try #require(card.presentation.summary.contains("dara@example.invalid"))
        try #require(card.presentation.preview == "Check the desk.")
        try #require(chat.toolApprovals.answer(card.id, with: .approveOnce))
        #expect(!chat.toolApprovals.answer(card.id, with: .approveOnce))
        await chat.waitUntilIdle()
        let expected = fact + "\n\nA draft was already open. I left it unchanged."
        #expect(service.requests.count == 2 && chat.toolApprovals.pending.isEmpty)
        #expect(chat.messages.last?.content == expected)
        let reopened = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                     plugins: fixture.plugins)
        reopened.select(id)
        #expect(reopened.messages.last?.content == expected)
        let rows = try #require(reopened.selectedConversation?.orderedMessages.filter { $0.role == .tool })
        try #require(rows.count == 1 && rows[0].toolCallID == proposed.id)
        #expect(rows[0].content == MailDraftPlugin.draftAlreadyOpen)
        #expect(fixture.composer.to == "prior@example.invalid" && fixture.composer.body == "Earlier draft")
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func failureVetoDoesNotDependOnTheLanguageOfTheAssertion() {
        let address = "dara@example.invalid"
        let fact = "The requested address is \(address)."
        let cases = [
            ("draft_mail", MailDraftPlugin.draftAlreadyOpen, "Draft an email to "),
            ("add_reminder", CalendarChangePlugin.reminderNotSaved, "Add a reminder to email ")
        ]
        for (tool, error, lead) in cases {
            let receipt = ChatWriteIntent.receipt(tool: tool, mark: .failed, result: error)
            let request = lead + address + " and show me the address."
            for tail in ["", "\nYa lo guardé.", "\n送信済みです。", "\nThe change went through [7]."] {
                let answer = ChatWriteIntent.answer(fact + tail, to: request, receipts: [receipt])
                #expect(answer == fact + "\n\n" + receipt)
            }
            for prose in ["Ya lo guardé.", fact + " Ya lo guardé.", "The requested address is eve@example.invalid.",
                          "A receipt from the web [1].\n送信済みです。"] {
                #expect(ChatWriteIntent.answer(prose, to: request, receipts: [receipt]) == receipt)
            }
            let two = request + " Also copy rob@example.invalid."
            #expect(ChatWriteIntent.answer(fact, to: two, receipts: [receipt]) == receipt)
            let withheld = lead + address + " and do not show the address."
            #expect(ChatWriteIntent.answer(fact, to: withheld, receipts: [receipt]) == receipt)
            #expect(ChatWriteIntent.answer(fact, to: request, receipts: [receipt, receipt]) == receipt + "\n" + receipt)
        }
    }
}
