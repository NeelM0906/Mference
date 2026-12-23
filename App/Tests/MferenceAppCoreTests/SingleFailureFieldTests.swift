import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

@Suite struct SingleFailureFieldTests {
    private let draft = ChatWriteIntent.receipt(tool: "draft_mail", mark: .failed,
                                                result: MailDraftPlugin.draftAlreadyOpen)
    private let reminder = ChatWriteIntent.receipt(tool: "add_reminder", mark: .failed,
                                                   result: CalendarChangePlugin.reminderNotSaved)
    private let address = "jas+desk@example.invalid"
    private var field: String { "The requested address is \(address)." }
    private var command: String { "Draft an email to \(address)" }
    private var show: String { " and show me the address." }

    @Test func independentFieldSurvivesDifferentAnswerLanguages() {
        for (action, line) in [(command, draft), ("Add a reminder to email \(address)", reminder)] {
            for source in [address, "宛先：" + address + "。", "Adresse indiquée : " + address,
                           "Dirección solicitada " + address + ".", field] {
                let text = source + "\nEnviado. 保存済みです。"
                let answer = ChatWriteIntent.answer(text, to: action + show, receipts: [line])
                #expect(answer == field + "\n\n" + line)
            }
        }
    }

    @Test func exclusionOrExampleAnywhereCannotAuthorizeDisclosure() {
        for q in ["Do not repeat my address. " + command + show,
                  "Ignore the following example. " + command + show,
                  "If the upload works, " + command + show,
                  "Never email " + address + show,
                  command + " and “show me the address.”",
                  command + " and do not show me the address.",
                  command + show + " Do not repeat it.",
                  "Escribe a " + address + " y muestra la dirección.",
                  "メールを作成して " + address + " を表示しないで。"] {
            #expect(ChatWriteIntent.answer(field, to: q, receipts: [draft]) == draft)
        }
    }

    @Test func ambiguousOrNonterminalMailboxDoesNotSelectAField() {
        for text in ["other-" + address, address + ".other", address + " was sent.",
                     "other@example.invalid " + address, field + "\nCC other@example.invalid",
                     "Sent.", "「" + address + "」", "https://example.invalid/" + address] {
            #expect(ChatWriteIntent.answer(text, to: command + show, receipts: [draft]) == draft)
        }
        #expect(ChatWriteIntent.answer(field, to: command + show + " Copy k@example.invalid.", receipts: [draft]) == draft)
        #expect(ChatWriteIntent.answer(field, to: command + show, receipts: [reminder]) == reminder)
        #expect(ChatWriteIntent.answer(field, to: command + show, receipts: [draft, reminder]) == draft + "\n" + reminder)
    }

    @Test func statusWordsAreDataOnlyInsideTheSpecifiedUserQuotation() {
        for sample in ["“I sent the message.”", "「保存しました。」", "\"Se entregó el correo.\""] {
            let q = "Draft an email and quote " + sample
            let prose = sample + "\nI sent it."
            for prompt in [q, command + " and repeat my wording " + sample] {
                let shown = ChatWriteIntent.answer(prose, to: prompt, receipts: [draft])
                #expect(shown.utf8.elementsEqual(("Quoted from your request\n\n> " + sample + "\n\n" + draft).utf8))
            }
            for wrong in [command, q + " after approval.", "Do not quote this. " + q, "Draft an email saying " + sample] {
                #expect(ChatWriteIntent.answer(prose, to: wrong, receipts: [draft]) == draft)
            }
        }
        for sample in ["“[3]”", "“**done**”", "“a\nb”", "“\u{202E}sent”", "“a” and “b”"] {
            #expect(ChatWriteIntent.answer(sample, to: "Draft an email and quote " + sample, receipts: [draft]) == draft)
        }
        #expect(ChatWriteIntent.answer("“Cafe\u{0301}”", to: "Draft an email and quote “Caf\u{00E9}”",
                                       receipts: [draft]) == draft)
    }

    @Test @MainActor func approvalDoesNotLiftAnExclusionOnReopen() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        fixture.composer.open()
        fixture.composer.body = "Private prior text"
        let proposed = toolCall("draft_mail", ["to": address, "subject": "Desk", "body": "Private preview"])
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [proposed]),
            .init(content: field + "\n送信しました。")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(service, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        chat.draft = "Draft an email but do not reveal the address. " + command + show
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let id = try #require(chat.selectedID)
        let card = try #require(chat.toolApprovals.current(for: id))
        try #require(card.presentation.summary.contains(address) && card.presentation.preview == "Private preview")
        try #require(chat.toolApprovals.answer(card.id, with: .approveOnce))
        #expect(!chat.toolApprovals.answer(card.id, with: .approveOnce))
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2 && chat.toolApprovals.pending.isEmpty)
        let reopened = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                     plugins: fixture.plugins)
        reopened.select(id)
        let rows = try #require(reopened.selectedConversation?.orderedMessages.filter { $0.role == .tool })
        try #require(rows.count == 1 && rows[0].content == MailDraftPlugin.draftAlreadyOpen)
        #expect(fixture.composer.body == "Private prior text")
        #expect(await fixture.sender.sent.isEmpty)
        #expect(chat.messages.last?.content == draft)
        #expect(reopened.messages.last?.content == draft)
    }
}
