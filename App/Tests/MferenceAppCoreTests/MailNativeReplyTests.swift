import Foundation
@testable import MferenceAppCore
import Testing

/// A permission prompt is the last suspension before dispatch. Never touch Mail.
@MainActor private final class PromptSender: MailSending {
    var duringPrompt: (@MainActor () async -> Void)?
    var sent: [MailDraft] = []

    func send(_ draft: MailDraft) async throws {
        try await send(draft, whileCurrent: { true })
    }

    func send(_ draft: MailDraft, whileCurrent: @escaping @MainActor @Sendable () -> Bool) async throws {
        await duringPrompt?()
        guard whileCurrent() else { throw MailSendError.scriptFailed("Selection changed.") }
        sent.append(draft)
    }
}

@MainActor
@Suite struct MailNativeReplyTests {
    private func item(_ id: Int64) -> MailMessageSummary {
        MailMessageSummary(rowID: id, messageID: "<\(id)@source.invalid>", senderName: "Desk",
                           senderAddress: "desk@example.invalid", subject: "Repair",
                           snippet: "", date: .now, isRead: true, mailbox: MailboxRef(url: "imap://A/INBOX"))
    }

    private func prepare() async -> (MailInboxModel, PromptSender) {
        let first = item(1)
        let source = InMemoryMailSource(messages: [first, item(2)], bodies: [
            first.messageID: MailBody(text: "Can you confirm?", headers: ["reply-to": "a+desk@example.invalid"])
        ])
        let sender = PromptSender()
        let assistant = AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice, answer: "{}"),
                                          fallback: nil)
        let model = MailInboxModel(source: source, assistant: assistant, drafter: nil, sender: sender,
                                   broker: RecordingPermissionBroker(), mailApp: FixedMailApp())
        await model.open(first)
        model.draft = "Reviewed."
        return (model, sender)
    }

    @Test func leavingDuringPermissionDoesNotDispatchAndKeepsBothDrafts() async {
        let (model, sender) = await prepare()
        let other = item(2)
        sender.duringPrompt = { [weak model] in
            await model?.open(other)
            model?.draft = "Different reply."
        }
        await model.send()
        #expect(sender.sent.isEmpty)
        #expect(model.draft == "Different reply.")
        #expect(model.draftState == .idle)
        await model.open(item(1))
        #expect(model.draft == "Reviewed.")
        #expect(model.canSend)
    }

    @Test func reopeningDuringPermissionRequiresAnotherClick() async {
        let (model, sender) = await prepare()
        let first = item(1), other = item(2)
        sender.duringPrompt = { [weak model] in
            await model?.open(other)
            await model?.open(first)
        }
        await model.send()
        #expect(sender.sent.isEmpty)
        #expect(model.canSend)
        #expect(model.draft == "Reviewed.")
        sender.duringPrompt = nil
        model.draft = "Edited."
        await model.send()
        await model.send()
        #expect(sender.sent.map(\.body) == ["Edited."])
        #expect(sender.sent.first?.to == "a+desk@example.invalid")
        #expect(sender.sent.first?.inReplyTo == first.messageID)
        #expect(model.draftState == .sent)
    }

    @Test func startingAFolderSwitchInvalidatesReviewBeforeAnyNewMessageLoads() async {
        let (model, sender) = await prepare()
        // No list load. The previous row remains on screen while the folder changes.
        sender.duringPrompt = { [weak model] in await model?.select(.flagged) }
        await model.send()
        #expect(model.folder == .flagged)
        #expect(sender.sent.isEmpty)
        #expect(model.draft == "Reviewed.")
        #expect(model.canSend)
    }

    @Test func editingDuringPermissionInvalidatesOnlyTheReviewedText() async {
        let (model, sender) = await prepare()
        sender.duringPrompt = { [weak model] in model?.draft = "Corrected." }
        await model.send()
        #expect(sender.sent.isEmpty)
        #expect(model.canSend)
        #expect(model.draft == "Corrected.")
    }

    @Test func threadedAndFallbackBranchesCheckMailRecipientsBeforeTheOnlySend() throws {
        for id: String? in ["<1@source.invalid>", nil] {
            let draft = MailDraft(to: "a+desk@example.invalid", from: "me@example.invalid",
                                  subject: "Repair", body: "Reviewed.", inReplyTo: id)
            let text = AppleMailSender.script(for: draft)
            #expect(text.components(separatedBy: "send newMessage").count == 2)
            let checks = [
                "if (count of originals) > 1 then error",
                "reply (item 1 of originals) without opening window",
                "make new outgoing message", "set sender of newMessage",
                "if (count of to recipients of newMessage) is not 1 then error",
                "if (count of cc recipients of newMessage) is not 0 then error",
                "if (count of bcc recipients of newMessage) is not 0 then error",
                "set actualAddress to address of (item 1 of to recipients of newMessage)",
                "if actualAddress is missing value then error",
                "considering case",
                #"if actualAddress is not equal to "a+desk@example.invalid" then error"#,
                "end considering", "set didSendReply to send newMessage", "if didSendReply is not true then error"
            ]
            var tail = text[...]
            for check in checks {
                let span = try #require(tail.range(of: check), "Missing or out of order \(check)")
                tail = tail[span.upperBound...]
            }
        }
    }

    @Test func aSingleMailboxCannotHideAnotherRecipientOrChangeWhenEscaped() {
        for address in ["a@@example.invalid", "a@example.invalid,", "a@example.invalid;b",
                        "a\u{0}@example.invalid", "a@example.invalid,b@example.invalid"] {
            #expect(!AppleMailSender.isPlausibleAddress(address))
        }
        #expect(AppleMailSender.isPlausibleAddress("review+lab@example.invalid"))
    }

    @Test func anOldButtonCannotSubmitAReplacementDraft() async throws {
        let (model, sender) = await prepare()
        let review = try #require(model.replyReview)
        model.draft = "A newer draft."
        await model.send(review)
        #expect(sender.sent.isEmpty)
        await model.open(item(2))
        model.draft = "Reviewed."
        await model.send(review)
        #expect(sender.sent.isEmpty)
        await model.open(item(1))
        model.draft = "Reviewed."
        await model.send(review)
        #expect(sender.sent.isEmpty)
        #expect(model.canSend)
    }
}
