import Foundation
@testable import MferenceAppCore
import Observation
import Testing

@MainActor @Suite struct MailRewriteEditTests {
    @Test(.timeLimit(.minutes(1)), arguments: ["Replace the invitation.", "", "Café"])
    func aLateRewriteCannotReplaceNewerEdits(_ edit: String) async throws {
        let message = MailMessageSummary(rowID: 35, messageID: "<rewrite@example.invalid>",
                                         senderName: "Desk", senderAddress: "desk@example.invalid",
                                         subject: "Workshop", snippet: "Should we print it?", date: .now,
                                         isRead: true, mailbox: MailboxRef(url: "imap://A/INBOX"))
        let gate = ScanTestLatch()
        let writer = MailReplyDrafter(engine: GatedEngine(gate: gate, answer: "Earlier response."))
        let model = MailInboxModel(source: InMemoryMailSource(messages: [message]),
            assistant: AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice, answer: "{}"),
                                         fallback: nil),
            drafter: writer, sender: RecordingMailSender(), broker: RecordingPermissionBroker(),
            mailApp: FixedMailApp())
        await model.open(message)
        model.draft = "Cafe\u{301}"
        model.isEditingDraft = true
        let task = Task { await model.writeDraft(tone: .shorter) }
        let status = Observations { @MainActor in model.draftState }
        for await state in status where state == .writing { break }
        // A final text binding update from the editor after the action was taken.
        model.draft = edit
        await gate.open()
        await task.value
        #expect(model.draft.utf8.elementsEqual(edit.utf8))
        #expect(model.draftState == (edit.isEmpty ? .idle : .ready))
        #expect(model.canSend == !edit.isEmpty)
        #expect(model.previousReply == nil && model.draftModelLabel == nil)
    }
}
