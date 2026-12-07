import Foundation
import MferenceAppCore
import Testing

/// Issue #10: Mail without an account offers "Open Mail"; coming back to
/// Mference after adding one in Mail shows the mail without a relaunch.
@Suite struct MailNotSetUpTests {
    @Test @MainActor func comingBackAfterAddingAnAccountLoadsMail() async {
        let source = InMemoryMailSource(status: .notFound)
        let broker = RecordingPermissionBroker()
        let model = MailInboxModel(source: source,
                                   assistant: AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice,
                                                                                                    answer: "{}"),
                                                                fallback: nil),
                                   drafter: nil, sender: RecordingMailSender(), broker: broker,
                                   mailApp: FixedMailApp())
        await model.load()
        #expect(model.status == .notFound)
        await model.appBecameActive()
        #expect(model.status == .notFound, "still no account: nothing changes")

        await source.setStatus(.available(version: "V10"))
        await model.appBecameActive()
        #expect(model.status == .available(version: "V10"))
        #expect(broker.requests.isEmpty, "no permission is asked on the way")
    }
}
