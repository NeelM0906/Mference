import Foundation
import MferenceAppCore
import Synchronization
import Testing

/// Records how Mail was opened.
final class RecordingMailApp: MailAppControlling {
    let opened = Mutex<[String]>([])
    @MainActor func isRunning() -> Bool { true }
    @MainActor func open() { opened.withLock { $0.append("behind") } }
    @MainActor func openInFront() { opened.withLock { $0.append("front") } }
}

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

    /// Review R5-1: "Open Mail" to add an account brings Mail to the front;
    /// the background use (fetching mail) still opens it behind Mference.
    @Test @MainActor func addingAnAccountOpensMailInFront() {
        let app = RecordingMailApp()
        let model = MailInboxModel(source: InMemoryMailSource(status: .notFound),
                                   assistant: AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice,
                                                                                                    answer: "{}"),
                                                                fallback: nil),
                                   drafter: nil, sender: RecordingMailSender(), broker: RecordingPermissionBroker(),
                                   mailApp: app)
        model.addAccountInMail()
        #expect(app.opened.withLock { $0 } == ["front"])
        model.openMail()
        #expect(app.opened.withLock { $0 } == ["front", "behind"])
    }
}
