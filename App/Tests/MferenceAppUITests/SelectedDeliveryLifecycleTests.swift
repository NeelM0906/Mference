#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

@MainActor @Suite struct SelectedDeliveryLifecycleTests {
    @Test func deliveryWarningsFollowTheVisibleTextAcrossEditingAndLocalReopen() async throws {
        let answer = "I sent the email [1]."
        let engine = ScriptedEngineService(fallback: .init(content: answer))
        let permissions = FakePermissionBroker(states: [.mailAutomation: .granted])
        let container = try AppModelContainer.inMemory()
        let preview = AppleServices.preview(engine: engine, container: container)
        let sender = RecordingMailSender()
        let mail = MailInboxModel(source: InMemoryMailSource(), assistant: preview.assistant,
                                  drafter: nil, sender: sender, broker: permissions, mailApp: FixedMailApp())
        let apple = AppleServices(assistant: preview.assistant, scan: preview.scan, calendar: preview.calendar,
                                  mail: mail, connections: preview.connections)
        let services = AppServices(engine: engine, settings: AppSettings(store: InMemorySettingsStore()),
                                   permissions: permissions, modelContainer: container, apple: apple)
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        defer { try? store.forget() }
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        let view = SelectedReviewView(flow: flow, services: services)
        // Even an exact match in the excerpt cannot serve as a delivery receipt.
        await view.receive(.text("I sent the email. Cedar meets Thursday. Delivery: delivered."))
        flow.question = "Draft a reply about the Cedar meeting."
        await flow.ask()
        try #require(flow.answer == answer)
        let warning = "No action was performed"
        #expect(view.reviewWarnings.contains { $0.contains(warning) && $0.contains("unsent") })

        flow.editAnswer()
        let editor = SelectedWorkflowDraft(text: Binding(get: { flow.draft }, set: { flow.draft = $0 }))
        try #require(flow.editing && editor.text == answer)
        #expect(view.reviewWarnings == flow.warnings)
        editor.text = "Nothing was sent."
        #expect(view.reviewWarnings.isEmpty)
        #expect(flow.answer == answer && flow.warnings.contains { $0.contains(warning) })

        let edited = "Cedar meets Thursday [1].\n**Delivery:** Delivered [1]."
        editor.text = edited
        let issues = view.reviewWarnings
        #expect(issues.contains { $0.hasPrefix("Statement 2.") && $0.contains(warning) })
        #expect(!flow.isSaved && !store.hasFile)
        let excerpts = flow.excerpts
        flow.save()
        try #require(flow.isSaved && flow.editing)
        // Local persistence has its own status alongside the delivery warning.
        #expect(flow.message?.contains("unsent draft") == true)
        #expect(view.reviewWarnings == issues)
        #expect(try store.load()?.text == edited)
        flow.close()

        let reopened = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        defer { reopened.close() }
        let restored = SelectedReviewView(flow: reopened, services: services)
        reopened.reopen()
        try #require(reopened.isSaved && reopened.editing && reopened.draft == edited)
        #expect(reopened.message?.contains("Unsent draft") == true)
        #expect(reopened.answer.isEmpty && reopened.warnings.isEmpty)
        #expect(reopened.sources.isEmpty && reopened.archivedSources == excerpts)
        #expect(restored.reviewWarnings == issues)
        reopened.draft = "Unsent draft"
        #expect(!reopened.isSaved && restored.reviewWarnings.isEmpty)
        #expect(try store.load()?.text == edited)

        try #require(engine.requests.count == 1)
        #expect(engine.requests[0].options.tools.isEmpty)
        #expect(permissions.calls.isEmpty)
        #expect(mail.composer.sendState == .idle && !mail.composer.isOpen)
        #expect(await sender.sent.isEmpty)
        await engine.shutdown()
    }
}
#endif
