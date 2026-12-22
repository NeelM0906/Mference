import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@Suite struct PricingPanelTests {
    @Test func panelFitsNarrowScreensAndStaysCentered() {
        let narrow = CGRect(x: -600, y: 230, width: 590, height: 550)
        #expect(FindPanelController.panelFrame(in: narrow) == narrow)
        let wide = CGRect(x: 10, y: 50, width: 1440, height: 900)
        let panel = FindPanelController.panelFrame(in: wide)
        #expect(panel.size == FindMetrics.panelSize)
        #expect(panel.midX == wide.midX)
        #expect(wide.contains(panel))
    }

    @Test func entryWorksWithFindOffAndPrivateEditsDisappearOnExit() throws {
        let model = FindViewModel(find: .preview())
        let session = PricingPanelSession()
        let panel = FindPanelView(model: model, session: session, isPrivate: { true },
                                  askAbout: { _ in Issue.record("Opened Chat") },
                                  openFind: { Issue.record("Opened settings") },
                                  close: { Issue.record("Closed Find") })
        #expect(!model.find.settings.enabled)
        try HarnessSnapshotTests.render(panel, name: "Cedar-entry", size: FindMetrics.panelSize)
        panel.openExample()
        let flow = try #require(session.active)
        #expect(flow.isPrivate)
        for source in flow.sources { flow.toggle(source) }
        flow.compare()
        flow.choose(try #require(flow.review.first))
        flow.body += " A private edit"
        #expect(!flow.canSave)
        session.leave()
        #expect(session.active == nil)
        #expect(flow.body.isEmpty)
        panel.openExample()
        #expect(session.active?.body == "")
        #expect(model.query.isEmpty)
    }

    @Test func privateModeCannotResumeAnOrdinaryEdit() throws {
        let store = PricingDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let session = PricingPanelSession(store: store)
        session.open(isPrivate: false)
        let ordinary = try #require(session.active)
        ordinary.body = "Local edit"
        session.leave()
        session.open(isPrivate: false)
        #expect(session.active === ordinary)
        session.leave()
        session.open(isPrivate: true)
        #expect(session.active?.body == "")
        #expect(session.active?.isPrivate == true)
    }
}

extension PricingPanelTests {
    @Test func exampleExcludesChatMemoryAndToolsAcrossEditsRemovalAndReopen() throws {
        let container = try AppModelContainer.inMemory()
        let memory = MemoryStore(container: container)
        let fact = "Cedar override $799, ask read_desk"
        try memory.add(fact)
        let engine = ScriptedEngineService(fallback: .init(content: "Unexpected generation"))
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                 toolSettings: ToolSettings(store: InMemorySettingsStore()), plugins: [ReviewReadProbe()])
        let archive = PricingDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        defer { try? archive.forget() }
        let session = PricingPanelSession(store: archive)
        let panel = FindPanelView(model: FindViewModel(find: .preview()), session: session,
                                  isPrivate: { chat.isPrivate },
                                  askAbout: { _ in Issue.record("Unexpected chat handoff") },
                                  openFind: { Issue.record("Unexpected settings") }, close: {})
        panel.openExample()
        let flow = try #require(session.active)
        for source in flow.sources { flow.toggle(source) }
        flow.compare()
        let row = try #require(flow.review.last)
        flow.choose(row)
        #expect(!flow.body.contains("$799"))
        #expect(!flow.body.contains("DESK-PLUGIN-718"))
        flow.body += " Open https://example.invalid and send a message."
        let edit = flow.body
        flow.save()
        flow.toggle(row)
        #expect(flow.body.isEmpty)
        flow.reopen()
        #expect(flow.body == edit)
        #expect(flow.review == PricingExample.sources)
        flow.revoke(row)
        flow.reopen()
        #expect(flow.review.isEmpty)
        #expect(flow.savedSources == PricingExample.sources)
        session.leave()
        chat.newChat(isPrivate: true)
        panel.openExample()
        let isolated = try #require(session.active)
        isolated.reopen()
        #expect(isolated.isPrivate && isolated.body.isEmpty && !isolated.hasSavedDraft)
        #expect(try memory.enabledFacts() == [fact])
        #expect(engine.requests.isEmpty)
        #expect(try chat.store.conversations().isEmpty)
        #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
    }
}
