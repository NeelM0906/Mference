import Foundation
import MferenceAppCore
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
        let session = PricingPanelSession()
        let store = PricingDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        session.open(store: store)
        let ordinary = try #require(session.active)
        ordinary.body = "Local edit"
        session.leave()
        session.open(store: store)
        #expect(session.active === ordinary)
        session.leave()
        session.open(store: .privateSession)
        #expect(session.active?.body == "")
        #expect(session.active?.isPrivate == true)
    }
}
