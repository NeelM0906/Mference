import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import Testing

@Suite struct PricingPanelTests {
    @Test func entryWorksWithFindOffAndPrivateEditsDisappearOnExit() throws {
        let model = FindViewModel(find: .preview())
        let session = PricingPanelSession()
        let panel = FindPanelView(model: model, session: session, isPrivate: { true },
                                  askAbout: { _ in Issue.record("Opened Chat") },
                                  openFind: { Issue.record("Opened settings") },
                                  close: { Issue.record("Closed Find") })
        #expect(!model.find.settings.enabled)
        try Snapshot.render(panel, name: "Cedar-entry", framing: .fill, canvas: FindMetrics.panelSize)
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
