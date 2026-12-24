import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor @Suite struct SelectedFollowUpSnapshotTests {
    @Test func editableFollowUpBeforeAndAfterReselectingOriginalsInOrder() throws {
        let scheduleID = UUID()
        let updateID = UUID()
        func originals() throws -> [SelectedSource] {
            try [(scheduleID, "Lantern Fair schedule", "Posters are due on May 12."),
                 (updateID, "Print shop update", "The new poster deadline is May 15.")].map { id, title, text in
                let note = NoteDocument.titled(title, body: [.paragraph(runs: [TextRun(text)])])
                return try #require(SelectedContext.note(note, noteID: id, title: title, line: 2, id: UUID()))
            }
        }

        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        defer { try? store.forget() }
        let saved = SelectedDraft(sources: try originals(), question: "When are the Lantern Fair posters due?",
                                  text: "The print shop moved the deadline to May 15 [2].", model: .gemma4_12b)
        try store.save(saved)
        let engine = ScriptedEngineService()
        let flow = SelectedReview(engine: engine, model: saved.model, store: store)
        defer { flow.close() }
        let view = SelectedReviewView(flow: flow, services: .preview())
        flow.reopen()
        try #require(flow.isSaved && flow.archivedSources == saved.sources)
        flow.startFollowUp()
        flow.question += "How many more days do we have? Cite both notes."
        let edited = flow.question
        try #require(!flow.editing && flow.sources.isEmpty && flow.needsOriginals && !flow.canAsk)
        #expect(flow.followUpTitles == saved.sources.map(\.title))
        try HarnessSnapshotTests.render(view, name: "Review-follow-up-01-reselect", size: FindMetrics.panelSize)

        for source in try originals().reversed() { flow.add(SelectedInput(source: source) { true }) }
        try #require(flow.sources.count == 2 && flow.needsOriginals && !flow.canAsk)
        #expect(flow.question == edited)
        try HarnessSnapshotTests.render(view, name: "Review-follow-up-02-wrong-order", size: FindMetrics.panelSize)

        for source in flow.sources { flow.remove(source.id) }
        for source in try originals() { flow.add(SelectedInput(source: source) { true }) }
        try #require(!flow.needsOriginals && flow.canAsk)
        #expect(flow.sources.map(\.title) == saved.sources.map(\.title))
        #expect(flow.question == edited)
        try HarnessSnapshotTests.render(view, name: "Review-follow-up-03-ready", size: FindMetrics.panelSize)
        #expect(engine.requests.isEmpty)
        #expect(try store.load() == saved)
    }
}
