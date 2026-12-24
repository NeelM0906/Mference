import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor @Suite struct SelectedReviewViewTests {
    @Test func privateHelpSeparatesReadingFromSavingAndSourceReview() {
        let regular = ChatDetail.privacyHelp(isPrivate: false)
        let active = ChatDetail.privacyHelp(isPrivate: true)
        #expect(regular.contains("remove memories saved from it"))
        #expect(active.contains("regular chat"))
        for help in [regular, active] {
            #expect(help.contains("ordinary replies") && help.contains("enabled memories"))
            #expect(help.contains("never add memories"))
            #expect(help.contains("“Ask about sources” never uses Memory"))
        }
    }

    @Test func removingSecondComparisonSourceRequiresANewChoice() {
        let flow = SelectedReview(engine: ScriptedEngineService(), model: .gemma4_12b, store: .privateSession)
        let view = SelectedReviewView(flow: flow, services: .preview())
        flow.addText("Report")
        flow.question = SelectedWorkflow.compare.question + "\n\nReview the deadline."
        #expect(view.needsComparisonSource)
        flow.addText("Changed report")
        #expect(!view.needsComparisonSource)
        flow.remove(flow.sources[0].id)
        #expect(view.needsComparisonSource)
        flow.question = "My own question"
        #expect(!view.needsComparisonSource)
    }

    @Test func userDocumentsToReviewedDraftWithoutSetup() async throws {
        let file = URL.temporaryDirectory.appending(path: UUID().uuidString + ".csv")
        let archive = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        defer { try? FileManager.default.removeItem(at: file); try? archive.forget() }
        let name = "Harbor-" + String(UUID().uuidString.prefix(5))
        try Data("Item,Price\n\(name),45\nValve,19".utf8).write(to: file)
        let services = AppServices.preview()
        let engine = ScriptedEngineService(fallback: .init(content: "The quoted price for \(name) is 45 [1]. Please confirm delivery next week [2]."))
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: archive)
        let view = SelectedReviewView(flow: flow, services: services)
        await view.receive(.files([file]))
        await view.receive(.text("Ask the supplier to confirm delivery next week."))
        try #require(flow.sources.count == 2)
        let first = try #require(flow.sources.first)
        #expect(try SelectedEvidence.calculate(.sum, column: "Price", in: first) == 64)
        flow.question = "Can you ask the supplier when \(name) will arrive and cite the quote?"
        try HarnessSnapshotTests.render(view, name: "Review-selection", size: FindMetrics.panelSize)
        await flow.ask()
        #expect(engine.requests.count == 1)
        #expect(flow.answer.contains(name))
        #expect(view.source(for: URL(string: "mference-source:1")!) == first)
        #expect(view.source(for: URL(string: "mference-source:3")!) == nil)
        #expect(view.source(for: URL(string: "mference-source:01")!) == nil)
        #expect(view.source(for: URL(string: "mference-source:1?other")!) == nil)
        #expect(view.source(for: URL(string: "https://example.invalid/1")!) == nil)
        try HarnessSnapshotTests.render(view, name: "Review-answer", size: FindMetrics.panelSize)
        flow.editAnswer()
        let original = flow.draft
        flow.draft = "The quote was 99999 [1]."
        #expect(view.reviewWarnings.contains { $0.contains("99999") })
        flow.draft = original
        flow.draft += "\nCan we agree on Tuesday?"
        flow.save()
        try HarnessSnapshotTests.render(view, name: "Review-draft", size: FindMetrics.panelSize)
        let reopened = SelectedReview(engine: engine, model: .gemma4_12b, store: archive)
        reopened.reopen()
        #expect(reopened.draft == flow.draft)
        #expect(reopened.sources.isEmpty && reopened.archivedSources.count == 2)
        try HarnessSnapshotTests.render(SelectedReviewView(flow: reopened, services: services),
                                        name: "Review-reopened", size: .init(width: 520, height: 920), colorScheme: .dark)
    }
}
