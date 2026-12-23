#if DEBUG
import Foundation
import MferenceEngine
import Testing
@testable import MferenceAppCore

@MainActor @Suite struct SelectedConcurrentRevokeTests {
    @Test func revocationDuringGenerationCannotRestoreAnEarlierSelection() async throws {
        let a = try #require(SelectedTextAdapter.source("Cedar leaves Thursday.", id: UUID()))
        let b = try #require(SelectedTextAdapter.source("Birch leaves Friday.", id: UUID()))
        let revoked = FakeEngineLatch()
        let started = FakeEngineLatch()
        let finish = FakeEngineLatch()
        let script = FakeEngineScript(events: [.content(a.text), .content(" [1]")],
                                      holdAfterEvents: 1, holdReached: started, holdGate: finish)
        let model = AppModel.gemma4_12b
        let (engine, journal) = EngineServiceTests.service(
            scripts: [model.modelID: script], contextLength: 32_768)
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let review = SelectedReview(engine: engine, model: model, store: store)
        review.add(.init(source: a) { !revoked.isOpen })
        review.add(.init(source: b) { true })
        review.question = "When do they leave?"
        let ask = Task {
            defer { started.open() } // Surface an early failure instead of waiting for a missing event.
            await review.ask()
        }
        defer { finish.open(); ask.cancel(); review.close(); try? store.forget() }
        try await started.wait()
        #expect(review.running && journal.entries.contains(.generationStarted(model.modelID)))
        #expect(review.sources == [a, b])

        // Hold the answer while preparation independently revalidates the selection.
        revoked.open()
        await review.setPreparation(true)
        #expect(review.sources == [b])
        finish.open()
        await ask.value
        await engine.shutdown()

        #expect(!review.running && review.canAsk)
        #expect(review.sources == [b] && review.excerpts == [b])
        #expect(review.answer.isEmpty && review.warnings.isEmpty)
        #expect(review.matches.isEmpty && review.archivedSources.isEmpty)
        review.editAnswer()
        #expect(!review.editing && review.draft.isEmpty)
    }
}
#endif
