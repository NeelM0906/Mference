import Foundation
import MferenceEngine
import Testing
@testable import MferenceAppCore

/// Runs the real service, renderer and admission with a model-free backend.
/// No checkpoint, user directory, tools, Memory or account access.
@MainActor @Suite struct SelectedEngineTests {
    @Test func generatedFileIsRecheckedAfterEngineCompletion() async throws {
        let file = URL.temporaryDirectory.appending(path: UUID().uuidString + ".txt")
        defer { try? FileManager.default.removeItem(at: file) }
        let code = UUID().uuidString
        try Data("Dispatch code \(code)".utf8).write(to: file)
        let reached = FakeEngineLatch(), resume = FakeEngineLatch()
        let script = FakeEngineScript(events: [.content(code), .content(" [1]")],
                                      holdAfterEvents: 1, holdReached: reached, holdGate: resume)
        let (engine, journal) = EngineServiceTests.service(
            scripts: [AppModel.gemma4_12b.modelID: script], contextLength: 32_768)
        let review = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        await review.addFiles([file])
        review.question = "What is the dispatch code?"
        try #require(review.canAsk)
        let job = Task {
            defer { reached.open() } // An admission failure can finish without streaming.
            await review.ask()
        }
        let active: Bool
        do {
            try await reached.wait()
            active = review.running
            try Data("New dispatch code \(UUID())".utf8).write(to: file)
        } catch {
            job.cancel()
            resume.open()
            await job.value
            await engine.shutdown()
            throw error
        }
        resume.open()
        await job.value
        await engine.shutdown()
        #expect(active)
        #expect(journal.maxConcurrentGenerations == 1)
        #expect(journal.maxLiveModels == 1)
        #expect(journal.liveModels == 0)
        #expect(review.answer.isEmpty && review.sources.isEmpty)
        #expect(review.message?.contains("removed") == true)
    }

    @Test func oversizedQuestionDoesNotReachGeneration() async {
        let (engine, journal) = EngineServiceTests.service()
        let review = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        review.addText("One small memo")
        review.question = String(repeating: "inventory ", count: 40_000)
        await review.ask()
        await engine.shutdown()
        #expect(journal.maxConcurrentGenerations == 0)
        #expect(review.answer.isEmpty && review.message != nil)
        #expect(review.sources.count == 1)
    }
}
