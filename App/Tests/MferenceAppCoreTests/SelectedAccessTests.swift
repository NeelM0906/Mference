import Foundation
import MferenceEngine
import Testing
@testable import MferenceAppCore

@MainActor @Suite struct SelectedAccessTests {
    @Test func losingAccessAtLeaseAdmissionStopsBeforePrefill() async {
        let model = AppModel.gemma4_12b
        let (engine, journal) = EngineServiceTests.service(scripts: [
            model.modelID: FakeEngineScript(events: [.content("unknown")])
        ])
        let review = SelectedReview(engine: engine, model: model, store: .privateSession)
        let source = SelectedSource(id: UUID(), kind: .text, title: "Room", locator: "generated",
                                    text: "Room 14.", revision: "1")
        var calls = 0
        review.add(.init(source: source) {
            calls += 1
            return calls == 1
        })
        review.question = "Which room?"
        await review.ask()
        await engine.shutdown()
        #expect(calls >= 2)
        #expect(!journal.entries.contains(.generationStarted(model.modelID)))
        #expect(review.sources.isEmpty && review.answer.isEmpty)
        #expect(!review.running && !review.editing)
        review.close()
    }

    @Test(arguments: [false, true])
    func tooLittleRoomForAnAnswerNeverStartsDecoding(_ privateMode: Bool) async {
        let model = AppModel.gemma4_12b
        let (engine, journal) = EngineServiceTests.service(scripts: [
            model.modelID: FakeEngineScript(traits: EngineModelTraits(chatDialect: .chatml, maxContext: 1024),
                                             events: [.content("Incomplete")])
        ])
        let draft = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let review = SelectedReview(engine: engine, model: model, store: privateMode ? .privateSession : draft)
        let source = SelectedSource(id: UUID(), kind: .text, title: "Station", locator: "generated",
                                    text: "Station 3.", revision: "1")
        review.add(.init(source: source) { true })
        review.question = "Which station?"
        await review.ask()
        await engine.shutdown()
        #expect(!journal.entries.contains(.generationStarted(model.modelID)))
        #expect(review.sources == [source] && review.answer.isEmpty)
        #expect(review.message?.contains("fewer or smaller sources") == true)
        #expect(!review.running && review.canAsk)
        review.close()
        try? draft.forget()
    }
}
