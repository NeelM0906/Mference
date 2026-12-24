import Foundation
import Testing
@testable import MferenceAppCore

@MainActor @Suite struct SelectedReviewForgetIsolationTests {
    @MainActor private struct Fixture {
        let store: SelectedDraftStore
        let engine: ScriptedEngineService
        let flow: SelectedReview

        init() {
            let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
            let engine = ScriptedEngineService(chooser: { turns, _ in
                guard let prompt = turns.last?.content else { return nil }
                if prompt.hasSuffix("When is rehearsal?") { return .init(content: "Tuesday [1].") }
                if prompt.hasSuffix("Which gate opens?") { return .init(content: "North gate [1].") }
                return nil
            })
            self.store = store
            self.engine = engine
            flow = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        }

        func cleanUp() {
            flow.close()
            try? store.forget()
        }

        func saveEditedA() async throws -> SelectedDraft {
            flow.addText("Rehearsal is on Tuesday.")
            flow.question = "When is rehearsal?"
            await flow.ask()
            try #require(flow.answer == "Tuesday [1].")
            flow.editAnswer()
            flow.draft = "Please join rehearsal on Tuesday [1]."
            flow.save()
            try #require(flow.isSaved)
            let saved = try #require(try store.load())
            try #require(saved.sources.count == 1 && saved.text == flow.draft && saved.sources == flow.excerpts)
            flow.endEditing()
            return saved
        }

        func askBWithASaved() async throws -> [SelectedSource] {
            let saved = try await saveEditedA()
            for source in flow.sources { flow.remove(source.id) }
            flow.addText("The north gate opens at noon.")
            flow.question = "Which gate opens?"
            await flow.ask()
            try #require(flow.answer == "North gate [1]." && flow.sources.count == 1)
            try #require(flow.sources[0].revision != saved.sources[0].revision)
            try #require(try store.load() == saved)
            return flow.excerpts
        }

        func checkB(_ excerpts: [SelectedSource]) throws {
            #expect(try store.load() == nil)
            #expect(!flow.hasSavedDraft && !flow.isSaved)
            #expect(flow.question == "Which gate opens?" && flow.answer == "North gate [1].")
            #expect(flow.excerpts == excerpts && flow.archivedSources.isEmpty)
            #expect(engine.requests.count == 2)
        }
    }

    @Test func forgettingAPreservesUnsavedDraftAndAnswerB() async throws {
        let fixture = Fixture()
        defer { fixture.cleanUp() }
        let excerpts = try await fixture.askBWithASaved()
        let flow = fixture.flow
        flow.editAnswer()
        let edit = "Use the north gate [1].\nPlease arrive early."
        flow.draft = edit
        try #require(flow.editing && !flow.isSaved)
        flow.forget()
        try fixture.checkB(excerpts)
        try #require(flow.editing && flow.draft == edit)
        flow.save()
        let savedB = try #require(try fixture.store.load())
        #expect(savedB.text == edit && savedB.question == "Which gate opens?")
        #expect(savedB.sources == excerpts)
        flow.endEditing()
        #expect(flow.answer == "North gate [1].")
    }

    @Test func forgettingAPreservesAnswerBBeforeEditing() async throws {
        let fixture = Fixture()
        defer { fixture.cleanUp() }
        let excerpts = try await fixture.askBWithASaved()
        let flow = fixture.flow
        try #require(!flow.editing)
        flow.forget()
        try fixture.checkB(excerpts)
        #expect(!flow.editing && flow.draft.isEmpty)
        flow.editAnswer()
        #expect(flow.editing && flow.draft == "North gate [1].")
    }

    @Test func forgettingOriginalPreservesNewFollowUpEdits() async throws {
        let fixture = Fixture()
        defer { fixture.cleanUp() }
        _ = try await fixture.saveEditedA()
        let flow = fixture.flow
        flow.startFollowUp()
        flow.question += "When is rehearsal?"
        await flow.ask()
        flow.editAnswer()
        try #require(flow.editing)
        flow.draft = "My new follow-up."
        #expect(!flow.forgetDiscardsCurrentReview)
        flow.forget()
        #expect(flow.editing && flow.draft == "My new follow-up.")
        #expect(!flow.hasSavedDraft && !flow.isSaved && !fixture.store.hasFile)
    }

    @Test func forgettingReopenedAClearsTheArchiveAndEditor() async throws {
        let fixture = Fixture()
        defer { fixture.cleanUp() }
        let saved = try await fixture.saveEditedA()
        let flow = fixture.flow
        flow.reopen()
        try #require(flow.isSaved && flow.draft == saved.text && flow.archivedSources == saved.sources)
        #expect(flow.forgetDiscardsCurrentReview)
        flow.forget()
        #expect(try fixture.store.load() == nil)
        #expect(!flow.hasSavedDraft && !flow.editing && !flow.isSaved)
        #expect(flow.draft.isEmpty && flow.answer.isEmpty && flow.question.isEmpty)
        #expect(flow.archivedSources.isEmpty && flow.sources.isEmpty && !flow.canAsk)
        #expect(fixture.engine.requests.count == 1)
    }

    @Test(arguments: ["replace", "same", "mixed", "template", "pending"])
    func forgettingAnEarlierDraftTracksOnlyDependentFollowUps(_ mode: String) async throws {
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let engine = ScriptedEngineService(replies: [
            .init(content: "Noon [1]."), .init(content: "An updated answer [1].")
        ])
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        defer { flow.close(); try? store.forget() }
        let original = "Trail opens at noon.\n" + String(repeating: "field ", count: 6_000)
        flow.addText(original)
        flow.question = "When does the trail open?"
        await flow.ask()
        flow.editAnswer()
        flow.save()
        try #require(flow.isSaved)
        let saved = try #require(try store.load()?.sources.first)
        try #require(saved.isPartial)
        flow.startFollowUp()
        try #require(flow.needsFollowUpText && flow.followUpTitles.isEmpty)
        if mode != "same" {
            flow.remove(saved.id)
            flow.addText("Library closes at dusk.")
        }
        if mode == "mixed" {
            // The same original now has a new live ID, position and excerpt size.
            flow.addText(original)
            try #require(flow.sources.count == 2 && flow.sources[1].id != saved.id)
            try #require(flow.sources[1].revision == saved.revision)
        }
        switch mode {
        case "template": flow.question += "Does this notice disagree?"
        case "pending": flow.question += "Still editing"
        case "same", "mixed": flow.question = "What time is listed?"
        default: flow.question = "When does the library close?" // Replace without an empty intermediate edit.
        }
        let question = flow.question
        if mode != "pending" {
            try #require(flow.canAsk)
            await flow.ask()
            try #require(flow.answer == "An updated answer [1]." && engine.requests.count == 2)
            #expect(flow.forgetDiscardsCurrentReview == (mode != "replace"))
        }
        let sources = flow.sources
        flow.forget()
        #expect(try store.load() == nil)
        #expect(flow.question == question && flow.sources == sources)
        #expect(flow.answer == (mode == "replace" ? "An updated answer [1]." : ""))
        #expect(engine.requests.count == (mode == "pending" ? 1 : 2))
    }
}
