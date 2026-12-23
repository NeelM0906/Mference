import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

@MainActor @Suite struct SelectedWorkflowFollowUpTests {
    private func temporaryStore() -> SelectedDraftStore {
        SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
    }

    @Test func liveFollowUpUsesOnlyTheCorrectedQuestionAndCurrentSources() async throws {
        let store = temporaryStore()
        defer { try? store.forget() }
        let engine = ScriptedEngineService(fallback: .init(content: "Previous answer only [1]."))
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        let tag = UUID().uuidString
        flow.addText("Delivery \(tag) moved to Friday.")
        let original = "  ¿Cuándo llega Cafe\u{301}?\r\nFollow-up: check Thursday.  "
        flow.question = original
        await flow.ask()
        try #require(!flow.answer.isEmpty)
        let selection = flow.sources
        flow.startFollowUp()
        #expect(flow.question.utf8.starts(with: original.utf8))
        #expect(flow.needsFollowUpText && !flow.canAsk)
        flow.question += "  "
        await flow.ask()
        #expect(engine.requests.count == 1)
        #expect(flow.sources == selection && flow.answer.isEmpty)
        let picker = SelectedWorkflowPicker(
            question: Binding(get: { flow.question }, set: { flow.question = $0 }), sources: flow.sources)
        flow.question += "Use the new date."
        let followUp = flow.question
        picker.choose(.meetingFollowUp)
        picker.choose(.project)
        #expect(flow.question.utf8.elementsEqual((SelectedWorkflow.project.question + "\n\n" + followUp).utf8))
        #expect(engine.requests.count == 1)

        let corrected = "Correction for \(tag)\nWhich day does [1] confirm? 🗓️"
        flow.question = corrected
        await flow.ask()
        try #require(engine.requests.count == 2)
        let request = try #require(engine.requests.last)
        #expect(request.turns.map(\.role) == [.system, .user])
        let prompt = try #require(request.turns.last?.content)
        #expect(prompt.hasSuffix(corrected))
        #expect(!prompt.contains("Thursday") && !prompt.contains("Previous answer only"))
        flow.startFollowUp()
        #expect(flow.question.hasPrefix(corrected))
        #expect(!flow.question.contains("Thursday"))
        #expect(!store.hasFile)
        flow.close()
    }

    @Test func reopenedEditsMustBeSavedAndOriginalsReselectedInCitationOrder() async throws {
        let store = temporaryStore()
        defer { try? store.forget() }
        let engine = ScriptedEngineService(fallback: .init(content: "Model answer only [1]."))
        let first = "Quote \(UUID()) — Cafe\u{301} costs 12."
        let second = "Revised quote \(UUID()) — price 15."
        let initial = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        initial.addText(first)
        initial.addText(second)
        let question = "Which price is current?\nKeep the supplier’s wording."
        initial.question = question
        await initial.ask()
        initial.editAnswer()
        initial.draft = "Archive text only [1]."
        initial.save()
        try #require(initial.isSaved)
        initial.close()

        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        flow.reopen()
        try #require(flow.isSaved && flow.sources.isEmpty)
        let copies = flow.archivedSources
        let editor = SelectedWorkflowDraft(text: Binding(get: { flow.draft }, set: { flow.draft = $0 }))
        let edited = "Unsaved correction [2].\n  Check this number.  "
        editor.text = edited
        flow.startFollowUp()
        #expect(flow.editing && !flow.isSaved && flow.draft == edited)
        #expect(flow.question == question && flow.archivedSources == copies)
        #expect(try store.load()?.text == "Archive text only [1].")

        flow.save()
        try #require(flow.isSaved)
        flow.startFollowUp()
        #expect(!flow.editing && flow.draft.isEmpty && flow.archivedSources.isEmpty)
        #expect(flow.question.hasPrefix(question) && !flow.question.contains(edited))
        #expect(flow.needsOriginals && flow.sources.isEmpty)
        let correction = "Correction — use the revised quote [2]."
        flow.question += correction
        let revised = flow.question
        flow.addText(second)
        flow.addText(first)
        #expect(flow.needsOriginals && !flow.canAsk)
        #expect(!flow.matchesOriginal(at: 0) && !flow.matchesOriginal(at: 1))
        await flow.ask()
        #expect(engine.requests.count == 1)

        for source in flow.sources { flow.remove(source.id) }
        flow.addText(first)
        flow.addText(second)
        try #require(flow.canAsk && !flow.needsOriginals)
        #expect(flow.matchesOriginal(at: 0) && flow.matchesOriginal(at: 1))
        #expect(flow.question == revised)
        #expect(Set(flow.sources.map(\.id)).isDisjoint(with: copies.map(\.id)))
        await flow.ask()
        try #require(engine.requests.count == 2)
        let prompt = try #require(engine.requests.last?.turns.last?.content)
        #expect(prompt.hasSuffix(revised))
        #expect(!prompt.contains("Archive text only") && !prompt.contains("Unsaved correction"))
        #expect(!prompt.contains("Model answer only"))
        #expect(flow.followUpTitles.isEmpty)
        let saved = try #require(try store.load())
        #expect(saved.question == question && saved.text == edited && saved.sources == copies)
        flow.close()
    }
}
