#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

@MainActor @Suite struct SelectedMemoryIsolationTests {
    @Test func reopenedFollowUpUsesOnlyTheQuestionAndReselectedOriginal() async throws {
        let fact = "ORDINARY-MEMORY-753"
        let original = "Cedar ships on Thursday."
        let question = "When does Cedar ship?"
        let edited = "MANUAL-DRAFT-941"
        let privateText = "PRIVATE-SELECTION-615"
        let engine = ScriptedEngineService(replies: [
            .init(content: "ORDINARY-REPLY-217"),
            .init(content: "Thursday [1]. GENERATED-523"),
            .init(content: "PRIVATE-REPLY-462 [1]."),
            .init(content: "Cedar [1].")
        ])
        let services = AppServices(engine: engine, settings: AppSettings(store: InMemorySettingsStore()),
                                   permissions: FakePermissionBroker(), modelContainer: try AppModelContainer.inMemory())
        let memory = MemoryStore(container: services.modelContainer)
        try memory.add(fact)
        let chat = ChatViewModel(service: services.chatEngine, store: ConversationStore(container: services.modelContainer))
        chat.draft = "ORDINARY-CHAT-812"
        chat.send()
        await chat.waitUntilIdle()
        try #require(engine.requests.count == 1)
        try #require(engine.requests.first?.turns.first?.content?.contains(fact) == true)

        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let controller = SelectedReviewController(window: SelectedReviewWindow(show: { _ in }), store: store)
        defer { controller.close(); try? store.forget() }
        await controller.open(.text(original), services: services, chat: chat)
        let initial = try #require(controller.flow)
        let authorized = initial.sources
        initial.question = question
        await initial.ask()
        try #require(initial.answer.contains("GENERATED-523"))
        initial.editAnswer()
        initial.draft = edited
        initial.save()
        try #require(initial.isSaved)

        chat.newChat(isPrivate: true)
        try #require(controller.flow == nil && initial.draft.isEmpty && initial.sources.isEmpty)
        await controller.open(.text(privateText), services: services, chat: chat)
        let restricted = try #require(controller.flow)
        restricted.reopen()
        #expect(restricted.isPrivate && !restricted.hasSavedDraft)
        #expect(restricted.draft.isEmpty && restricted.archivedSources.isEmpty)
        restricted.question = "What is the private selection?"
        await restricted.ask()
        try #require(restricted.answer.contains("PRIVATE-REPLY-462"))

        chat.newChat(isPrivate: false)
        try #require(controller.flow == nil && restricted.sources.isEmpty)
        await controller.open(.empty, services: services, chat: chat)
        let reopened = try #require(controller.flow)
        reopened.reopen()
        try #require(reopened.isSaved && reopened.draft == edited)
        try #require(reopened.sources.isEmpty && reopened.archivedSources.first?.text == original)
        reopened.startFollowUp()
        reopened.question += "Which project?"
        let followUp = question + "\n\nFollow-up: Which project?"
        #expect(reopened.question == followUp && reopened.draft.isEmpty && reopened.archivedSources.isEmpty)
        try #require(reopened.needsOriginals && !reopened.canAsk)
        await reopened.ask()
        #expect(engine.requests.count == 3)

        await controller.open(.text(original), services: services, chat: chat)
        try #require(reopened.canAsk && reopened.sources.first?.id != authorized.first?.id)
        await reopened.ask()
        try #require(engine.requests.count == 4)
        let requests = Array(engine.requests.dropFirst())
        for request in requests {
            #expect(request.turns.map(\.role) == [.system, .user])
            #expect(request.options == GenerationOptions(thinking: request.model.defaultThinking))
            #expect(request.turns.allSatisfy { $0.reasoning == nil && $0.images.isEmpty && $0.toolCalls.isEmpty })
            let prompt = request.turns.compactMap(\.content).joined(separator: "\n")
            for excluded in [fact, "ORDINARY-CHAT-812", "ORDINARY-REPLY-217", edited, "GENERATED-523", "PRIVATE-REPLY-462"] {
                #expect(!prompt.contains(excluded))
            }
        }
        let first = try #require(requests[0].turns.last?.content)
        #expect(first.contains(original) && first.hasSuffix(question))
        let privatePrompt = try #require(requests[1].turns.last?.content)
        #expect(privatePrompt.contains(privateText))
        #expect(!requests[1].turns.contains { $0.content?.contains(original) == true })
        let next = try #require(requests[2].turns.last?.content)
        #expect(next.contains(original) && next.hasSuffix(followUp))
        #expect(!requests[2].turns.contains { $0.content?.contains(privateText) == true })
        #expect(try memory.enabledFacts() == [fact])
        #expect(try store.load()?.text == edited)

        controller.close()
        await engine.shutdown()
    }
}
#endif
