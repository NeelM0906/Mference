import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct ReviewDraftSafetyTests {
    @Test func restoredDefaultsAndAStaleConsentDialogCannotReenableSources() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([
            AppSettings.Key.filesInNewChats: true,
            AppSettings.Key.lastChatModel: AppModel.swiftQwen4.rawValue
        ]))
        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .swiftQwen4, availability: .notInstalled(reason: "Unavailable"))
        ])
        let tools = ConsentTools()
        let chat = try NewChatDefaultsTests.chat(service, settings: settings, tools: tools)
        chat.setWebEnabled(true)
        #expect(chat.webConsentRequested)
        #expect(chat.prepareReview(goal: "Quote", sources: ["Selected"]) { true })
        #expect(!chat.webConsentRequested)
        chat.confirmWebConsent()
        #expect(!tools.granted && !chat.webEnabled)
        chat.setFilesEnabled(true)
        chat.setWebEnabled(true)
        #expect(!chat.filesEnabled && !chat.webConsentRequested)
        chat.start()
        defer { chat.stopObserving() }
        try await ChatPipelineTests.waitUntil { chat.modelNote != nil }
        #expect(!chat.filesEnabled && settings.filesInNewChats)
        #expect(service.requests.isEmpty)
        chat.newChat()
        #expect(chat.filesEnabled)
    }

    @Test func unsolicitedNavigationPreservesEditsAndTheOriginalRevocationCheck() throws {
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
        let notes = NoteStore(container: chat.store.container, attachments: .temporary(), speech: FakeSpeechService())
        let selected = try notes.createNote(title: "Gate C")
        #expect(chat.prepareReview(goal: "Quote", sources: ["Gate C"]) { selected.deletedAt == nil })
        chat.draft += " Add a date."
        let draft = chat.draft
        chat.startChat(question: "What was in my files?")
        chat.startChat(about: URL(filePath: "/unused/report.txt"))
        #expect(chat.keepUnsentReview())
        #expect(chat.draft == draft && chat.isPrivate && !chat.filesEnabled)
        #expect(!chat.continueChat(title: "Week", context: "Hidden", turns: [("Q", "A")]))
        try notes.moveToTrash(selected)
        chat.send()
        #expect(chat.draft == draft && chat.errorMessage != nil && service.requests.isEmpty)
        #expect(try chat.store.conversations().isEmpty)
        chat.draft = ""
        #expect(!chat.keepUnsentReview())
        chat.startChat(question: "Try again")
        #expect(chat.draft == "Try again")
    }

    @Test func regenerationReplaysOnlyTheAlreadySentSnapshot() async throws {
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
        #expect(chat.prepareReview(goal: "Quote", sources: ["Decision 13"]) { true })
        chat.send()
        await chat.waitUntilIdle()
        chat.draft = "Unsent follow-up"
        chat.regenerate()
        await chat.waitUntilIdle()
        let requests = service.requests
        try #require(requests.count == 2)
        let first = try #require(requests.first?.turns.first { $0.role == .user }?.content)
        let replay = try #require(requests.last?.turns.first { $0.role == .user }?.content)
        #expect(replay.utf8.elementsEqual(first.utf8) && replay.contains("Decision 13"))
        #expect(chat.draft == "Unsent follow-up" && !replay.contains("Unsent"))
        #expect(requests.allSatisfy { $0.options.documentTicket == nil && $0.options.qwenPagingScope == nil })
    }
}
