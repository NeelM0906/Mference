import Foundation
import SwiftData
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

    @Test(arguments: [false, true])
    func failedFirstAppendKeepsTheReviewCheckAcrossNavigation(_ startNew: Bool) async throws {
        let service = ScriptedEngineService()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        store.context.autosaveEnabled = false
        let settings = ToolSettings(store: InMemorySettingsStore())
        let chat = ChatViewModel(service: service, store: store, toolSettings: settings)
        let notes = NoteStore(container: store.container, attachments: .temporary(), speech: FakeSpeechService())
        let note = try notes.createNote(title: "Dispatch")
        let other = try store.createConversation(model: .gemma4_12b)
        chat.select(other.id)
        chat.draft = "Ordinary draft"
        try #require(chat.prepareReview(goal: "Quote", sources: ["Dispatch"]) { note.deletedAt == nil })
        chat.draft += " Include a date."
        let edited = chat.draft

        // The new chat is saved and selected when its Read Only mode is
        // committed. Stage a deletion here so the real append guard rejects it.
        var interrupted: UUID?
        settings.observeChanges { [weak chat] change in
            guard case .mode(let id?, _) = change, interrupted == nil,
                  let row = chat?.selectedConversation, row.id == id, row.isPrivate else { return }
            interrupted = row.id
            store.context.delete(row)
        }
        chat.send()
        store.context.rollback()
        let id = try #require(interrupted)
        try #require(chat.selectedID == id && chat.errorMessage != nil && service.requests.isEmpty)
        try #require(chat.selectedConversation?.messages.isEmpty == true)
        try #require(chat.draft == edited && chat.keepUnsentReview())

        if startNew { chat.newChat() }
        chat.select(other.id)
        #expect(chat.draft == "Ordinary draft" && !chat.keepUnsentReview())
        try notes.moveToTrash(note)
        chat.select(id)
        try #require(chat.draft == edited && chat.isPrivate && chat.permissionMode == .readOnly)
        #expect(chat.keepUnsentReview())
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.draft == edited && chat.errorMessage?.contains("note changed") == true)
        #expect(service.requests.isEmpty)
        #expect(chat.selectedConversation?.messages.isEmpty == true)
        chat.draft = ""
        #expect(!chat.keepUnsentReview())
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
