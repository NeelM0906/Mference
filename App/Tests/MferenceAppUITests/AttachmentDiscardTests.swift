import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct AttachmentDiscardTests {
    private let failed = URL(filePath: "/synthetic/Brief.key")

    @Test(arguments: ["failed", "reading", "ready"], [false, true])
    func confirmDiscardsTheWholeDraft(_ phase: String, _ newChat: Bool) async throws {
        let engine = ScriptedEngineService()
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        let origin = try chat.store.createConversation(model: .gemma4_12b, isPrivate: true)
        let other = try chat.store.createConversation(model: .gemma4_12b)
        chat.select(other.id)
        chat.draft = "Keep the destination draft."
        chat.select(origin.id)
        chat.draft = "Discard my unsent question."
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".txt")
        defer { try? FileManager.default.removeItem(at: file) }
        try "Generated document".write(to: file, atomically: true, encoding: .utf8)
        chat.attach([phase == "failed" ? failed : file])
        let action = ChatSidebar.PendingDestination(newChat ? .new(isPrivate: true) : .conversation(other.id), from: chat)
        switch phase {
        case "ready":
            // Finishing the same read while the dialog is up is not a new draft.
            await chat.waitForAttachments()
            try #require(chat.pendingAttachments.first?.attachment?.text == "Generated document")
        case "failed": try #require(chat.pendingAttachments.first?.isFailed == true)
        default: try #require(chat.pendingAttachments.first?.isReading == true)
        }
        try #require(action.confirm(chat))
        if newChat {
            #expect(chat.selectedID == nil && chat.isPrivate && chat.draft.isEmpty)
            chat.select(other.id)
        }
        #expect(chat.selectedID == other.id && chat.draft == "Keep the destination draft.")
        #expect(chat.pendingAttachments.isEmpty)
        chat.select(origin.id)
        #expect(chat.draft.isEmpty && chat.pendingAttachments.isEmpty)
        #expect(!chat.canSend && chat.messages.isEmpty && engine.requests.isEmpty)
    }

    @Test(arguments: ["edit", "undo", "replace", "model", "private", "otherChat", "gone"])
    func staleConfirmationCannotDiscardAnotherDraft(_ change: String) async throws {
        let engine = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .minicpm5_15b, availability: .ready),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        let origin = try chat.store.createConversation(model: .gemma4_12b)
        let other = try chat.store.createConversation(model: .gemma4_12b)
        chat.select(origin.id)
        chat.draft = "Read the café file."
        chat.attach([failed])
        let action = ChatSidebar.PendingDestination(.conversation(other.id), from: chat)
        switch change {
        case "edit": chat.draft = "Read the cafe\u{301} file."
        case "undo":
            chat.draft = "Different"
            chat.draft = "Read the café file."
        case "replace":
            chat.removeAttachment(try #require(chat.pendingAttachments.first?.id))
            chat.attach([failed])
        case "model":
            chat.refreshModels()
            let ready = await eventually { chat.option(for: .minicpm5_15b)?.availability == .ready }
            try #require(ready)
            chat.selectModel(.minicpm5_15b)
            try #require(chat.model == .minicpm5_15b)
        case "private": chat.setPrivate(true)
        case "otherChat":
            chat.newChat()
            chat.draft = "A different chat."
        default: try chat.store.delete(other)
        }
        let owner = chat.selectedID
        let text = chat.draft
        let chips = chat.pendingAttachments
        #expect(!action.confirm(chat))
        #expect(chat.selectedID == owner && chat.draft.utf8.elementsEqual(text.utf8))
        #expect(chat.pendingAttachments == chips && engine.requests.isEmpty)
    }
}
