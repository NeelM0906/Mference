#if DEBUG
import Foundation
@testable import MferenceAppCore
import Testing

@MainActor @Suite struct DraftNavigation44Tests {
    @Test(arguments: ["menu", "private", "question", "about", "week"])
    func outsideTheSidebarCannotDropANewQuestion(_ entry: String) throws {
        let engine = ScriptedEngineService()
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(engine)
        let text = "  Keep my café question.\n"
        chat.draft = text
        switch entry {
        case "menu", "private":
            // MferenceMacApp's menu bar actions, without opening any window.
            if !chat.keepUnsentReview() { chat.newChat(isPrivate: entry == "private") }
        case "question": chat.startChat(question: "Other search")
        case "about": chat.startChat(about: URL(filePath: "/synthetic/Index.txt"))
        default: #expect(!chat.continueChat(title: "Week", context: "Summary", turns: [("Q", "A")]))
        }
        #expect(chat.draft.utf8.elementsEqual(text.utf8))
        #expect(chat.errorMessage != nil && !chat.canRetryAfterError)
        #expect(chat.selectedID == nil && !chat.isPrivate && engine.requests.isEmpty)
        #expect(try chat.store.conversations().isEmpty)
        chat.draft = ""
        chat.startChat(question: "Now I am ready")
        #expect(chat.draft == "Now I am ready" && chat.errorMessage == nil)
    }

    @Test func savedTextAndAllPendingFilesSurviveAnOutsideRequest() async throws {
        let engine = ScriptedEngineService()
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(engine)
        chat.draft = "First"
        chat.send()
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        let folder = try FindTempFolder()
        let file = try folder.write("Ready.txt", "Keep these bytes.")
        chat.draft = "Use both files."
        chat.attach([file, URL(filePath: "/synthetic/Broken.key")])
        await chat.waitForAttachments()
        let chips = chat.pendingAttachments
        try #require(chips.count == 2 && chips[0].attachment != nil && chips[1].isFailed)
        chat.startChat(question: "An unrelated search")
        #expect(chat.selectedID == id && chat.draft == "Use both files.")
        #expect(chat.pendingAttachments == chips && !chat.canSend)
        #expect(engine.requests.count == 1)

        // After deliberate removal an existing chat can safely park its text.
        chat.removeAttachment(chips[1].id)
        chat.draft = ""
        #expect(chat.keepUnsentReview())
        chat.removeAttachment(chips[0].id)
        chat.draft = "An ordinary saved draft"
        #expect(!chat.keepUnsentReview())
        chat.startChat(question: "Unrelated search")
        #expect(chat.selectedID == nil && chat.draft == "Unrelated search")
        chat.select(id)
        #expect(chat.draft == "An ordinary saved draft" && chat.pendingAttachments.isEmpty)
    }

    @Test func aBlockedShortcutDoesNotStopAnAlreadyQueuedTurn() async throws {
        let engine = ScriptedEngineService(replies: [.init(content: "One"), .init(content: "Two")])
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(engine)
        chat.draft = "First"
        chat.send()
        let id = try #require(chat.selectedID)
        chat.draft = "Second"
        try #require(chat.canQueue)
        chat.send()
        chat.attach([URL(filePath: "/synthetic/Unreadable.key")])
        let chips = chat.pendingAttachments
        try #require(chips.count == 1 && chips[0].isFailed)
        chat.startChat(about: URL(filePath: "/synthetic/Another.txt"))
        await chat.waitUntilIdle()
        #expect(chat.selectedID == id && chat.pendingAttachments == chips)
        #expect(engine.requests.count == 2 && chat.queuedMessages.isEmpty)
        #expect(chat.messages.last?.content == "Two" && chat.errorMessage == nil)
    }
}
#endif
