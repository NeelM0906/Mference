import AppKit
@testable import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

@MainActor @Suite struct SelectedPrivateNewChatTests {
    @Test func newPrivateChatBeforeEitherChatHasAnIDRetiresThePreviousReview() async throws {
        let services = AppServices.preview()
        let chat = ChatViewModel(service: services.engine, store: ConversationStore(container: services.modelContainer))
        let window = SelectedReviewWindow(show: { _ in })
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let controller = SelectedReviewController(window: window, store: store)
        defer {
            controller.close()
            try? store.forget()
        }

        chat.newChat(isPrivate: true)
        let firstSession = chat.reviewSession
        await controller.open(.text("First private excerpt"), services: services, chat: chat)
        let first = try #require(controller.flow)
        let firstWindow = try #require(window.window)
        first.question = "What does the first excerpt say?"
        try #require(first.isPrivate && first.sources.count == 1)
        try #require(chat.isPrivate && chat.selectedID == nil)

        // Both the conversation ID and privacy flag stay the same. Starting
        // another private chat must still invalidate the old review immediately.
        chat.newChat(isPrivate: true)
        #expect(chat.isPrivate && chat.selectedID == nil)
        #expect(chat.reviewSession != firstSession)
        #expect(controller.flow == nil)
        #expect(window.window == nil)
        #expect(first.sources.isEmpty && first.question.isEmpty)

        await controller.open(.text("Second private excerpt"), services: services, chat: chat)
        let second = try #require(controller.flow)
        let secondWindow = try #require(window.window)
        #expect(second !== first && secondWindow !== firstWindow)
        #expect(second.isPrivate && second.question.isEmpty)
        #expect(second.sources.map(\.text) == ["Second private excerpt"])
        #expect(!store.hasFile)
        await services.engine.shutdown()
    }
}
