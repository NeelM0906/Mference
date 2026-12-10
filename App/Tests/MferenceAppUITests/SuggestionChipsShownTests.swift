import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

/// The starter chips under the composer show only in a chat with no
/// messages yet (owner decision): from the first send on, the space goes
/// back to the conversation, after a relaunch too.
@MainActor
@Suite struct SuggestionChipsShownTests {
    @Test func chipsShowOnlyBeforeTheFirstMessage() async throws {
        let container = try AppModelContainer.inMemory()
        let service = ScriptedEngineService(fallback: .init(content: "Hi.", chunk: 1, delay: .milliseconds(5)))
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        #expect(SuggestionChips.isShown(in: chat))

        chat.draft = "Hello"
        chat.send()
        #expect(!SuggestionChips.isShown(in: chat), "gone from the first send")
        await chat.waitUntilIdle()
        #expect(!SuggestionChips.isShown(in: chat))
        let id = try #require(chat.selectedID)

        chat.newChat()
        #expect(SuggestionChips.isShown(in: chat), "a new empty chat shows them again")
        chat.select(id)
        #expect(!SuggestionChips.isShown(in: chat), "an older chat does not")

        let relaunched = ChatViewModel(service: service, store: ConversationStore(container: container))
        #expect(SuggestionChips.isShown(in: relaunched))
        relaunched.select(id)
        #expect(!SuggestionChips.isShown(in: relaunched), "nor after a relaunch")
    }
}
