import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct ErrorRetry58Tests {
    @Test(arguments: [false, true], ["chat", "turn", "error", "blocked"])
    func aRetainedErrorCannotRetryAnotherRequest(_ home: Bool, _ change: String) async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", error: .busy),
            .init(content: "", error: .busy),
            .init(content: "Unexpected retry.")
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: service, store: store)
        chat.draft = "Summarize my first question."
        chat.send()
        await chat.waitUntilIdle()
        let origin = try #require(chat.selectedID)
        let error = try #require(chat.errorMessage)
        let retry = try #require(ErrorLine.retryAction(for: chat, error: error, home: home))
        switch change {
        case "chat", "turn":
            if change == "chat" { chat.newChat() }
            chat.draft = "Create a note titled Errands with text Seedlings."
            chat.send()
            await chat.waitUntilIdle()
            try #require((chat.selectedID != origin) == (change == "chat"))
            try #require(chat.errorMessage == error && chat.canRetryAfterError)
        case "error":
            chat.answerFailed(EngineServiceError.pressureInterruption, conversationID: origin)
            try #require(chat.errorMessage != error && chat.canRetryAfterError)
        default:
            chat.answerFailed(EngineServiceError.requestTooLarge(error), conversationID: origin)
            chat.errorMessage = error // Same visible text, retry eligibility revoked.
            try #require(!chat.canRetryAfterError)
        }
        chat.draft = "Edited follow-up"
        let count = service.requests.count
        let tail = chat.selectedConversation?.orderedMessages.last?.id
        let current = chat.errorMessage
        try #require(chat.canRequestReply)
        retry()
        await chat.waitUntilIdle()
        #expect(service.requests.count == count)
        #expect(chat.selectedConversation?.orderedMessages.last?.id == tail)
        #expect(chat.errorMessage == current && chat.draft == "Edited follow-up")
    }

    @Test(arguments: [false, true])
    func theCurrentErrorCanRetryItsQuestion(_ home: Bool) async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", error: .busy), .init(content: "Recovered.")
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: service, store: store)
        chat.draft = "What did I ask?"
        chat.send()
        await chat.waitUntilIdle()
        let error = try #require(chat.errorMessage)
        let retry = try #require(ErrorLine.retryAction(for: chat, error: error, home: home))
        chat.draft = "Unsent correction"
        retry()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 2 && chat.errorMessage == nil)
        #expect(chat.messages.map(\.content) == ["What did I ask?", "Recovered."])
        #expect(chat.draft == "Unsent correction")
    }
}
