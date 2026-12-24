import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct RetryEligibility54Tests {
    @Test func aRetainedQuestionButtonCannotOverrideANonRetryableError() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", error: .requestTooLarge("The question is too long.")),
            .init(content: "Unexpected second request.")
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let conversation = try store.createConversation(model: .gemma4_12b)
        try store.append(to: conversation, role: .user, content: "Review this question.")
        let chat = ChatViewModel(service: service, store: store)
        chat.select(conversation.id)
        chat.draft = "Unsent follow-up"
        let list = MessageList(model: chat, stepsExpanded: false, harness: nil)
        let question = try #require(chat.messages.last)
        let retry = try #require(list.retryAction(for: question))
        retry()
        await chat.waitUntilIdle()
        let error = try #require(chat.errorMessage)
        try #require(service.requests.count == 1 && !chat.canRetryAfterError && chat.canRequestReply)
        try #require(chat.messages.last?.id == question.id && conversation.orderedMessages.last?.id == question.id)
        try #require(list.retryAction(for: question) == nil)
        // The now-hidden button and any queued activation must agree.
        retry()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        #expect(chat.errorMessage == error && chat.messages.last?.id == question.id)
        #expect(conversation.orderedMessages.count == 1 && chat.draft == "Unsent follow-up")
    }

    @Test(arguments: ["call", "pending", "settled"])
    func aHiddenToolTurnIsNotAnUnansweredQuestion(_ tail: String) async throws {
        let service = ScriptedEngineService()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let conversation = try store.createConversation(model: .gemma4_12b)
        try store.append(to: conversation, role: .user, content: "Draft an email.")
        let chat = ChatViewModel(service: service, store: store)
        chat.select(conversation.id)
        let list = MessageList(model: chat, stepsExpanded: false, harness: nil)
        let question = try #require(chat.messages.last)
        let retry = try #require(list.retryAction(for: question))
        let call = ToolCall(id: "one", name: "draft_mail", arguments: .object([:]), argumentsJSON: "{}")
        try store.append(to: conversation, role: .assistant, content: "") {
            $0.toolCalls = [call]
            $0.finishRawValue = ChatFinish.toolCalls.rawValue
        }
        if tail != "call" {
            try store.append(to: conversation, role: .tool, content: "Recorded result") {
                $0.toolCallID = call.id
                $0.toolName = call.name
                $0.finishRawValue = tail == "pending" ? ChatAction.pending.rawValue : ChatAction.settled.rawValue
            }
        }
        chat.select(conversation.id)
        try #require(chat.messages.last?.id == question.id && chat.errorMessage == nil)
        #expect(list.retryAction(for: question) == nil)
        retry()
        await chat.waitUntilIdle()
        #expect(service.requests.isEmpty && chat.errorMessage == nil)
    }
}
