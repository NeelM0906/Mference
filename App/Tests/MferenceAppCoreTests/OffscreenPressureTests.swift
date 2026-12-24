import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor @Suite struct OffscreenPressureTests {
    @Test(arguments: [false, true])
    func offscreenContextRefusalKeepsTheQuestionAndAnyPreviousAnswer(retrying: Bool) async throws {
        let question = "First line\n" + String(repeating: "detail ", count: 256) + "last line"
        let refusal = ScriptedEngineService.Reply(content: "", error: .requestTooLarge("private diagnostic"))
        let service = ScriptedEngineService(replies: retrying ? [.init(content: "Earlier answer"), refusal] : [refusal])
        let (chat, container) = try ChatViewModelTests.viewModel(service)
        if retrying {
            await ChatBudgetTests.ask(chat, question)
            try #require(chat.canRequestReply)
            chat.regenerate()
        } else {
            chat.draft = question
            chat.send()
        }
        let id = try #require(chat.selectedID)
        chat.draft = "Unsent"
        chat.newChat() // Switch before the answer task runs.
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == nil)
        #expect(!chat.canRetryAfterError)
        let expected = retrying ? [question, "Earlier answer"] : [question]
        #expect(try ChatViewModelTests.storedMessages(container).map(\.content) == expected)
        #expect(service.requests.last?.turns.contains { $0.content?.contains(question) == true } == true)
        chat.select(id)
        #expect(chat.messages.map(\.content) == expected)
        #expect(chat.draft == "Unsent")
        #expect(chat.errorMessage?.contains("too long") == true)
        #expect(chat.errorMessage?.contains("shorter") == true)
        #expect(chat.errorMessage?.contains("private diagnostic") != true)
        #expect(!chat.canRetryAfterError)
        #expect(!chat.canAnswerNow)
        chat.newChat()
        chat.select(id)
        #expect(chat.errorMessage == nil)
        #expect(service.requests.count == (retrying ? 2 : 1))
    }

    @Test func noTextBeforePressureCanBeRetriedOnlyInItsChat() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", error: .pressureInterruption), .init(content: "Recovered")
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Original"
        chat.send()
        let id = try #require(chat.selectedID)
        // The main actor has not yielded to the answer task.
        chat.draft = "Keep this draft"
        chat.newChat()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == nil)
        #expect(!chat.canRetryAfterError)
        #expect(try ChatViewModelTests.storedMessages(container).map(\.content) == ["Original"])

        chat.select(id)
        #expect(chat.messages.map(\.content) == ["Original"])
        #expect(chat.draft == "Keep this draft")
        #expect(service.requests.count == 1)
        #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        #expect(chat.canRequestReply && chat.canRetryAfterError)
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 2)
        chat.newChat()
        chat.select(id)
        #expect(chat.errorMessage == nil)
        #expect(!chat.canRetryAfterError)
        #expect(chat.messages.map(\.content) == ["Original", "Recovered"])
        #expect(chat.draft == "Keep this draft")
    }

    @Test func offscreenManualSummaryInterruptionNeverOffersAnswerRetry() async throws {
        let service = ScriptedEngineService(fallback: .init(content: "Saved"), chooser: { turns, _ in
            ChatBudgetTests.isSummaryRequest(turns) ? .init(content: "", error: .pressureInterruption) : nil
        })
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        await ChatBudgetTests.ask(chat, "First")
        await ChatBudgetTests.ask(chat, "Second")
        let id = try #require(chat.selectedID)
        let before = chat.messages.map(\.id)
        chat.summarizeNow()
        try #require(chat.isSummarizing)
        chat.newChat()
        await chat.waitUntilIdle()
        #expect(!chat.isSummarizing)
        #expect(chat.errorMessage == nil)
        chat.select(id)
        #expect(service.requests.count == 3)
        #expect(ChatBudgetTests.isSummaryRequest(service.requests.last?.turns ?? []))
        #expect(try ChatBudgetTests.record(chat).summary == nil)
        #expect(chat.messages.map(\.id) == before)
        #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        #expect(!chat.canRetryAfterError)
        #expect(chat.canSummarizeNow)
        chat.newChat()
        chat.select(id)
        #expect(chat.errorMessage == nil)
        #expect(service.requests.count == 3)
    }
}
