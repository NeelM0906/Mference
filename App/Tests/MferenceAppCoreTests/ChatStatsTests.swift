import Foundation
import MferenceAppCore
import Testing

/// The numbers the metrics row reads (spec 5.4): per answer, summed over its
/// model requests, and per chat. Counts come from the engine; what a
/// request does not report (cached tokens, drafts) is nil, never estimated.
@MainActor
@Suite struct ChatStatsTests {
    static let call = ToolCall(id: "c1", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")

    @Test func anAnswerSumsItsRequestsAndToolCalls() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.call], promptTokens: 300, prefillSeconds: 0.5, decodeSeconds: 0.25),
            .init(content: "The Duo is $499 [1].", promptTokens: 420, prefillSeconds: 0.25, decodeSeconds: 1.0),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        await chat.waitUntilIdle()

        let stats = try #require(chat.chatStats)
        #expect(stats.turns == 1)
        #expect(stats.current == nil)
        let answer = try #require(stats.last)
        #expect(answer.requests == 2)
        #expect(answer.toolCalls == 1)
        #expect(answer.promptTokens == 720)
        #expect(answer.prefillSeconds == 0.75)
        #expect(answer.decodeSeconds == 1.25)
        #expect(answer.completionTokens > 0)
        #expect(answer.decodeTokensPerSecond == Double(answer.completionTokens) / 1.25)
        #expect(answer.timeToFirstToken != nil)
        #expect(answer.modelTime > .zero)
        // Not reported by these requests: nil, not zero.
        #expect(answer.cachedPromptTokens == nil)
        #expect(answer.cacheReuse == nil)
        #expect(answer.draftTokensAccepted == nil)
    }

    @Test func aChatCountsEachAnswerAndTheirTotal() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "One.", promptTokens: 100, decodeSeconds: 0.5),
            .init(content: "Two.", promptTokens: 150, decodeSeconds: 0.5),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        #expect(chat.chatStats == nil)
        for question in ["First?", "Second?"] {
            chat.draft = question
            chat.send()
            await chat.waitUntilIdle()
        }

        let stats = try #require(chat.chatStats)
        #expect(stats.turns == 2)
        #expect(stats.answers.map(\.requests) == [1, 1])
        #expect(stats.total.promptTokens == 250)
        #expect(stats.total.requests == 2)
        #expect(stats.total.decodeSeconds == 1.0)
        #expect(stats.averageTimeToFirstToken != nil)
        #expect(stats.last == stats.answers.last)
    }

    @Test func statsBelongToTheirOwnChat() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Hello.", promptTokens: 40)])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Hi"
        chat.send()
        await chat.waitUntilIdle()
        let first = try #require(chat.selectedID)
        #expect(chat.chatStats?.total.promptTokens == 40)

        chat.newChat()
        #expect(chat.chatStats == nil)
        chat.select(first)
        #expect(chat.chatStats?.total.promptTokens == 40)

        await chat.delete(first)
        #expect(chat.statsByConversation[first] == nil)
    }

    /// While the answer is written the row shows it live; a stopped answer
    /// keeps the requests it finished.
    @Test func theAnswerBeingWrittenShowsLiveAndAStopKeepsWhatFinished() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.call], promptTokens: 200),
            .init(content: String(repeating: "slow ", count: 40), chunk: 1, delay: .milliseconds(20)),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Search then write slowly"
        chat.send()
        for _ in 0..<1_000 where chat.chatStats?.current?.toolCalls != 1 {
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(chat.chatStats?.current?.toolCalls == 1)
        #expect(chat.chatStats?.current?.requests == 1)
        #expect(chat.chatStats?.turns == 1)
        chat.stop()
        await chat.waitUntilIdle()

        let stats = try #require(chat.chatStats)
        #expect(stats.current == nil)
        #expect(stats.answers.count == 1)
        #expect(stats.answers[0].requests == 1)
        #expect(stats.answers[0].promptTokens == 200)
        #expect(stats.answers[0].toolCalls == 1)
    }

    /// A later request reuses the prompt the engine read for the one before
    /// (engine ask E2): the reuse reaches the answer's numbers.
    @Test func cachedPromptTokensReachTheAnswer() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.call], promptTokens: 300, cachedPromptTokens: 0),
            .init(content: "Done [1].", promptTokens: 420, cachedPromptTokens: 380),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        await chat.waitUntilIdle()

        let answer = try #require(chat.chatStats?.last)
        #expect(answer.cachedPromptTokens == 380)
        #expect(answer.cacheReuse == 380.0 / 720.0)
    }

    @Test func ratesUseOnlyWhatTheEngineMeasured() {
        var stats = AnswerStats()
        #expect(stats.decodeTokensPerSecond == nil)
        #expect(stats.prefillTokensPerSecond == nil)
        stats.promptTokens = 1_000
        stats.completionTokens = 50
        stats.prefillSeconds = 2
        stats.decodeSeconds = 2
        #expect(stats.decodeTokensPerSecond == 25)
        #expect(stats.prefillTokensPerSecond == 500)
        #expect(stats.cacheReuse == nil)
        // Reused tokens are not read again: only the rest count for prefill.
        stats.cachedPromptTokens = 900
        #expect(stats.cacheReuse == 0.9)
        #expect(stats.prefillTokensPerSecond == 50)
    }
}
