import Foundation
@testable import MferenceAppCore
import Testing

/// The metrics row under the composer is there as soon as a chat is on
/// screen: its context is estimated from the chat's prompt without a
/// request, and its answers' numbers are saved with the chat, so a relaunch
/// keeps them.
@MainActor
@Suite struct ChatMetricsKeptTests {
    @Test func aNewChatShowsItsContextBeforeAnyRequest() throws {
        let service = ScriptedEngineService()
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        #expect(chat.selectedID == nil)

        let context = try #require(chat.contextUsage)
        #expect(context.window == 32_768)
        #expect(context.instructions > 0)
        #expect(context.conversation == 0)
        #expect(context.isEstimate)
        #expect(service.requests.isEmpty)

        chat.newChat()
        #expect(chat.contextUsage?.window == 32_768)
    }

    @Test func switchingTheModelEstimatesTheContextAgain() async throws {
        let service = ScriptedEngineService(options: [
            .init(model: .gemma4_12b, availability: .ready, contextLength: 32_768),
            .init(model: .minicpm5_15b, availability: .ready, contextLength: 16_384),
        ])
        let (chat, _) = try await ChatBudgetTests.chat(service)
        #expect(chat.contextUsage?.window == 32_768)
        chat.selectModel(.minicpm5_15b)
        #expect(chat.model == .minicpm5_15b)
        #expect(chat.contextUsage?.window == 16_384)
        #expect(service.requests.isEmpty)
    }

    @Test func turningToolsOnCountsTheirDefinitions() throws {
        let (chat, _) = try ChatViewModelTests.viewModel(ScriptedEngineService(), tools: StubToolbox())
        let without = try #require(chat.contextUsage)
        chat.setWebEnabled(true)
        let with = try #require(chat.contextUsage)
        #expect(with.tools > without.tools)
    }

    @Test func anOpenedChatShowsItsContextAfterARelaunch() async throws {
        let service = ScriptedEngineService(fallback: .init(content: String(repeating: "word ", count: 200)))
        let (first, container) = try ChatViewModelTests.viewModel(service)
        first.draft = "Tell me something long"
        first.send()
        await first.waitUntilIdle()
        let id = try #require(first.selectedID)
        let requests = service.requests.count

        let relaunched = ChatViewModel(service: service, store: ConversationStore(container: container))
        relaunched.select(id)
        let context = try #require(relaunched.contextUsage)
        #expect(context.window == 32_768)
        #expect(context.instructions > 0)
        #expect(context.conversation > 200)
        #expect(service.requests.count == requests, "estimated without a request")
        // The estimate leaves the chat's record as the next answer finds it.
        #expect(relaunched.chatRecords[id]?.rewrites == [ChatRecord.restored])

        relaunched.newChat()
        #expect(relaunched.contextUsage?.conversation == 0)
        relaunched.select(id)
        #expect(relaunched.contextUsage?.conversation == context.conversation)
    }

    @Test func theAnswersNumbersSurviveARelaunch() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "One.", promptTokens: 100, prefillSeconds: 0.25, decodeSeconds: 0.5),
            .init(content: "Two.", promptTokens: 150, prefillSeconds: 0.25, decodeSeconds: 0.5,
                  cachedPromptTokens: 90),
            .init(content: "Three.", promptTokens: 220, decodeSeconds: 0.5),
        ])
        let (first, container) = try ChatViewModelTests.viewModel(service)
        for question in ["First?", "Second?"] {
            first.draft = question
            first.send()
            await first.waitUntilIdle()
        }
        let id = try #require(first.selectedID)
        let before = try #require(first.chatStats)

        let relaunched = ChatViewModel(service: service, store: ConversationStore(container: container))
        #expect(relaunched.chatStats == nil)
        relaunched.select(id)
        let after = try #require(relaunched.chatStats)
        #expect(after.turns == 2)
        #expect(after.last == before.last)
        #expect(after.total == before.total)
        #expect(after.averageTimeToFirstToken == before.averageTimeToFirstToken)
        #expect(after.last?.decodeTokensPerSecond != nil)
        #expect(after.last?.cachedPromptTokens == 90)

        relaunched.draft = "Third?"
        relaunched.send()
        await relaunched.waitUntilIdle()
        let third = try #require(relaunched.chatStats)
        #expect(third.turns == 3)
        #expect(third.total.promptTokens == 470)
        #expect(third.last?.promptTokens == 220)

        // And again after a second relaunch.
        let again = ChatViewModel(service: service, store: ConversationStore(container: container))
        again.select(id)
        #expect(again.chatStats?.turns == 3)
        #expect(again.chatStats?.total == third.total)
        #expect(again.chatStats?.averageTimeToFirstToken == third.averageTimeToFirstToken)
    }

    /// A record saved before the numbers were kept reads as it did, with no
    /// numbers; one without numbers saves no key for them.
    @Test func aRecordWithoutNumbersStillReads() throws {
        let old = Data(#"{"events":[],"sections":[],"notes":{},"requestCount":3}"#.utf8)
        let record = try JSONDecoder().decode(ChatRecord.self, from: old)
        #expect(record.requestCount == 3)
        #expect(record.stats == nil)

        let saved = try #require(ChatRecord().saved)
        let keys = try #require(try JSONSerialization.jsonObject(with: saved) as? [String: Any]).keys
        #expect(!keys.contains("stats"))
    }

    /// Saved numbers keep the last answer whole and fold the earlier ones
    /// into one sum, so a long chat's record stays small.
    @Test func savedNumbersFoldEarlierAnswers() throws {
        var stats = ChatStats()
        for number in 1...5 {
            var answer = AnswerStats()
            answer.requests = number
            answer.promptTokens = number * 100
            answer.completionTokens = 10
            answer.decodeSeconds = 0.5
            answer.timeToFirstToken = .milliseconds(100 * number)
            stats.update(current: answer)
            stats.finishCurrent()
        }
        let data = try JSONEncoder().encode(stats)
        let restored = try JSONDecoder().decode(ChatStats.self, from: data)
        #expect(restored.turns == 5)
        #expect(restored.answers.count == 1)
        #expect(restored.last == stats.last)
        #expect(restored.total == stats.total)
        #expect(restored.averageTimeToFirstToken == stats.averageTimeToFirstToken)
        // Folded once more after another round trip: nothing doubles.
        let twice = try JSONDecoder().decode(ChatStats.self, from: JSONEncoder().encode(restored))
        #expect(twice.turns == 5 && twice.total == stats.total)
    }
}
