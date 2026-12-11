import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

/// The metrics row under the composer is there whenever a chat is on
/// screen, and a llama.cpp answer (Quick, Qwen 4: no cache reuse reported,
/// with or without draft decoding) shows its speed.
@MainActor
@Suite struct MetricsRowShownTests {
    private static func chat(_ service: ScriptedEngineService) throws -> ChatViewModel {
        ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
    }

    /// A llama.cpp completion as `EngineService.summary` makes it: timings,
    /// no cached prompt tokens, draft counts only with a drafter.
    private static func llamaReply(drafted: Bool) -> ScriptedEngineService.Reply {
        var reply = ScriptedEngineService.Reply(content: "Paris.", promptTokens: 400)
        reply.updates.removeLast()
        reply.updates.append(.completed(GenerationSummary(
            content: "Paris.", reasoning: nil, toolCalls: [], finish: .stop,
            promptTokens: 400, completionTokens: 24, prefillSeconds: 0.25, decodeSeconds: 0.5,
            cachedPromptTokens: nil, reasoningTokens: nil,
            draftTokensProposed: drafted ? 30 : nil, draftTokensAccepted: drafted ? 21 : nil)))
        return reply
    }

    @Test func anEmptyChatShowsTheContextRing() throws {
        let chat = try Self.chat(ScriptedEngineService())
        let metrics = LiveChatMapping.metrics(stats: chat.chatStats, context: chat.contextUsage)
        #expect(metrics.speed == nil && metrics.cache == nil)
        let context = try #require(metrics.context)
        #expect(context.window == 32_768 && context.used > 0 && context.isEstimate)
    }

    @Test(arguments: [false, true])
    func aLlamaCppAnswerShowsSpeedAndContextWithoutCache(drafted: Bool) async throws {
        let service = ScriptedEngineService(replies: [Self.llamaReply(drafted: drafted)])
        let chat = try Self.chat(service)
        chat.draft = "Capital of France?"
        chat.send()
        await chat.waitUntilIdle()

        let metrics = LiveChatMapping.metrics(stats: chat.chatStats, context: chat.contextUsage)
        let speed = try #require(metrics.speed)
        #expect(speed.writingTokensPerSecond == 48)
        #expect(speed.readingTokensPerSecond == 1_600)
        #expect(speed.draftAcceptance == (drafted ? 0.7 : nil))
        #expect(metrics.cache == nil)
        #expect(metrics.context != nil)
    }
}
