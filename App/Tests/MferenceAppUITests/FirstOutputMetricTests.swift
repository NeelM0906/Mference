import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct FirstOutputMetricTests {
    // Feed the recorded event times directly. Neither first update is an answer word.
    @Test(arguments: [false, true])
    func firstOutputSurvivesLaterTextAndReopening(toolFirst: Bool) throws {
        var stats = ChatStats()
        var prior = AnswerStats()
        prior.requests = 1
        prior.timeToFirstToken = .milliseconds(2500)
        stats.update(current: prior)
        stats.finishCurrent()

        let call = ToolCall(id: "c1", name: "lookup", arguments: .object([:]), argumentsJSON: "{}")
        var answer = AnswerStats()
        answer.add(GenerationSummary(
            content: "", reasoning: toolFirst ? nil : "Checking", toolCalls: toolFirst ? [call] : [],
            finish: toolFirst ? .toolCalls : .stop, promptTokens: 50, completionTokens: 4, decodeSeconds: 0.25),
            elapsed: .seconds(1), firstToken: .milliseconds(500))
        answer.add(GenerationSummary(
            content: "Ready.", reasoning: nil, toolCalls: [], finish: .stop,
            promptTokens: 60, completionTokens: 8, decodeSeconds: 0.25),
            elapsed: .seconds(3), firstToken: .seconds(3))
        stats.update(current: answer)
        stats.finishCurrent()

        let saved = try JSONEncoder().encode(stats)
        let restored = try JSONDecoder().decode(ChatStats.self, from: saved)
        let speed = try #require(LiveChatMapping.metrics(stats: restored, context: nil).speed)
        #expect(speed.firstTokenLast == 0.5)
        #expect(speed.firstTokenAverage == 1.5)
        let rows = SpeedPanel.rows(speed)
        #expect(rows.prefix(2).map(\.0) == ["First output, latest turn", "First output, average"])
        #expect(rows.prefix(2).map(\.1) == ["0.5 s", "1.5 s"])
        #expect(MetricsFormat.speedPill(speed, style: .detailed) == "2 turns · 2 steps · 24 tok/s")
    }

    @Test func missingTimesStayAbsent() {
        var speed = ChatMetricsSnapshot.Speed(turns: 2, steps: 1, writingTokensPerSecond: 24)
        #expect(SpeedPanel.rows(speed).count == 1)
        speed.firstTokenAverage = 1.5
        let rows = SpeedPanel.rows(speed)
        #expect(rows.count == 2)
        #expect(rows.first?.0 == "First output, average")
        #expect(rows.first?.1 == "1.5 s")
    }

    @Test func thinkingChoicesDescribeBehaviorWithoutPromisingInstantText() {
        #expect(ThinkingLevel.switchChoices == [.off, .on])
        #expect(ThinkingLevel.off.summary == "No separate thinking step")
        #expect(ThinkingLevel.on.summary == "Thinks before answering. The reply may take longer to appear.")
    }
}
