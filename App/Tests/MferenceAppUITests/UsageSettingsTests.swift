import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// Settings › Usage: the words around the numbers, the chart's stacking,
/// and snapshots of the page with counts and empty.
@MainActor
@Suite struct UsageSettingsTests {
    /// Thirty days of answers on three models, plus historical Apple rows, a few
    /// "Summarize now" runs and one private chat: numbers only.
    static func fixture(now: Date = .now, calendar: Calendar = .current) -> [UsageRecord] {
        var generator = SeededGenerator(seed: 7)
        let models: [(AppModel, Int, Int, Double)] = [
            (.gemma4_12b, 7, 26_000, 48), (.swiftQwen4, 3, 31_000, 31), (.minicpm5_15b, 1, 36_000, 39),
        ]
        let chats = (0..<52).map { _ in UUID() }
        var rows: [UsageRecord] = []
        for day in 0..<30 {
            let date = calendar.date(byAdding: .day, value: -day, to: now) ?? now
            for (model, perDay, prompt, speed) in models {
                let count = Int.random(in: 0...(perDay * 2), using: &generator)
                for _ in 0..<count {
                    let size = Int(Double(prompt) * Double.random(in: 0.4...1.6, using: &generator))
                    let cached = Int(Double(size) * Double.random(in: 0.55...0.85, using: &generator))
                    let written = Int.random(in: 600...3_200, using: &generator)
                    rows.append(UsageRecord(date: date.addingTimeInterval(-Double(count) * 600), model: model,
                                            chat: chats[Int.random(in: 0..<chats.count, using: &generator)],
                                            kind: .answer, promptTokens: size, cachedPromptTokens: cached,
                                            completionTokens: written, reasoningTokens: written / 3,
                                            decodeSeconds: Double(written) / speed, prefillSeconds: 1))
                }
            }
            if day % 9 == 0 {
                rows.append(UsageRecord(date: date, model: .apple, chat: chats[day], kind: .answer))
                rows.append(UsageRecord(date: date, model: .gemma4_12b, chat: chats[day], kind: .summary,
                                        promptTokens: 9_000, cachedPromptTokens: 0, completionTokens: 700,
                                        reasoningTokens: 0, decodeSeconds: 14, prefillSeconds: 3))
            }
        }
        return rows
    }

    struct SeededGenerator: RandomNumberGenerator {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    @Test func theCaptionAndModelLinesReadAsDrawn() {
        var report = UsageReport(range: .days30)
        report.answers = 348
        report.chats = 52
        #expect(UsageSettingsSection.caption(report) == "tokens in the last 30 days · 348 answers in 52 chats")
        report.answers = 1
        report.chats = 1
        #expect(UsageSettingsSection.caption(report) == "tokens in the last 30 days · 1 answer in 1 chat")
        var gemma = ModelUsage(model: .gemma4_12b, answers: 212)
        gemma.share = 0.573
        gemma.reportsTokens = true
        #expect(UsageSettingsSection.modelLine(gemma) == "57% of tokens · 212 answers")
        let apple = ModelUsage(model: .apple, answers: 1)
        #expect(UsageSettingsSection.modelLine(apple) == "No token counts · 1 answer")
    }

    @Test func eachModelKeepsOneColorByRank() {
        let report = UsageLog.preview(Self.fixture()).report(.days30)
        let series = UsageSeries(report)
        let counted = report.models.filter(\.reportsTokens)
        let colors = counted.map { series.color(for: $0.model) }
        #expect(counted.first?.model == .gemma4_12b)
        #expect(colors.first == MFColor.accent)
        #expect(Set(colors.map { "\($0)" }).count == counted.count, "no two models share a color")
        #expect(series.color(for: .apple) == UsageSeries.noTokens)
    }

    @Test func theChartStacksEveryModelUpToTheDaysTotal() throws {
        let report = UsageLog.preview(Self.fixture()).report(.days30)
        let chart = UsageChart(report: report, colors: UsageSeries(report), calendar: .current)
        let points = chart.points
        #expect(!points.contains { $0.model == .apple }, "Apple's model has no tokens to draw")
        for bucket in report.days {
            let top = points.filter { $0.start == bucket.start }.map(\.high).max() ?? 0
            #expect(top == bucket.processed)
        }
        #expect(UsageChart.ticks(report.days.map(\.start)).count == 3)
        #expect(UsageChart.ticks([]).isEmpty)
    }

    @Test func theUsagePaneSitsAfterTools() {
        #expect(SettingsView(tools: HarnessPreviewTools()).visiblePanes.prefix(4) == [.models, .chat, .tools, .usage])
        #expect(SettingsView(pane: .usage).initialPane == .usage)
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func thePageRendersWithCounts(colorScheme: ColorScheme) throws {
        let log = UsageLog.preview(Self.fixture())
        try Snapshot.render(SettingsView(settings: FixtureSettings(), pane: .usage).environment(log),
                            name: "08-settings-usage", canvas: CGSize(width: 1280, height: 1520),
                            colorScheme: colorScheme)
    }

    @Test func thePageRendersEmpty() throws {
        let empty = UsageLog.preview([])
        try Snapshot.render(SettingsView(settings: FixtureSettings(), pane: .usage).environment(empty),
                            name: "08-settings-usage-empty")
        #expect(empty.report(.days30).hasRows == false)
    }
}
