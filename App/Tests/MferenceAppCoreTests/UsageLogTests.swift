import Foundation
import MferenceAppCore
import Testing

/// Settings › Usage (owner-approved 2026-12-10): one numbers-only row per
/// finished answer or summary in a small append-only file, read back as
/// totals by range, model and day.
@MainActor
@Suite struct UsageLogTests {
    static let calendar: Calendar = {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "UTC")!
        return calendar
    }()

    /// 10 Dec 2026, 12:00 UTC.
    static let now = Date(timeIntervalSince1970: 1_796_904_000)

    static func daysAgo(_ days: Double, hours: Double = 0) -> Date {
        now.addingTimeInterval(-(days * 86_400 + hours * 3_600))
    }

    static func temporaryURL() -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "usage-\(UUID().uuidString)", directoryHint: .isDirectory)
            .appending(path: "Usage.jsonl")
    }

    static func record(_ model: AppModel, at date: Date, chat: UUID = UUID(), kind: UsageRecord.Kind = .answer,
                       prompt: Int = 1_000, cached: Int = 600, completion: Int = 200, reasoning: Int = 50,
                       decode: Double = 4, prefill: Double = 1) -> UsageRecord {
        UsageRecord(date: date, model: model, chat: chat, kind: kind,
                    promptTokens: prompt, cachedPromptTokens: cached, completionTokens: completion,
                    reasoningTokens: reasoning, decodeSeconds: decode, prefillSeconds: prefill)
    }

    // MARK: Aggregation

    @Test func totalsAddUpProcessedIsReusedPlusFreshPlusWritten() throws {
        let log = UsageLog(url: Self.temporaryURL())
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        log.append(Self.record(.swiftQwen4, at: Self.daysAgo(2), prompt: 5_000, cached: 4_000, completion: 900, reasoning: 300))
        let report = log.report(.days30, now: Self.now, calendar: Self.calendar)
        #expect(report.totals.reused == 4_600)
        #expect(report.totals.readFresh == 1_400)
        #expect(report.totals.written == 1_100)
        #expect(report.totals.processed == report.totals.reused + report.totals.readFresh + report.totals.written)
        #expect(report.totals.processed == 7_100)
        #expect(report.totals.thinking == 350)
        #expect(report.totals.answer == 750)
        #expect(report.totals.answer + report.totals.thinking == report.totals.written)
        #expect(report.answers == 2)
        #expect(report.chats == 2)
    }

    @Test func eachRangeCountsOnlyItsRows() throws {
        let log = UsageLog(url: Self.temporaryURL())
        let ages: [Double] = [0.1, 3, 20, 60, 200]
        for age in ages { log.append(Self.record(.gemma4_12b, at: Self.daysAgo(age))) }
        let counts = UsageRange.allCases.map { log.report($0, now: Self.now, calendar: Self.calendar).answers }
        #expect(UsageRange.allCases == [.hours24, .days7, .days30, .days90, .all])
        #expect(counts == [1, 2, 3, 4, 5])
    }

    @Test func modelsAreRankedByTokensWithTheirShareAndAnswers() throws {
        let log = UsageLog(url: Self.temporaryURL())
        let chat = UUID()
        for _ in 0..<3 { log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1), chat: chat)) }
        log.append(Self.record(.swiftQwen4, at: Self.daysAgo(1), prompt: 10_000, cached: 7_000, completion: 1_000,
                               reasoning: 0, decode: 20))
        let report = log.report(.days7, now: Self.now, calendar: Self.calendar)
        #expect(report.models.map(\.model) == [.swiftQwen4, .gemma4_12b])
        let qwen = try #require(report.models.first)
        #expect(qwen.processed == 11_000)
        #expect(qwen.answers == 1)
        #expect(qwen.read == 10_000)
        #expect(qwen.reusedShare == 0.7)
        #expect(qwen.written == 1_000)
        #expect(qwen.writingSpeed == 50)
        let gemma = report.models[1]
        #expect(gemma.processed == 3 * 1_200)
        #expect(gemma.answers == 3)
        #expect(gemma.writingSpeed == 50)
        #expect(abs(report.models.map(\.share).reduce(0, +) - 1) < 1e-9)
        #expect(report.chats == 2)
    }

    @Test func daysStackEveryModelAndFillTheRange() throws {
        let log = UsageLog(url: Self.temporaryURL())
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(0, hours: 1)))
        log.append(Self.record(.swiftQwen4, at: Self.daysAgo(0, hours: 2)))
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(2)))
        let report = log.report(.days7, now: Self.now, calendar: Self.calendar)
        #expect(report.days.count == 7)
        let today = try #require(report.days.last)
        #expect(today.start == Self.calendar.startOfDay(for: Self.now))
        #expect(today.byModel[.gemma4_12b] == 1_200)
        #expect(today.byModel[.swiftQwen4] == 1_200)
        #expect(today.processed == 2_400)
        #expect(report.days[report.days.count - 3].processed == 1_200)
        #expect(report.days.filter { $0.processed == 0 }.count == 5)
        #expect(report.peak?.start == today.start)
        // The Day table: newest first, only days with answers.
        #expect(report.dayRows.map(\.answers) == [2, 1])
        #expect(report.dayRows.first?.read == 2_000)
    }

    @Test func twentyFourHoursGoesByTheHour() throws {
        let log = UsageLog(url: Self.temporaryURL())
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(0, hours: 3)))
        let report = log.report(.hours24, now: Self.now, calendar: Self.calendar)
        #expect(report.days.count == 24)
        #expect(report.days.map(\.processed).reduce(0, +) == 1_200)
    }

    @Test func summariesCountInTotalsButAreNoAnswers() throws {
        let log = UsageLog(url: Self.temporaryURL())
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1), kind: .summary, prompt: 3_000, cached: 0,
                               completion: 400, reasoning: 0))
        let report = log.report(.days7, now: Self.now, calendar: Self.calendar)
        #expect(report.answers == 1)
        #expect(report.totals.processed == 1_200 + 3_400)
        #expect(report.models.first?.answers == 1)
    }

    // MARK: Apple's model

    @Test func applesAnswersCountWithoutTokens() throws {
        let log = UsageLog(url: Self.temporaryURL())
        log.append(UsageRecord(date: Self.daysAgo(1), model: .apple, chat: UUID(), kind: .answer))
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        let report = log.report(.days7, now: Self.now, calendar: Self.calendar)
        #expect(report.answers == 2)
        #expect(report.totals.processed == 1_200)
        let apple = try #require(report.models.first { $0.model == .apple })
        #expect(apple.answers == 1)
        #expect(apple.reportsTokens == false)
        #expect(apple.share == 0)
        #expect(report.models.last?.model == .apple)
        #expect(UsageFormat.tokens(apple.reportsTokens ? apple.processed : nil) == "—")
    }

    @Test func anAppleAnswerFromStatsHasNoTokens() {
        var stats = AnswerStats()
        stats.requests = 1
        let row = UsageRecord(answer: stats, model: .apple, chat: UUID(), kind: .answer, at: Self.now)
        #expect(row?.promptTokens == nil)
        #expect(row?.completionTokens == nil)
        let none = UsageRecord(answer: AnswerStats(), model: .gemma4_12b, chat: UUID(), kind: .answer, at: Self.now)
        #expect(none == nil, "an answer that made no model request is not counted")
    }

    // MARK: Storage

    @Test func rowsSurviveARelaunchAndResetClearsThemOnly() throws {
        let url = Self.temporaryURL()
        let first = UsageLog(url: url)
        first.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        first.append(Self.record(.minicpm5_15b, at: Self.daysAgo(2)))
        let second = UsageLog(url: url)
        #expect(second.report(.all, now: Self.now, calendar: Self.calendar).answers == 2)
        second.reset()
        #expect(second.report(.all, now: Self.now, calendar: Self.calendar).answers == 0)
        #expect(second.isEmpty)
        #expect(UsageLog(url: url).isEmpty)
        // Recording goes on after a reset.
        second.append(Self.record(.gemma4_12b, at: Self.daysAgo(0.5)))
        #expect(UsageLog(url: url).report(.all, now: Self.now, calendar: Self.calendar).answers == 1)
    }

    @Test func rowsOlderThanNinetyDaysFoldIntoDailyTotals() throws {
        let url = Self.temporaryURL()
        let log = UsageLog(url: url)
        let oldDay = Self.daysAgo(120)
        let chat = UUID()
        for _ in 0..<5 { log.append(Self.record(.gemma4_12b, at: oldDay, chat: chat)) }
        log.append(Self.record(.gemma4_12b, at: oldDay, kind: .summary, prompt: 100, cached: 0, completion: 10, reasoning: 0))
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(3)))
        let before = log.report(.all, now: Self.now, calendar: Self.calendar)
        log.compact(now: Self.now, calendar: Self.calendar)
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
        #expect(lines.count == 3, "one day row per model and kind, plus the recent row")
        let after = UsageLog(url: url).report(.all, now: Self.now, calendar: Self.calendar)
        #expect(after.totals == before.totals)
        #expect(after.answers == before.answers)
        #expect(after.chats == before.chats)
        #expect(after.models == before.models)
    }

    @Test func privateChatsAreCountedAsNumbersOnly() throws {
        let url = Self.temporaryURL()
        let log = UsageLog(url: url)
        var stats = AnswerStats()
        stats.requests = 1
        stats.promptTokens = 900
        stats.cachedPromptTokens = 100
        stats.completionTokens = 80
        stats.reasoningTokens = 20
        let chat = UUID()
        let row = try #require(UsageRecord(answer: stats, model: .gemma4_12b, chat: chat, kind: .answer, at: Self.now))
        log.append(row)
        let text = try String(contentsOf: url, encoding: .utf8)
        let object = try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        let allowed: Set = ["date", "model", "chat", "kind", "answers", "chats", "promptTokens",
                            "cachedPromptTokens", "completionTokens", "reasoningTokens",
                            "decodeSeconds", "prefillSeconds"]
        #expect(Set(object.keys).isSubset(of: allowed))
        for value in object.values {
            if let string = value as? String {
                #expect(string == chat.uuidString || string == AppModel.gemma4_12b.modelID || string == "answer"
                        || ISO8601DateFormatter().date(from: string) != nil, "only ids and dates: \(string)")
            }
        }
    }

    @Test func aDamagedLineIsSkipped() throws {
        let url = Self.temporaryURL()
        let log = UsageLog(url: url)
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("{\"date\": broken\n".utf8))
        try handle.close()
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        #expect(UsageLog(url: url).report(.all, now: Self.now, calendar: Self.calendar).answers == 2)
    }

    /// A write cut short (a crash, a full disk) leaves no newline: the next
    /// row starts its own line instead of joining the broken one (review R1-3).
    @Test func aRowAfterACutShortWriteKeepsItsOwnLine() throws {
        let url = Self.temporaryURL()
        let log = UsageLog(url: url)
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("{\"date\":\"2026-12-0".utf8))
        try handle.close()
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        #expect(UsageLog(url: url).report(.all, now: Self.now, calendar: Self.calendar).answers == 2)
    }

    /// A file the log cannot open for writing is left alone: the row is
    /// dropped, never the history (review R1-3).
    @Test func anUnwritableFileIsNeverReplaced() throws {
        let url = Self.temporaryURL()
        let log = UsageLog(url: url)
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: url.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: url.path) }
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        #expect(UsageLog(url: url).report(.all, now: Self.now, calendar: Self.calendar).answers == 2)
    }

    /// Rows this build cannot read (a retired model, a newer build's kind)
    /// survive folding untouched (review R1-2).
    @Test func rowsThisBuildCannotReadSurviveFolding() throws {
        let url = Self.temporaryURL()
        let log = UsageLog(url: url)
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(120)))
        let foreign = #"{"date":"2026-01-01T00:00:00Z","kind":"answer","model":"retired-model-1","promptTokens":5}"#
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data((foreign + "\n").utf8))
        try handle.close()
        let reopened = UsageLog(url: url)
        reopened.compact(now: Self.now, calendar: Self.calendar)
        let text = try String(contentsOf: url, encoding: .utf8)
        #expect(text.contains(foreign))
        #expect(UsageLog(url: url).report(.all, now: Self.now, calendar: Self.calendar).answers == 1)
    }

    @Test func csvHasAHeaderAndOneLinePerModelAndDay() throws {
        let log = UsageLog(url: Self.temporaryURL())
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        log.append(Self.record(.gemma4_12b, at: Self.daysAgo(1)))
        log.append(Self.record(.swiftQwen4, at: Self.daysAgo(2)))
        let csv = log.csv(.days7, now: Self.now, calendar: Self.calendar)
        let lines = csv.split(separator: "\n")
        #expect(lines.first == "day,model,answers,read,reused,read_fresh,answer,thinking,written,processed")
        #expect(lines.count == 3)
        #expect(lines.contains("2026-12-09,\(AppModel.gemma4_12b.modelID),2,2000,1200,800,300,100,400,2400"))
    }

    // MARK: Formatting

    @Test func tokenCountsReadShort() {
        #expect(UsageFormat.tokens(0) == "0")
        #expect(UsageFormat.tokens(940) == "940")
        #expect(UsageFormat.tokens(12_400) == "12.4K")
        #expect(UsageFormat.tokens(10_600_000) == "10.6M")
        #expect(UsageFormat.tokens(nil) == "—")
    }
}
