import Foundation
import Observation

/// One finished answer or summary, as numbers only: when, which model, which
/// chat, and its token counts. Never a word of what was asked or answered
/// (Settings › Usage, owner decision 2026-12-10). Private chats count too.
public struct UsageRecord: Sendable, Hashable, Codable {
    public enum Kind: String, Sendable, Hashable, Codable {
        /// An answer in a chat.
        case answer
        /// "Summarize now", which writes no answer.
        case summary
    }

    public var date: Date
    public var model: AppModel
    /// Nil on a day's total folded from older rows (`UsageLog.compact`).
    public var chat: UUID?
    public var kind: Kind
    /// 1, or how many a day's total folded.
    public var answers: Int
    /// The chats a day's total had answers in; nil on a single row.
    public var chats: Int?
    /// Nil when the model reports no tokens (Apple's model).
    public var promptTokens: Int?
    public var cachedPromptTokens: Int?
    public var completionTokens: Int?
    public var reasoningTokens: Int?
    public var decodeSeconds: Double?
    public var prefillSeconds: Double?

    public init(date: Date, model: AppModel, chat: UUID?, kind: Kind, answers: Int = 1, chats: Int? = nil,
                promptTokens: Int? = nil, cachedPromptTokens: Int? = nil, completionTokens: Int? = nil,
                reasoningTokens: Int? = nil, decodeSeconds: Double? = nil, prefillSeconds: Double? = nil) {
        self.date = date
        self.model = model
        self.chat = chat
        self.kind = kind
        self.answers = answers
        self.chats = chats
        self.promptTokens = promptTokens
        self.cachedPromptTokens = cachedPromptTokens
        self.completionTokens = completionTokens
        self.reasoningTokens = reasoningTokens
        self.decodeSeconds = decodeSeconds
        self.prefillSeconds = prefillSeconds
    }

    /// The row for an answer's (or a summary's) numbers; nil when it made no
    /// model request. Apple's model reports no tokens: its row counts the
    /// answer only.
    public init?(answer stats: AnswerStats, model: AppModel, chat: UUID, kind: Kind, at date: Date) {
        guard stats.requests > 0 else { return nil }
        self.init(date: date, model: model, chat: chat, kind: kind)
        guard model.isEngineModel else { return }
        promptTokens = stats.promptTokens
        cachedPromptTokens = stats.cachedPromptTokens ?? 0
        completionTokens = stats.completionTokens
        reasoningTokens = stats.reasoningTokens ?? 0
        decodeSeconds = stats.decodeSeconds
        prefillSeconds = stats.prefillSeconds
    }

    /// Whether the row carries token counts.
    public var reportsTokens: Bool { promptTokens != nil || completionTokens != nil }

    var reused: Int { min(cachedPromptTokens ?? 0, promptTokens ?? 0) }
    var readFresh: Int { (promptTokens ?? 0) - reused }
    var thinking: Int { min(reasoningTokens ?? 0, completionTokens ?? 0) }
    var answerTokens: Int { (completionTokens ?? 0) - thinking }
    var processed: Int { (promptTokens ?? 0) + (completionTokens ?? 0) }

    // The file names the model by its engine id, which outlives the app's
    // case names.
    private enum CodingKeys: String, CodingKey {
        case date, model, chat, kind, answers, chats, promptTokens, cachedPromptTokens,
             completionTokens, reasoningTokens, decodeSeconds, prefillSeconds
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let id = try container.decode(String.self, forKey: .model)
        guard let model = AppModel.allCases.first(where: { $0.modelID == id }) else {
            throw DecodingError.dataCorruptedError(forKey: .model, in: container, debugDescription: "Unknown model \(id)")
        }
        self.init(date: try container.decode(Date.self, forKey: .date), model: model,
                  chat: try container.decodeIfPresent(UUID.self, forKey: .chat),
                  kind: try container.decode(Kind.self, forKey: .kind),
                  answers: try container.decodeIfPresent(Int.self, forKey: .answers) ?? 1,
                  chats: try container.decodeIfPresent(Int.self, forKey: .chats),
                  promptTokens: try container.decodeIfPresent(Int.self, forKey: .promptTokens),
                  cachedPromptTokens: try container.decodeIfPresent(Int.self, forKey: .cachedPromptTokens),
                  completionTokens: try container.decodeIfPresent(Int.self, forKey: .completionTokens),
                  reasoningTokens: try container.decodeIfPresent(Int.self, forKey: .reasoningTokens),
                  decodeSeconds: try container.decodeIfPresent(Double.self, forKey: .decodeSeconds),
                  prefillSeconds: try container.decodeIfPresent(Double.self, forKey: .prefillSeconds))
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(date, forKey: .date)
        try container.encode(model.modelID, forKey: .model)
        try container.encodeIfPresent(chat, forKey: .chat)
        try container.encode(kind, forKey: .kind)
        if answers != 1 { try container.encode(answers, forKey: .answers) }
        try container.encodeIfPresent(chats, forKey: .chats)
        try container.encodeIfPresent(promptTokens, forKey: .promptTokens)
        try container.encodeIfPresent(cachedPromptTokens, forKey: .cachedPromptTokens)
        try container.encodeIfPresent(completionTokens, forKey: .completionTokens)
        try container.encodeIfPresent(reasoningTokens, forKey: .reasoningTokens)
        try container.encodeIfPresent(decodeSeconds, forKey: .decodeSeconds)
        try container.encodeIfPresent(prefillSeconds, forKey: .prefillSeconds)
    }
}

/// The ranges Settings › Usage offers.
public enum UsageRange: String, Sendable, Hashable, CaseIterable, Identifiable {
    case hours24, days7, days30, days90, all

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .hours24: "24 hours"
        case .days7: "7 days"
        case .days30: "30 days"
        case .days90: "90 days"
        case .all: "All time"
        }
    }

    /// "in the last 30 days", after the total.
    public var phrase: String {
        switch self {
        case .hours24: "in the last 24 hours"
        case .days7: "in the last 7 days"
        case .days30: "in the last 30 days"
        case .days90: "in the last 90 days"
        case .all: "in all"
        }
    }

    var dayCount: Int? {
        switch self {
        case .hours24, .all: nil
        case .days7: 7
        case .days30: 30
        case .days90: 90
        }
    }
}

/// Every token in and out: reused from memory, read fresh, and written
/// (answer and thinking).
public struct UsageTotals: Sendable, Hashable {
    public var reused = 0
    public var readFresh = 0
    public var answer = 0
    public var thinking = 0

    public init() {}

    public var written: Int { answer + thinking }
    public var read: Int { reused + readFresh }
    public var processed: Int { reused + readFresh + written }

    /// The share of prompt tokens reused, 0...1; nil with no prompt.
    public var reusedShare: Double? { read > 0 ? Double(reused) / Double(read) : nil }

    mutating func add(_ row: UsageRecord) {
        reused += row.reused
        readFresh += row.readFresh
        answer += row.answerTokens
        thinking += row.thinking
    }
}

/// One model's line in the list and the By model table.
public struct ModelUsage: Sendable, Hashable, Identifiable {
    public let model: AppModel
    public var answers = 0
    public var totals = UsageTotals()
    /// Its share of every token in the range, 0...1.
    public var share = 0.0
    /// Seconds spent writing, over the answers that timed it.
    var decodeSeconds = 0.0
    var timedTokens = 0
    /// False while none of its rows carried tokens (Apple's model): its
    /// counts show as "—".
    public var reportsTokens = false

    public var id: AppModel { model }
    public var processed: Int { totals.processed }
    public var read: Int { totals.read }
    public var written: Int { totals.written }
    public var reusedShare: Double? { totals.reusedShare }

    /// Average tokens written per second of writing.
    public var writingSpeed: Double? {
        decodeSeconds > 0 && timedTokens > 0 ? Double(timedTokens) / decodeSeconds : nil
    }
}

/// One point of the chart: an hour (24 hours) or a day.
public struct UsageBucket: Sendable, Hashable, Identifiable {
    public let start: Date
    public var byModel: [AppModel: Int] = [:]

    public var id: Date { start }
    public var processed: Int { byModel.values.reduce(0, +) }
}

/// One line of the Day table.
public struct UsageDayRow: Sendable, Hashable, Identifiable {
    public let day: Date
    public var answers = 0
    public var totals = UsageTotals()
    var decodeSeconds = 0.0
    var timedTokens = 0
    public var reportsTokens = false

    public var id: Date { day }
    public var read: Int { totals.read }
    public var written: Int { totals.written }
    public var writingSpeed: Double? {
        decodeSeconds > 0 && timedTokens > 0 ? Double(timedTokens) / decodeSeconds : nil
    }
}

/// What Settings › Usage shows for a range.
public struct UsageReport: Sendable, Hashable {
    public let range: UsageRange
    public var totals = UsageTotals()
    public var answers = 0
    public var chats = 0
    /// Most tokens first; a model without tokens after the others.
    public var models: [ModelUsage] = []
    /// The chart's points, oldest first, every hour or day of the range.
    public var days: [UsageBucket] = []
    /// The Day table: newest first, days with answers or tokens only.
    public var dayRows: [UsageDayRow] = []
    /// Whether any answer or summary is counted in the range.
    public var hasRows = false

    /// Nothing counted in `range`.
    public init(range: UsageRange) {
        self.range = range
    }

    /// The busiest point of the chart.
    public var peak: UsageBucket? {
        days.max { $0.processed < $1.processed }.flatMap { $0.processed > 0 ? $0 : nil }
    }
}

/// Settings › Usage's counts: an append-only file of numbers-only rows
/// (JSON lines) in Application Support/Mference, with totals by range,
/// model and day worked out on read. Rows older than 90 days fold into one
/// total per day, model and kind, so the file stays small. Not part of the
/// SwiftData store (App/CONTRACTS.md).
@MainActor
@Observable
public final class UsageLog {
    /// Older rows fold into daily totals.
    public static let detailedDays = 90

    public static var defaultURL: URL {
        AppStorageLocation.applicationSupport.appending(path: "Usage.jsonl")
    }

    @ObservationIgnored private let url: URL
    /// Read from the file on first use; `revision` tells views it changed.
    @ObservationIgnored private var loaded: [UsageRecord]?
    /// Lines this build cannot read (a retired model, a newer build's
    /// field), kept as they are when the file is rewritten.
    @ObservationIgnored private var unreadable: [Data] = []
    private var revision = 0

    public init(url: URL = UsageLog.defaultURL) {
        self.url = url
    }

    /// The app's log, with rows past `detailedDays` folded at launch.
    public static func live() -> UsageLog {
        let log = UsageLog()
        log.compact()
        return log
    }

    /// A log in memory only, with these rows (previews and snapshots).
    public static func preview(_ rows: [UsageRecord]) -> UsageLog {
        let log = UsageLog(url: URL(filePath: "/dev/null"))
        log.loaded = rows
        log.writes = false
        return log
    }

    @ObservationIgnored private var writes = true

    private var rows: [UsageRecord] {
        _ = revision
        if let loaded { return loaded }
        let read = Self.read(url)
        loaded = read.rows
        unreadable = read.unreadable
        return read.rows
    }

    public var isEmpty: Bool { rows.isEmpty }

    /// Adds one row to the file. A row that cannot be written is dropped:
    /// usage counts never stop a chat.
    public func append(_ row: UsageRecord) {
        var all = rows
        all.append(row)
        loaded = all
        revision += 1
        guard writes, var line = try? Self.encoder.encode(row) else { return }
        line.append(0x0A)
        let manager = FileManager.default
        guard manager.fileExists(atPath: url.path) else {
            try? manager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? line.write(to: url, options: .atomic)
            return
        }
        // A file that cannot be opened is left alone: the row is dropped,
        // never the history.
        guard let handle = try? FileHandle(forUpdating: url) else { return }
        defer { try? handle.close() }
        guard let end = try? handle.seekToEnd() else { return }
        // A write cut short left no newline: start a line of our own.
        if end > 0, (try? handle.seek(toOffset: end - 1)) != nil,
           let last = try? handle.read(upToCount: 1), last != Data([0x0A]) {
            line.insert(0x0A, at: 0)
        }
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: line)
    }

    /// Reset usage: removes every count. Chats are not touched.
    public func reset() {
        loaded = []
        unreadable = []
        revision += 1
        guard writes else { return }
        try? FileManager.default.removeItem(at: url)
    }

    /// Folds rows older than `detailedDays` into one total per day, model
    /// and kind; rewrites the file only when there is something to fold.
    public func compact(now: Date = .now, calendar: Calendar = .current) {
        let today = calendar.startOfDay(for: now)
        guard let cutoff = calendar.date(byAdding: .day, value: -Self.detailedDays, to: today) else { return }
        let all = rows
        guard all.contains(where: { $0.date < cutoff && $0.chat != nil }) else { return }
        struct Key: Hashable { let day: Date; let model: AppModel; let kind: UsageRecord.Kind }
        var folded: [Key: UsageRecord] = [:]
        var chats: [Key: Set<UUID>] = [:]
        var order: [Key] = []
        var kept: [UsageRecord] = []
        for row in all {
            guard row.date < cutoff else { kept.append(row); continue }
            let key = Key(day: calendar.startOfDay(for: row.date), model: row.model, kind: row.kind)
            if folded[key] == nil {
                order.append(key)
                folded[key] = UsageRecord(date: key.day, model: key.model, chat: nil, kind: key.kind, answers: 0, chats: 0)
            }
            folded[key]?.merge(row)
            if let chat = row.chat { chats[key, default: []].insert(chat) }
        }
        let days = order.compactMap { key -> UsageRecord? in
            guard var row = folded[key] else { return nil }
            row.chats = row.kind == .answer ? (row.chats ?? 0) + (chats[key]?.count ?? 0) : nil
            return row
        }
        loaded = days + kept
        revision += 1
        guard writes else { return }
        let data = ((days + kept).compactMap { try? Self.encoder.encode($0) } + unreadable)
            .reduce(into: Data()) { $0.append($1); $0.append(0x0A) }
        try? data.write(to: url, options: .atomic)
    }

    // MARK: Reading

    public func report(_ range: UsageRange, now: Date = .now, calendar: Calendar = .current) -> UsageReport {
        let all = rows
        var report = UsageReport(range: range)
        let buckets = Self.buckets(range, rows: all, now: now, calendar: calendar)
        let start = buckets.first?.start ?? now
        let inRange = all.filter { range == .all || $0.date >= start }
        guard !inRange.isEmpty else { return report }
        report.hasRows = true
        var models: [AppModel: ModelUsage] = [:]
        var days: [Date: UsageDayRow] = [:]
        var chats = Set<UUID>()
        var foldedChats = 0
        var points = Dictionary(uniqueKeysWithValues: buckets.map { ($0.start, $0) })
        let byHour = range == .hours24
        for row in inRange {
            report.totals.add(row)
            var model = models[row.model] ?? ModelUsage(model: row.model)
            model.totals.add(row)
            model.reportsTokens = model.reportsTokens || row.reportsTokens
            let day = calendar.startOfDay(for: row.date)
            var dayRow = days[day] ?? UsageDayRow(day: day)
            dayRow.totals.add(row)
            dayRow.reportsTokens = dayRow.reportsTokens || row.reportsTokens
            if let seconds = row.decodeSeconds, seconds > 0, let written = row.completionTokens {
                model.decodeSeconds += seconds
                model.timedTokens += written
                dayRow.decodeSeconds += seconds
                dayRow.timedTokens += written
            }
            if row.kind == .answer {
                report.answers += row.answers
                model.answers += row.answers
                dayRow.answers += row.answers
                if let chat = row.chat { chats.insert(chat) } else { foldedChats += row.chats ?? 0 }
            }
            models[row.model] = model
            days[day] = dayRow
            let point = byHour ? calendar.dateInterval(of: .hour, for: row.date)?.start ?? row.date : day
            points[point]?.byModel[row.model, default: 0] += row.processed
        }
        report.chats = chats.count + foldedChats
        let total = report.totals.processed
        report.models = models.values.map { model in
            var model = model
            model.share = total > 0 ? Double(model.processed) / Double(total) : 0
            return model
        }.sorted {
            ($0.processed, $0.answers, $1.model.modelID) > ($1.processed, $1.answers, $0.model.modelID)
        }
        report.days = buckets.map { points[$0.start] ?? $0 }
        report.dayRows = days.values.sorted { $0.day > $1.day }
        return report
    }

    /// The chart's empty points for the range, oldest first.
    static func buckets(_ range: UsageRange, rows: [UsageRecord], now: Date, calendar: Calendar) -> [UsageBucket] {
        let today = calendar.startOfDay(for: now)
        switch range {
        case .hours24:
            let hour = calendar.dateInterval(of: .hour, for: now)?.start ?? now
            return (0..<24).reversed().compactMap { calendar.date(byAdding: .hour, value: -$0, to: hour) }
                .map { UsageBucket(start: $0) }
        case .all:
            guard let first = rows.map(\.date).min() else { return [] }
            let start = calendar.startOfDay(for: first)
            let count = (calendar.dateComponents([.day], from: start, to: today).day ?? 0) + 1
            return (0..<max(1, count)).compactMap { calendar.date(byAdding: .day, value: $0, to: start) }
                .map { UsageBucket(start: $0) }
        case .days7, .days30, .days90:
            let count = range.dayCount ?? 1
            return (0..<count).reversed().compactMap { calendar.date(byAdding: .day, value: -$0, to: today) }
                .map { UsageBucket(start: $0) }
        }
    }

    /// The range as CSV, one line per day and model.
    public func csv(_ range: UsageRange, now: Date = .now, calendar: Calendar = .current) -> String {
        let start = Self.buckets(range, rows: rows, now: now, calendar: calendar).first?.start ?? now
        struct Key: Hashable { let day: Date; let model: AppModel }
        var lines: [Key: (answers: Int, totals: UsageTotals, tokens: Bool)] = [:]
        for row in rows where range == .all || row.date >= start {
            let key = Key(day: calendar.startOfDay(for: row.date), model: row.model)
            var line = lines[key] ?? (0, UsageTotals(), false)
            if row.kind == .answer { line.answers += row.answers }
            line.totals.add(row)
            line.tokens = line.tokens || row.reportsTokens
            lines[key] = line
        }
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.timeZone = calendar.timeZone
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd"
        var out = ["day,model,answers,read,reused,read_fresh,answer,thinking,written,processed"]
        for key in lines.keys.sorted(by: { ($0.day, $0.model.modelID) < ($1.day, $1.model.modelID) }) {
            guard let line = lines[key] else { continue }
            let t = line.totals
            let numbers = line.tokens
                ? [t.read, t.reused, t.readFresh, t.answer, t.thinking, t.written, t.processed].map(String.init)
                : Array(repeating: "", count: 7)
            out.append(([formatter.string(from: key.day), key.model.modelID, String(line.answers)] + numbers)
                .joined(separator: ","))
        }
        return out.joined(separator: "\n") + "\n"
    }

    // MARK: File

    private static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }()

    private static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }()

    /// Every row that reads back, and the lines that do not: a damaged
    /// line, or one from a model or build this one does not know.
    static func read(_ url: URL) -> (rows: [UsageRecord], unreadable: [Data]) {
        guard let data = try? Data(contentsOf: url) else { return ([], []) }
        var rows: [UsageRecord] = []
        var unreadable: [Data] = []
        for line in data.split(separator: 0x0A) {
            if let row = try? decoder.decode(UsageRecord.self, from: Data(line)) {
                rows.append(row)
            } else if (try? JSONSerialization.jsonObject(with: Data(line))) != nil {
                // Whole JSON this build cannot read: kept. A cut-short line is dropped.
                unreadable.append(Data(line))
            }
        }
        return (rows, unreadable)
    }
}

extension UsageRecord {
    mutating func merge(_ row: UsageRecord) {
        answers += row.answers
        func sum<T: AdditiveArithmetic>(_ a: T?, _ b: T?) -> T? {
            switch (a, b) {
            case (nil, nil): nil
            case let (a, b): (a ?? .zero) + (b ?? .zero)
            }
        }
        promptTokens = sum(promptTokens, row.promptTokens)
        cachedPromptTokens = sum(cachedPromptTokens, row.cachedPromptTokens)
        completionTokens = sum(completionTokens, row.completionTokens)
        reasoningTokens = sum(reasoningTokens, row.reasoningTokens)
        decodeSeconds = sum(decodeSeconds, row.decodeSeconds)
        prefillSeconds = sum(prefillSeconds, row.prefillSeconds)
        if row.chat == nil, let folded = row.chats { chats = (chats ?? 0) + folded }
    }
}

/// How Settings › Usage writes its numbers.
public enum UsageFormat {
    /// "940", "12.4K", "10.6M"; "—" for a model that reports no tokens.
    public static func tokens(_ value: Int?) -> String {
        guard let value else { return "—" }
        switch value {
        case ..<1_000: return "\(value)"
        case ..<1_000_000: return short(Double(value) / 1_000) + "K"
        default: return short(Double(value) / 1_000_000) + "M"
        }
    }

    /// "74%"; "—" when nothing was read.
    public static func percent(_ share: Double?) -> String {
        guard let share else { return "—" }
        return "\(Int((share * 100).rounded()))%"
    }

    /// "48 tok/s"; "—" when not timed.
    public static func speed(_ value: Double?) -> String {
        guard let value else { return "—" }
        return "\(Int(value.rounded())) tok/s"
    }

    private static func short(_ value: Double) -> String {
        value >= 100 ? String(Int(value.rounded())) : String(format: "%.1f", value).replacingOccurrences(of: ".0", with: "")
    }
}
