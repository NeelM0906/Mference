import Foundation

/// One answer's numbers for the metrics row under the composer (spec 5.4),
/// summed over the model requests it made. Counts are the engine's own; a
/// field the app path does not carry yet is nil, never estimated.
public struct AnswerStats: Sendable, Hashable, Codable {
    /// Model requests the answer made (the "steps" of the Detailed row).
    public var requests = 0
    /// Tool calls that ran (not those answered "Not run").
    public var toolCalls = 0
    public var promptTokens = 0
    public var completionTokens = 0
    /// Prompt tokens the engine reused from its cached prefix; nil while no
    /// request reported it (Apple's model, the native backend).
    public var cachedPromptTokens: Int?
    /// Completion tokens spent thinking, when the engine reported it
    /// (Settings › Usage's Thinking).
    public var reasoningTokens: Int?
    /// Engine-measured prompt reading and writing time, summed over the
    /// requests that reported it.
    public var prefillSeconds: Double?
    public var decodeSeconds: Double?
    /// Draft tokens proposed and accepted (models with MTP draft decoding);
    /// nil for the others.
    public var draftTokensProposed: Int?
    public var draftTokensAccepted: Int?
    public var draftDisablesReuse: Bool?
    /// From the answer's start to its first streamed token (thinking, text
    /// or a tool call), as the person waits for it: a summary written first
    /// is part of the wait.
    public var timeToFirstToken: Duration?
    /// Wall time spent in model requests and in tool calls.
    public var modelTime: Duration = .zero
    public var toolTime: Duration = .zero

    public init() {}

    /// Output tokens per second of decoding, when the engine timed it.
    public var decodeTokensPerSecond: Double? {
        guard let decodeSeconds, decodeSeconds > 0, completionTokens > 0 else { return nil }
        return Double(completionTokens) / decodeSeconds
    }

    /// Prompt tokens read per second (those not reused from the cache),
    /// when the engine timed it.
    public var prefillTokensPerSecond: Double? {
        guard let prefillSeconds, prefillSeconds > 0 else { return nil }
        let read = promptTokens - (cachedPromptTokens ?? 0)
        return read > 0 ? Double(read) / prefillSeconds : nil
    }

    /// The share of prompt tokens reused from the cache, 0...1; nil while
    /// the engine path does not report reuse.
    public var cacheReuse: Double? {
        guard let cachedPromptTokens, promptTokens > 0 else { return nil }
        return min(1, Double(cachedPromptTokens) / Double(promptTokens))
    }

    /// Adds one finished model request: its summary, its wall time and how
    /// long its first token took.
    mutating func add(_ summary: GenerationSummary, elapsed: Duration, firstToken: Duration?) {
        requests += 1
        promptTokens += summary.promptTokens
        completionTokens += summary.completionTokens
        prefillSeconds = Self.sum(prefillSeconds, summary.prefillSeconds)
        decodeSeconds = Self.sum(decodeSeconds, summary.decodeSeconds)
        cachedPromptTokens = Self.sum(cachedPromptTokens, summary.cachedPromptTokens)
        reasoningTokens = Self.sum(reasoningTokens, summary.reasoningTokens)
        draftDisablesReuse = summary.draftDisablesReuse
        draftTokensProposed = Self.sum(draftTokensProposed, summary.draftTokensProposed)
        draftTokensAccepted = Self.sum(draftTokensAccepted, summary.draftTokensAccepted)
        modelTime += elapsed
        if timeToFirstToken == nil { timeToFirstToken = firstToken }
    }

    /// Adds another answer's numbers (a chat's total).
    mutating func add(_ other: AnswerStats) {
        requests += other.requests
        toolCalls += other.toolCalls
        promptTokens += other.promptTokens
        completionTokens += other.completionTokens
        cachedPromptTokens = Self.sum(cachedPromptTokens, other.cachedPromptTokens)
        reasoningTokens = Self.sum(reasoningTokens, other.reasoningTokens)
        prefillSeconds = Self.sum(prefillSeconds, other.prefillSeconds)
        decodeSeconds = Self.sum(decodeSeconds, other.decodeSeconds)
        draftTokensProposed = Self.sum(draftTokensProposed, other.draftTokensProposed)
        draftTokensAccepted = Self.sum(draftTokensAccepted, other.draftTokensAccepted)
        modelTime += other.modelTime
        toolTime += other.toolTime
    }

    private static func sum<T: AdditiveArithmetic>(_ a: T?, _ b: T?) -> T? {
        switch (a, b) {
        case (nil, nil): nil
        case (let a?, nil): a
        case (nil, let b?): b
        case (let a?, let b?): a + b
        }
    }
}

/// A chat's numbers: each finished answer, and the one being written. The
/// metrics row reads it (`ChatViewModel.chatStats`). It is saved with the
/// chat's record, so the row keeps them after a relaunch.
public struct ChatStats: Sendable, Hashable, Codable {
    /// Finished answers, oldest first (stopped and failed ones included),
    /// since the chat was opened in this run of the app; after a relaunch
    /// the last answer from before it comes first.
    public private(set) var answers: [AnswerStats] = []
    /// The answer being written, while one is.
    public private(set) var current: AnswerStats?
    /// Answers from before the saved last one, folded into one sum when the
    /// numbers were saved, so a long chat's record stays small.
    private var earlier = Earlier()

    struct Earlier: Sendable, Hashable, Codable {
        var count = 0
        var total = AnswerStats()
        /// Their times to first token, summed, and how many had one.
        var firstTokenTotal: Duration = .zero
        var firstTokenCount = 0
    }

    public init() {}

    /// The answer being written, else the last one.
    public var last: AnswerStats? { current ?? answers.last }

    /// Answers counted, the one being written included.
    public var turns: Int { earlier.count + answers.count + (current == nil ? 0 : 1) }

    /// Every answer's numbers summed, the one being written included.
    public var total: AnswerStats {
        var total = earlier.total
        for answer in answers { total.add(answer) }
        if let current { total.add(current) }
        return total
    }

    /// The mean time to first token over the answers that have one.
    public var averageTimeToFirstToken: Duration? {
        let times = (answers + [current].compactMap { $0 }).compactMap(\.timeToFirstToken)
        let count = earlier.firstTokenCount + times.count
        guard count > 0 else { return nil }
        return (times.reduce(earlier.firstTokenTotal, +)) / count
    }

    mutating func update(current stats: AnswerStats) {
        current = stats
    }

    /// The answer being written is over; it counts if it made a request.
    mutating func finishCurrent() {
        if let current, current.requests > 0 { answers.append(current) }
        current = nil
    }

    // MARK: Saving

    private enum CodingKeys: String, CodingKey { case last, earlier }

    /// The finished answers: the last whole, the earlier ones as one sum.
    /// The answer being written is not saved.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        var earlier = self.earlier
        for answer in answers.dropLast() {
            earlier.count += 1
            earlier.total.add(answer)
            if let time = answer.timeToFirstToken {
                earlier.firstTokenTotal += time
                earlier.firstTokenCount += 1
            }
        }
        try container.encodeIfPresent(answers.last, forKey: .last)
        try container.encode(earlier, forKey: .earlier)
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        answers = try container.decodeIfPresent(AnswerStats.self, forKey: .last).map { [$0] } ?? []
        earlier = try container.decodeIfPresent(Earlier.self, forKey: .earlier) ?? Earlier()
    }
}
