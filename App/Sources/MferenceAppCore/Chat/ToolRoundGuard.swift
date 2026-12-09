import Foundation

/// Ends a tool session that has stopped making progress. There is no fixed
/// number of tool rounds: the model searches and reads for as long as each
/// round brings something new, and the person can end it with Answer now or
/// Stop. Tool use ends here only for a runaway: the same call made again and
/// again, or several rounds in a row that found nothing it did not have.
struct ToolRoundGuard {
    /// Calls that repeat an earlier call of the answer (same tool, same
    /// arguments) before tool use ends.
    static let maxRepeatedCalls = 3
    /// Rounds in a row that bring nothing new before tool use ends.
    static let maxIdleRounds = 3

    private struct Call: Hashable {
        let name: String
        let arguments: ToolJSON
    }

    private var calls: Set<Call> = []
    private var sources: Set<URL> = []
    private var pages: Set<URL> = []
    private var fileSearches: Set<String> = []
    private(set) var repeatedCalls = 0
    private(set) var idleRounds = 0
    private var roundBroughtSomethingNew = false

    /// Sources and pages the answer already has (Answer from what it read
    /// carries them), so finding them again is nothing new.
    init(steps: [ChatStep] = [], citations: [ChatCitation] = []) {
        sources = Set(citations.map(\.url))
        pages = Set(steps.compactMap { $0.kind == .readPage ? $0.url : nil })
    }

    /// Counts a call that repeats an earlier one of this answer.
    mutating func record(_ call: ToolCall) {
        if !calls.insert(Call(name: call.name, arguments: call.arguments)).inserted { repeatedCalls += 1 }
    }

    /// Notes what a call's result brought: a source or page not seen before
    /// in this answer, or files found for a new search.
    mutating func record(_ outcome: ToolOutcome) {
        for citation in outcome.citations where sources.insert(citation.url).inserted {
            roundBroughtSomethingNew = true
        }
        for step in outcome.steps {
            switch step.kind {
            case .readPage:
                if let url = step.url, pages.insert(url).inserted { roundBroughtSomethingNew = true }
            case .searchFiles:
                if (step.resultCount ?? 0) > 0, fileSearches.insert(step.query ?? "").inserted {
                    roundBroughtSomethingNew = true
                }
            case .search, .failed, .elapsed:
                break
            }
        }
    }

    /// Ends a round of calls.
    mutating func endRound() {
        idleRounds = roundBroughtSomethingNew ? 0 : idleRounds + 1
        roundBroughtSomethingNew = false
    }

    /// The session is a runaway: tool use ends and the model answers.
    var shouldEndToolUse: Bool {
        repeatedCalls >= Self.maxRepeatedCalls || idleRounds >= Self.maxIdleRounds
    }
}

/// How much of an answer's tool results a request holds. Every round sends
/// the results gathered so far, so a long session would outgrow the model's
/// context; the oldest results are shortened first, and the newest stay
/// whole as long as they fit.
public enum ToolResultBudget {
    /// The context the engine runs `model` with, in tokens: llama.cpp models
    /// at 32,768 and Mference's own engine at 16,384 (the engine's load
    /// defaults), never more than the model's own `listed` context.
    public static func contextTokens(for model: AppModel, listed: Int) -> Int {
        let runtime = switch model {
        case .quick, .deep, .bonsai27b, .qwen4, .minicpm5_15b: 32_768
        case .inkling2Mini, .minicpm5, .minicpm5_1b, .maple: 16_384
        case .apple: 4_096
        }
        return listed > 0 ? min(listed, runtime) : runtime
    }

    /// Characters of the request's turns that fit `model`'s context with
    /// room for the answer, at about 2.5 characters a token (web text runs
    /// near 4; page excerpts with numbers and markup lower).
    public static func characters(for model: AppModel, listed: Int, maximumCompletionTokens: Int) -> Int {
        let tokens = contextTokens(for: model, listed: listed) - maximumCompletionTokens
        return max(4_000, tokens * 5 / 2)
    }

    /// What a shortened result ends with.
    static let shortenedNote = "\n[Shortened to fit: an earlier result of this answer.]"

    /// `turns` with this answer's tool results (the tool turns after the
    /// last user turn) shortened, oldest first, until all the turns hold at
    /// most `budget` characters. Each is cut to its start (a result list or
    /// a page's first lines), first to `lengths[0]` characters, then, while
    /// still too long, to the next length. A web result keeps its closing
    /// marker. Only the request changes; stored results stay whole.
    public static func fit(_ turns: [ChatTurn], characters budget: Int,
                           lengths: [Int] = [1_500, 400]) -> [ChatTurn] {
        var turns = turns
        let lastUser = turns.lastIndex { $0.role == .user } ?? -1
        let results = turns.indices.filter { $0 > lastUser && turns[$0].role == .tool }
        var total = turns.reduce(0) { $0 + ($1.content?.count ?? 0) }
        for length in lengths {
            for index in results where total > budget {
                guard let content = turns[index].content else { continue }
                let short = shortened(content, to: length)
                guard short.count < content.count else { continue }
                total -= content.count - short.count
                turns[index].content = short
            }
        }
        return turns
    }

    static func shortened(_ content: String, to length: Int) -> String {
        guard content.count > length + shortenedNote.count else { return content }
        var head = String(content.prefix(length))
        // A web result's closing marker stays, so the data stays fenced.
        if let range = content.range(of: #"<<<END WEB CONTENT [0-9a-zA-Z]+>>>\s*$"#, options: .regularExpression),
           !head.contains(content[range]) {
            head += shortenedNote + "\n" + content[range].trimmingCharacters(in: .whitespacesAndNewlines)
            return head
        }
        return head + shortenedNote
    }
}
