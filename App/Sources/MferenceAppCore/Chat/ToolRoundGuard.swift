import Foundation

/// Ends a tool session that has stopped making progress. There is no fixed
/// number of tool rounds: the model searches and reads for as long as each
/// round brings something new, and the person can end it with Answer now or
/// Stop. Tool use ends here only for a runaway: the same call made again
/// and again past the last reminder, or several rounds in a row that found
/// nothing it did not have (no new source, page, file search or result).
/// A tool that knows better says so itself (`ToolOutcome.madeProgress`).
///
/// The repeat guard (spec 3.1) follows the chain of identical calls in a
/// row (same tool, same arguments in any key order): at 3, 5 and 8 the
/// model gets a reminder after the results. A reminder only advises; it
/// never refuses a call.
struct ToolRoundGuard {
    /// Identical calls in a row at which the model is reminded.
    static let reminderCounts = [3, 5, 8]
    /// Rounds in a row that bring nothing new before tool use ends.
    static let maxIdleRounds = 3
    /// Tools whose result text itself is what they bring (they report no
    /// steps or sources): the calendar lookup and the change tools. Other
    /// tools' plain results (a web refusal such as "You already searched")
    /// are never progress.
    static let resultProgressTools: Set<String> = ["find_events", "create_event", "edit_event", "delete_event",
                                                    "add_reminder", "create_note", "draft_mail"]

    private struct Call: Hashable {
        let name: String
        let arguments: ToolJSON
    }

    /// Tools whose calls are bookkeeping, not lookups: never a repeat.
    private let skipped: Set<String>
    private var lastCall: Call?
    /// Identical calls in a row, the latest included.
    private(set) var repeatChain = 0
    private var sources: Set<URL> = []
    private var pages: Set<URL> = []
    private var fileSearches: Set<String> = []
    /// Results of tools with no steps or sources (calendar lookups,
    /// changes): a result not seen before in this answer is progress.
    private var plainResults: Set<String> = []
    private(set) var idleRounds = 0
    private var roundBroughtSomethingNew = false

    /// Sources and pages the answer already has (Answer from what it read
    /// carries them), so finding them again is nothing new.
    init(steps: [ChatStep] = [], citations: [ChatCitation] = [], skipping skipped: Set<String> = []) {
        self.skipped = skipped
        sources = Set(citations.map(\.url))
        pages = Set(steps.compactMap { $0.kind == .readPage ? $0.url : nil })
    }

    /// Counts a call that runs. Returns the chain's length when this call
    /// makes it 3, 5 or 8 identical calls in a row (time for a reminder).
    mutating func record(_ call: ToolCall) -> Int? {
        guard !skipped.contains(call.name) else { return nil }
        let key = Call(name: call.name, arguments: call.arguments)
        repeatChain = key == lastCall ? repeatChain + 1 : 1
        lastCall = key
        return Self.reminderCounts.contains(repeatChain) ? repeatChain : nil
    }

    /// The person wrote again (Steer): the chain starts over.
    mutating func resetRepeats() {
        lastCall = nil
        repeatChain = 0
    }

    /// The reminder after `count` identical calls of `tool`.
    static func reminder(tool: String, count: Int) -> String {
        "(You have called \(tool) with the same arguments \(count) times in a row, and it gives the same "
            + "result each time. Use what it returned, try other arguments or another tool, or write the answer.)"
    }

    /// Notes whether a call's result moved the answer on: what the tool said
    /// about it, else whether it brought something new.
    /// `tool`: the call's tool, for `resultProgressTools`.
    mutating func record(_ outcome: ToolOutcome, tool: String? = nil) {
        let new = broughtNew(outcome, tool: tool)
        if outcome.madeProgress ?? new { roundBroughtSomethingNew = true }
    }

    /// A source or page not seen before in this answer, files found for a
    /// new search, or a new result from a calendar or change tool
    /// (`resultProgressTools`; a failure has a step).
    private mutating func broughtNew(_ outcome: ToolOutcome, tool: String?) -> Bool {
        var new = false
        if let tool, Self.resultProgressTools.contains(tool), outcome.steps.isEmpty, outcome.citations.isEmpty,
           broughtNew(plain: outcome.content) {
            new = true
        }
        for citation in outcome.citations where sources.insert(citation.url).inserted { new = true }
        for step in outcome.steps {
            switch step.kind {
            case .readPage:
                if let url = step.url, pages.insert(url).inserted { new = true }
            case .searchFiles:
                if (step.resultCount ?? 0) > 0, fileSearches.insert(step.query ?? "").inserted { new = true }
            case .search, .failed, .elapsed:
                break
            }
        }
        return new
    }

    /// A result with no steps or sources: a lookup that lists items with ids
    /// (`find_events`) is new when one of them is; one that found nothing is
    /// never new, whatever range it asked about; anything else (a change
    /// made) is new when its text is.
    private mutating func broughtNew(plain content: String) -> Bool {
        let items = content.split(separator: "\n").filter { $0.contains("(id: ") }.map(String.init)
        if !items.isEmpty {
            var new = false
            for item in items where plainResults.insert(item).inserted { new = true }
            return new
        }
        if content.hasPrefix("No events") { return false }
        return plainResults.insert(content).inserted
    }

    /// Ends a round of calls.
    mutating func endRound() {
        idleRounds = roundBroughtSomethingNew ? 0 : idleRounds + 1
        roundBroughtSomethingNew = false
    }

    /// The session is a runaway: tool use ends and the model answers.
    var shouldEndToolUse: Bool {
        repeatChain > (Self.reminderCounts.last ?? 0) || idleRounds >= Self.maxIdleRounds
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
        case .gemma4_12b, .swiftQwen4, .quick, .deep, .bonsai27b, .qwen4, .minicpm5_15b: 32_768
        case .inkling2Mini, .minicpm5, .minicpm5_1b, .maple: 16_384
        case .apple: 4_096
        }
        return listed > 0 ? min(listed, runtime) : runtime
    }

    /// Characters of the request's turns that fit `model`'s context with
    /// room for the answer, at about 3.5 characters a token (English text
    /// runs near 4; page excerpts with numbers and markup lower). Text that
    /// packs denser still is caught by the engine's too-large error, after
    /// which the results are shortened further.
    public static func characters(for model: AppModel, listed: Int, maximumCompletionTokens: Int) -> Int {
        let tokens = contextTokens(for: model, listed: listed) - maximumCompletionTokens
        return max(4_000, tokens * 7 / 2)
    }

    /// What a shortened result ends with.
    static let shortenedNote = "\n[Shortened to fit: an earlier tool result.]"
    /// What stands in for a result left out to fit.
    public static let droppedNote = "[Left out to fit: an earlier result of this answer.]"

    /// Characters a turn adds to the request: its text, its thinking (the
    /// chat templates replay the thinking of this answer's turns) and its
    /// calls' arguments.
    public static func size(of turn: ChatTurn) -> Int {
        (turn.content?.count ?? 0) + (turn.reasoning?.count ?? 0)
            + turn.toolCalls.reduce(0) { $0 + $1.name.count + $1.argumentsJSON.count }
    }

    /// `turns` made to hold at most `budget` characters by trimming tool
    /// results, least needed first, stopping as soon as it fits (`shrink`
    /// divides the share of this answer's tool session, the turns after the
    /// last user turn):
    /// 0. earlier answers' results (kept in the chat as they were sent),
    ///    oldest first, cut to their start as below;
    /// 1. the thinking of earlier tool-call turns;
    /// 2. earlier rounds' results, oldest first, cut to their start (a result
    ///    list or a page's first lines), to `lengths[0]` then `lengths[1]`
    ///    characters, then left out;
    /// 3. the thinking of the last tool-call turn, then the newest round's
    ///    results, cut the same way.
    /// The rest of the chat is left as it is. Only the request changes;
    /// stored results stay whole.
    public static func fit(_ turns: [ChatTurn], characters budget: Int, shrink: Int = 1,
                           lengths: [Int] = [1_500, 400]) -> [ChatTurn] {
        var turns = turns
        let lastUser = turns.lastIndex { $0.role == .user } ?? -1
        // `shrink` (after a request the context could not take) divides
        // only the session's share: the chat around it stays as it is.
        let outside = turns.prefix(lastUser + 1).reduce(0) { $0 + size(of: $1) }
        let budget = outside + max(0, budget - outside) / max(1, shrink)
        var total = turns.reduce(0) { $0 + size(of: $1) }
        guard total > budget else { return turns }
        let session = turns.indices.filter { $0 > lastUser }
        let lastCaller = session.last { turns[$0].role == .assistant && !turns[$0].toolCalls.isEmpty } ?? lastUser
        let callers = session.filter { turns[$0].role == .assistant && !turns[$0].toolCalls.isEmpty }
        let results = session.filter { turns[$0].role == .tool }
        let earlier = results.filter { $0 < lastCaller }
        let newest = results.filter { $0 > lastCaller }

        func set(_ index: Int, content: String?, reasoning: String?) {
            let before = size(of: turns[index])
            turns[index].content = content
            turns[index].reasoning = reasoning
            total += size(of: turns[index]) - before
        }
        func dropThinking(_ indices: [Int]) {
            for index in indices where total > budget && turns[index].reasoning != nil {
                set(index, content: turns[index].content, reasoning: nil)
            }
        }
        func trim(_ indices: [Int]) {
            for length in lengths {
                for index in indices where total > budget {
                    guard let content = turns[index].content else { continue }
                    let short = shortened(content, to: length)
                    if short.count < content.count { set(index, content: short, reasoning: turns[index].reasoning) }
                }
            }
        }
        trim(turns.indices.filter { $0 <= lastUser && turns[$0].role == .tool })
        dropThinking(callers.filter { $0 != lastCaller })
        trim(earlier)
        for index in earlier where total > budget && (turns[index].content?.count ?? 0) > droppedNote.count {
            set(index, content: droppedNote, reasoning: nil)
        }
        dropThinking([lastCaller].filter { callers.contains($0) })
        trim(newest)
        return turns
    }

    /// Move a cut out of a marker, even if it would keep just "<" or "<<".
    static func boundary(in text: String, at position: String.Index) -> String.Index {
        let left = text.index(position, offsetBy: -80, limitedBy: text.startIndex) ?? text.startIndex
        let right = text.index(position, offsetBy: 2, limitedBy: text.endIndex) ?? text.endIndex
        guard let marker = text[left..<right].range(of: "<<<", options: .backwards),
              marker.lowerBound < position, !text[marker.lowerBound..<position].contains(">>>") else { return position }
        return marker.lowerBound
    }

    /// Only the toolbox can create a marker. File names, page text and
    /// excerpts are escaped before the tool returns.
    static func openFence(in prefix: Substring) -> (start: String, end: String, offset: String.Index)? {
        guard let marker = prefix.range(of: "<<<", options: .backwards),
              let close = prefix[marker.upperBound...].range(of: ">>>") else { return nil }
        let tag = prefix[marker.upperBound..<close.lowerBound]
        guard tag == "FILE CONTENT" || tag.wholeMatch(of: /WEB CONTENT [0-9a-zA-Z]+/) != nil else { return nil }
        return ("<<<\(tag)>>>", "<<<END \(tag)>>>", marker.lowerBound)
    }

    public static func shortened(_ content: String, to length: Int) -> String {
        guard content.count > length + shortenedNote.count else { return content }
        let edge = boundary(in: content, at: content.index(content.startIndex, offsetBy: max(0, length)))
        let head = content[..<edge]
        let closing = openFence(in: head).map { "\n" + $0.end } ?? ""
        return String(head) + closing + shortenedNote
    }
}
