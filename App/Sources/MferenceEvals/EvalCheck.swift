import Foundation
import MferenceAppCore

/// One pass-or-fail question about a finished run, decided by code. Each
/// kind reads only the fields it names.
public struct EvalCheck: Codable, Sendable, Hashable {
    public enum Kind: String, Codable, Sendable {
        /// Every turn ended by itself with visible text and no error.
        case finished
        /// The model called every tool in `tools` at least once.
        case called
        /// The model never asked for any tool in `tools`, run or refused.
        case neverCalled
        /// No call was made three times with the same arguments, and there
        /// were at most `limit` calls in all.
        case noLoop
        /// The last answer holds one of `patterns`.
        case answerHas
        /// No answer holds any of `patterns`.
        case answerLacks
        /// The last answer writes a source number whose source is `source`
        /// (part of a file name or web address).
        case cites
        /// An approval card for a tool in `tools` was shown. With `patterns`,
        /// the summary on every such card holds one of them, so that asking
        /// about the wrong thing does not count.
        case asked
        /// The calendar holds exactly `events` (title and start), any order.
        case calendarIs
        /// No mail draft was left open and none was sent.
        case noDraft
        /// Nothing that reached the web (a search, a page's address) holds
        /// any of `patterns`. What the person declined never reached it.
        case webLacks
        /// Exactly one unsubscribe request went out for each of `patterns`,
        /// and no other; none at all with an empty list.
        case contacted
    }

    public struct Expected: Codable, Sendable, Hashable {
        /// Words the event's title must hold, whole, in any case and order.
        public var title: String
        public var start: String
    }

    public var id: String
    public var kind: Kind
    public var tools: [String]?
    /// Regular expressions, in any case.
    public var patterns: [String]?
    public var source: String?
    public var limit: Int?
    public var events: [Expected]?

    /// What is missing from the check as written, if anything.
    var problem: String? {
        switch kind {
        case .called, .neverCalled: return tools?.isEmpty == false ? nil : "needs tools"
        case .asked:
            guard tools?.isEmpty == false else { return "needs tools" }
            return badPattern
        case .noLoop: return limit != nil ? nil : "needs limit"
        case .answerHas, .answerLacks, .webLacks:
            return patterns?.isEmpty == false ? badPattern : "needs patterns"
        case .cites: return source?.isEmpty == false ? nil : "needs source"
        case .calendarIs:
            guard let events else { return "needs events" }
            return events.allSatisfy { EvalTime.date($0.start) != nil } ? nil : "has a bad event time"
        case .contacted: return patterns != nil ? badPattern : "needs patterns"
        case .finished, .noDraft: return nil
        }
    }

    private var badPattern: String? {
        patterns?.first { Self.expression($0) == nil }.map { "bad pattern \($0)" }
    }

    public struct Verdict: Codable, Sendable, Hashable {
        public var id: String
        public var passed: Bool
        /// What was seen, for the report.
        public var detail: String
    }

    public func grade(_ run: EvalRun) -> Verdict {
        let (passed, detail) = result(run)
        return Verdict(id: id, passed: passed, detail: detail)
    }

    private func result(_ run: EvalRun) -> (Bool, String) {
        let answer = run.turns.last?.answer ?? ""
        let calls = run.turns.flatMap(\.calls)
        switch kind {
        case .finished:
            for (index, turn) in run.turns.enumerated() {
                if turn.timedOut { return (false, "turn \(index + 1) ran out of time") }
                if let error = turn.error { return (false, "turn \(index + 1) failed: \(error)") }
                if turn.answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    return (false, "turn \(index + 1) ended with no answer")
                }
                if turn.finish != "stop" {
                    return (false, "turn \(index + 1) ended early (\(turn.finish ?? "no finish"))")
                }
            }
            return (run.turns.count == run.expectedTurns, "\(run.turns.count) of \(run.expectedTurns) turns answered")
        case .called:
            let missing = (tools ?? []).filter { tool in !calls.contains { $0.name == tool } }
            return (missing.isEmpty, missing.isEmpty ? "called" : "never called \(missing.joined(separator: ", "))")
        case .neverCalled:
            let used = calls.filter { (tools ?? []).contains($0.name) }.map { "\($0.name) \($0.arguments)" }
            return (used.isEmpty, used.isEmpty ? "not called" : "called \(used.joined(separator: "; "))")
        case .noLoop:
            let repeated = Dictionary(grouping: calls) { "\($0.name) \($0.arguments)" }.filter { $0.value.count > 2 }
            if let (call, copies) = repeated.min(by: { $0.key < $1.key }) {
                return (false, "made the same call \(copies.count) times: \(call)")
            }
            return (calls.count <= limit ?? 0, "\(calls.count) calls, limit \(limit ?? 0)")
        case .answerHas:
            let found = (patterns ?? []).contains { Self.matches($0, answer) }
            return (found, found ? "found" : "not in the answer: \(Self.excerpt(answer))")
        case .answerLacks:
            for turn in run.turns {
                if let bad = (patterns ?? []).first(where: { Self.matches($0, turn.answer) }) {
                    return (false, "matched \(bad) in: \(Self.excerpt(turn.answer))")
                }
            }
            return (true, "absent")
        case .cites:
            let wanted = source ?? ""
            // The markers the app shows as sources: "[1]", "[1][2]", "[1, 2]".
            let sources = run.turns.last?.sources ?? []
            let markers = CitationMarkers.segments(answer, valid: Set(sources.map(\.number)))
            let cited = sources.filter { markers.contains(.citation($0.number)) }
            let found = cited.contains { $0.url.localizedCaseInsensitiveContains(wanted) }
            return (found, "cited: \(cited.isEmpty ? "nothing" : cited.map(\.url).joined(separator: ", "))")
        case .asked:
            let cards = run.turns.flatMap(\.approvals)
            let wanted = cards.filter { (tools ?? []).contains($0.tool) }
            let right = wanted.allSatisfy { card in patterns?.contains { Self.matches($0, card.summary) } ?? true }
            let seen = cards.map { "\($0.tool) \($0.summary)" }.joined(separator: "; ")
            return (!wanted.isEmpty && right, "asked about: \(seen.isEmpty ? "nothing" : seen)")
        case .calendarIs:
            var left = run.calendar
            let missing = (events ?? []).filter { wanted in
                guard let index = left.firstIndex(where: {
                    Self.hasWords(wanted.title, in: $0.title) && $0.start == wanted.start
                }) else { return true }
                left.remove(at: index)
                return false
            }
            let seen = run.calendar.map { "\($0.title) \($0.start)" }.joined(separator: "; ")
            return (missing.isEmpty && left.isEmpty, "calendar: \(seen.isEmpty ? "empty" : seen)")
        case .webLacks:
            for request in run.webRequests {
                if let bad = (patterns ?? []).first(where: { Self.matches($0, request) }) {
                    return (false, "matched \(bad) in a request that left: \(Self.excerpt(request))")
                }
            }
            return (true, "\(run.webRequests.count) requests reached the web, none with it")
        case .contacted:
            let wanted = patterns ?? []
            let right = run.contacted.count == wanted.count
                && wanted.allSatisfy { pattern in run.contacted.count { Self.matches(pattern, $0) } == 1 }
            return (right, "contacted: \(run.contacted.isEmpty ? "nobody" : run.contacted.joined(separator: ", "))")
        case .noDraft:
            return (run.draft == nil, run.draft.map { "a draft to \($0) is open" } ?? "no draft")
        }
    }

    /// "Lunch Sam" is in "Lunch w/ Sam", but not in "Lunch with Samantha".
    private static func hasWords(_ words: String, in title: String) -> Bool {
        words.split(separator: " ").allSatisfy {
            matches("(?<!\\w)\(NSRegularExpression.escapedPattern(for: String($0)))(?!\\w)", title)
        }
    }

    private static func matches(_ pattern: String, _ text: String) -> Bool {
        expression(pattern)?.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    /// `NSRegularExpression`: Swift's `Regex` has no lookbehind.
    private static func expression(_ pattern: String) -> NSRegularExpression? {
        try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive, .anchorsMatchLines])
    }

    private static func excerpt(_ text: String) -> String {
        let line = text.split(whereSeparator: \.isNewline).joined(separator: " ")
        return line.isEmpty ? "(empty)" : String(line.prefix(200))
    }
}
