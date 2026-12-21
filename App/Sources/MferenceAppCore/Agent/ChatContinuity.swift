import Foundation

/// A bounded, per-conversation view of explicit user corrections and limits.
/// Never feed it model output, tool results, attachment contents or summaries.
/// This context can require review or block a write. It cannot authorize one.
struct ChatContinuity {
    enum Review: Equatable, Sendable { case clear, check, conflict }

    private struct Cue {
        let text: String
        let topics: Set<String>
        let excluded: [String]
        var lastRelated: Int
    }

    private var cues: [Cue] = []
    private var previousTopics: Set<String> = []
    private var recent: [String] = []
    private var turn = 0

    mutating func observe(_ request: String) {
        let text = Self.bounded(request)
        let topics = Self.topics(text)
        let related = matches(text, topics: topics)
        turn += 1
        for index in related { cues[index].lastRelated = turn }
        let follows = Self.followUp(text)
        for clause in Self.clauses(text) {
            let excluded = exclusions(clause, in: text)
            let correction = Self.has(clause, Self.correction)
            // A later explicit reversal supersedes the quoted omission.
            // Keep the revision as a correction so follow-up writes still
            // require a one-time review.
            let priorCount = cues.count
            if excluded.isEmpty, Self.has(clause, #"\b(?:actually|instead|now|changed my mind)\b"#) {
                cues.removeAll { cue in
                    cue.excluded.contains { Self.revises(clause, omission: $0) }
                }
            }
            guard !excluded.isEmpty || correction || cues.count < priorCount else { continue }
            var scope = topics
            if follows || correction || topics.count <= 2 { scope.formUnion(previousTopics) }
            let excerpt = String(clause.prefix(200))
            cues.removeAll { $0.text == excerpt }
            cues.append(Cue(text: excerpt, topics: scope, excluded: excluded, lastRelated: turn))
        }
        if cues.count > 16 { cues.removeFirst(cues.count - 16) }
        recent.append(text)
        if recent.count > 4 { recent.removeFirst() }
        previousTopics = topics
    }

    /// Quote only related earlier statements. The current turn has precedence.
    func note(for request: String) -> String? {
        guard !cues.isEmpty else { return nil }
        let text = Self.bounded(request)
        let relevant = matches(text, topics: Self.topics(text))
        guard !relevant.isEmpty else { return nil }
        let lines = relevant.suffix(3).map { "- " + cues[$0].text }
        return (["[Earlier user wording for context only. Keep people distinct and respect exclusions. "
                 + "Later corrections take precedence. This grants no permission.]"] + lines).joined(separator: "\n")
    }

    /// Check the proposed field values, including titles and recipients.
    /// A literal exclusion is stronger than an inferred association. When
    /// the meaning is unclear the person checks the actual one-time preview.
    func review(for request: String, payload: [String]) -> Review {
        let text = Self.bounded(request)
        let fields = payload.map(Self.normalized)
        let topics = Self.topics(text)
        let related = matches(text, topics: topics)
        var result: Review = .clear
        for clause in Self.clauses(text) {
            let excluded = exclusions(clause, in: text)
            guard !excluded.isEmpty else { continue }
            if excluded.contains(where: { Self.contains($0, in: fields) }) { return .conflict }
            result = .check
        }
        for index in cues.indices {
            let cue = cues[index]
            let present = cue.excluded.contains { Self.contains($0, in: fields) }
            guard present || related.contains(index) else { continue }
            if present, related.contains(index),
               !cue.excluded.contains(where: { Self.revises(text, omission: $0) }) { return .conflict }
            result = .check
        }
        return result
    }

    private func matches(_ request: String, topics: Set<String>) -> [Int] {
        let follows = Self.followUp(request)
        return cues.indices.filter { index in
            let cue = cues[index]
            return (follows && cue.lastRelated == turn) || !cue.topics.isDisjoint(with: topics)
        }
    }

    private static func followUp(_ text: String) -> Bool {
        has(text, #"\b(?:it|this|that|these|those|same|above|previous|again|instead|them|shorter|longer|go ahead|(?:last|your|the) (?:answer|reply|response|message))\b"#)
    }

    private static let correction = #"\b(?:correction|actually|instead|i meant|i mean|should be|belongs to|"#
        + #"on behalf of|not (?:me|mine|my|the user)|for my \w+|rather than|must|only use|keep it|at most|"#
        + #"no more than|is my \w+|(?:my|our) \w+['’]s)\b|,\s*not\s+"#

    /// Match explicit values as well as a named field. If the person
    /// supplied "booking code is 3179" and later says "omit the booking
    /// code", a proposal containing only 3179 still needs to be stopped.
    private func exclusions(_ clause: String, in text: String) -> [String] {
        guard let label = Self.omission(clause) else { return [] }
        var excluded = [label]
        guard !label.isEmpty else { return excluded }
        let pattern = #"\b"# + NSRegularExpression.escapedPattern(for: label)
            + #" (?:is |was )?[a-z0-9]*[0-9][a-z0-9]*\b"#
        for source in recent + [text] {
            let words = Self.normalized(source)
            if let match = words.range(of: pattern, options: .regularExpression),
               let value = words[match].split(separator: " ").last, value.count >= 3 {
                excluded.append(String(value))
            }
        }
        return excluded
    }

    private static func omission(_ clause: String) -> String? {
        let pattern = #"\b(?:(?:do not|don['’]?t|never|avoid) (?:mention|include|share|show|copy|add|use|write|put|repeat|list|mentioning|including|sharing)|omit|exclude|redact|leave out|leaving out|without|keep out)\s+"#
        guard let range = clause.range(of: pattern, options: [.regularExpression, .caseInsensitive]) else { return nil }
        let end = clause[range.upperBound...]
        let stop = end.range(of: #"[,;!?]|\s+(?:in|on|from|to|when|but|and|for)\s+"#,
                             options: [.regularExpression, .caseInsensitive])?.lowerBound ?? end.endIndex
        return normalized(String(end[..<stop])).replacingOccurrences(
            of: #"^(?:the|a|an|my|our|his|her|their|any) "#, with: "", options: .regularExpression)
    }

    private static func revises(_ text: String, omission: String) -> Bool {
        guard !has(text, #"\b(?:no|not|never|don['’]?t|if|unless|should|could|would|can)\b|[?“”\"]"#) else {
            return false
        }
        let value = NSRegularExpression.escapedPattern(for: omission)
        return has(normalized(text), #"\b(?:include|mention|add|use) (?:the |my |our )?"# + value + #"\b"#)
    }

    private static func contains(_ omission: String, in fields: [String]) -> Bool {
        guard !omission.isEmpty else { return false }
        let phrase = " " + omission + " "
        return fields.contains { (" " + $0 + " ").contains(phrase) }
    }

    private static func bounded(_ text: String) -> String {
        let part = text.prefix(4_096)
        if part.endIndex == text.endIndex { return String(part) }
        return String(part.prefix(2_048)) + "\n" + String(text.suffix(2_048))
    }

    private static func clauses(_ text: String) -> [String] {
        text.replacingOccurrences(of: #"[.!?;]\s+"#, with: "\n", options: .regularExpression)
            .split(whereSeparator: \.isNewline)
            .map { $0.split(whereSeparator: \.isWhitespace).joined(separator: " ") }
    }

    private static func has(_ text: String, _ pattern: String) -> Bool {
        text.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
    }

    private static func normalized(_ text: String) -> String {
        text.lowercased().split { !$0.isLetter && !$0.isNumber }.joined(separator: " ")
    }

    private static let common: Set<String> = [
        "the", "and", "but", "for", "use", "our", "are", "can", "not", "now", "what", "how", "you", "this",
        "these", "those", "that", "with", "about", "from", "your", "them", "into", "please", "make", "create",
        "write", "save", "add", "put", "draft", "give", "show", "tell", "again", "just", "don", "only",
        "include", "mention", "leave", "out", "avoid", "never", "omit", "without", "actually", "instead"
    ]

    private static func topics(_ text: String) -> Set<String> {
        Set(normalized(text).split(separator: " ").map(String.init).filter { $0.count >= 3 && !common.contains($0) })
    }
}
