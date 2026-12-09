import Foundation
import NaturalLanguage

/// A meeting's "What happened" says what was discussed; its decisions have
/// their own section. A small model often says a decision again in the
/// paragraph, so a sentence goes when every word it says is in one decision,
/// apart from words that only say a decision was made or by the group ("The
/// team decided to ..."). Any other word (a doubt, a "not", a "whether") and
/// any number, name or date the decision lacks means it adds something, so
/// it stays. If every sentence would go, the paragraph stays whole: an empty
/// "What happened" would lose the summary's first heading.
enum RestatedDecisions {
    /// Words a sentence must share with a decision to read as it again.
    static let minimumWords = 2

    static func removing(from paragraph: String, decisions: [String]) -> String {
        guard !decisions.isEmpty else { return paragraph }
        let decided = decisions.map { Set(words(in: $0).map(\.word)) }
        let sentences = Self.sentences(in: paragraph)
        let kept = sentences.filter { sentence in
            let tokens = words(in: sentence)
            return !decided.contains { decision in
                guard Set(tokens.map(\.word)).intersection(decision).count >= minimumWords else { return false }
                return tokens.allSatisfy { decision.contains($0.word) || (!$0.isSpecific && group.contains($0.word)) }
            }
        }
        guard !kept.isEmpty, kept.count < sentences.count else { return paragraph }
        return kept.joined(separator: " ")
    }

    struct Word: Equatable {
        /// Lowercased, with a plural "s" dropped.
        var word: String
        /// A number, a name or a date.
        var isSpecific: Bool
    }

    static func sentences(in text: String) -> [String] {
        let tokenizer = NLTokenizer(unit: .sentence)
        tokenizer.string = text
        return tokenizer.tokens(for: text.startIndex..<text.endIndex)
            .map { text[$0].trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    /// The content words of a sentence (no function words, no words that
    /// only say a decision was made).
    static func words(in sentence: String) -> [Word] {
        let tokenizer = NLTokenizer(unit: .word)
        tokenizer.string = sentence
        var result: [Word] = []
        for range in tokenizer.tokens(for: sentence.startIndex..<sentence.endIndex) {
            let token = String(sentence[range])
            let lower = token.lowercased()
            guard token.contains(where: { $0.isLetter || $0.isNumber }), !ignored.contains(lower) else { continue }
            let isNumber = token.contains(where: \.isNumber) || numberWords.contains(lower)
            // A capital at the start of a sentence may be a name too, and the
            // owner "You" is a person.
            let isName = token.first?.isUppercase == true || people.contains(lower)
            let isDate = dateWords.contains(lower)
            let word = lower.count > 3 && lower.hasSuffix("s") && !lower.hasSuffix("ss") ? String(lower.dropLast()) : lower
            result.append(Word(word: word, isSpecific: isNumber || isName || isDate))
        }
        return result
    }

    private static let ignored: Set<String> = [
        // Function words.
        "a", "an", "the", "and", "or", "but", "so", "to", "of", "in", "on", "at", "for", "with", "by", "from",
        "as", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "they",
        "them", "their", "we", "our", "us", "he", "she", "his", "her", "your", "all", "also", "then",
        "there", "will", "would", "should", "can", "could", "into", "about", "after", "before", "up", "out",
        // Saying a decision was made.
        "decided", "decide", "decision", "agreed", "agree", "chose", "choose", "settled", "going", "plan",
        "planned", "confirmed", "final", "finally",
    ]

    /// "I" and "you" name someone.
    private static let people: Set<String> = ["i", "you"]

    /// Words that only say the group decided.
    private static let group: Set<String> = [
        "team", "group", "everyone", "everybody", "discussion", "meeting", "together", "unanimously",
        "eventually", "ultimately", "consensus",
    ]

    private static let numberWords: Set<String> = [
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
        "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion",
        "half", "quarter", "dozen", "percent",
    ]

    private static let dateWords: Set<String> = [
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february",
        "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
        "today", "tomorrow", "yesterday", "tonight", "weekend", "week", "month", "year", "morning", "afternoon",
        "evening", "noon", "midnight",
    ]
}
