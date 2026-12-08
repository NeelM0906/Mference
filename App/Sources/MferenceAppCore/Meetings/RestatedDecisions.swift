import Foundation
import NaturalLanguage

/// A meeting's "What happened" says what was discussed; its decisions have
/// their own section. A small model often says a decision again in the
/// paragraph, so a sentence that is mostly one decision's words goes, unless
/// it carries a number, a name or a date that decision lacks (then it adds
/// something). If every sentence would go, the paragraph stays whole: an
/// empty "What happened" would lose the summary's first heading.
enum RestatedDecisions {
    /// Share of a sentence's content words found in one decision from which
    /// it reads as that decision again.
    static let overlap = 0.6
    /// Sentences shorter than this (in content words) are left alone.
    static let minimumWords = 2

    static func removing(from paragraph: String, decisions: [String]) -> String {
        guard !decisions.isEmpty else { return paragraph }
        let decided = decisions.map { Set(words(in: $0).map(\.word)) }
        let sentences = Self.sentences(in: paragraph)
        let kept = sentences.filter { sentence in
            let tokens = words(in: sentence)
            let content = Set(tokens.map(\.word))
            guard content.count >= minimumWords else { return true }
            return !decided.contains { decision in
                let shared = content.intersection(decision).count
                guard Double(shared) / Double(content.count) >= overlap else { return false }
                // Restates it only if it adds no number, name or date.
                return tokens.allSatisfy { !$0.isSpecific || decision.contains($0.word) }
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
        for (index, range) in tokenizer.tokens(for: sentence.startIndex..<sentence.endIndex).enumerated() {
            let token = String(sentence[range])
            let lower = token.lowercased()
            guard token.contains(where: { $0.isLetter || $0.isNumber }), !ignored.contains(lower) else { continue }
            let isNumber = token.contains(where: \.isNumber) || numberWords.contains(lower)
            let isName = index > 0 && token.first?.isUppercase == true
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
        "them", "their", "we", "our", "us", "he", "she", "his", "her", "i", "you", "your", "all", "also", "then",
        "there", "will", "would", "should", "can", "could", "into", "about", "after", "before", "up", "out",
        // Saying a decision was made.
        "decided", "decide", "decision", "agreed", "agree", "chose", "choose", "settled", "going", "plan",
        "planned", "confirmed", "final", "finally",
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
