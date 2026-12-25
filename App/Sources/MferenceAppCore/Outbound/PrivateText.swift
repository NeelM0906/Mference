import Foundation

/// The private text a chat holds, and which parts of an outgoing call were
/// copied from it (`docs`: App/CONTRACTS.md, "What leaves the Mac").
///
/// A plain comparison, no model. A copied part is an email address, a number
/// of five or more digits, a name or a code (a word written with a capital
/// inside a sentence, or with digits in it), or five words in a row. What the
/// person typed themself never counts. It cannot see text that was reworded,
/// translated, encoded or split over several calls.
struct PrivateText: Sendable {
    static let phraseLength = 5
    static let shortestWord = 4
    static let shortestNumber = 5
    static let longestNumber = 34

    private var held = Pieces()
    private var typed = Pieces()
    /// Every word the person typed, not only the ones that stand out.
    private var typedWords: Set<String> = []

    private struct Pieces: Sendable {
        /// Hashes of `phraseLength` words in a row.
        var phrases: Set<Int> = []
        var words: Set<String> = []
        var numbers = Numbers()
        var emails: Set<String> = []
    }

    /// Numbers by their last seven digits, so that one with a country code in
    /// front is found without reading them all.
    private struct Numbers: Sendable {
        private var byEnding: [String: Set<String>] = [:]
        var isEmpty: Bool { byEnding.isEmpty }

        mutating func insert(_ digits: String) {
            byEnding[String(digits.suffix(7)), default: []].insert(digits)
        }

        /// Equal, or one is the other with more digits in front. `inFront` is
        /// how many more `digits` may have.
        func contains(_ digits: String, inFront: Int = .max) -> Bool {
            guard let same = byEnding[String(digits.suffix(7))] else { return false }
            if same.contains(digits) { return true }
            guard digits.count >= 7 else { return false }
            return same.contains {
                $0.hasSuffix(digits) || (digits.hasSuffix($0) && digits.count - $0.count <= inFront)
            }
        }
    }

    var isEmpty: Bool {
        held.phrases.isEmpty && held.words.isEmpty && held.numbers.isEmpty && held.emails.isEmpty
    }

    /// Text from files, mail, calendar, notes, memory or a connection.
    mutating func hold(_ text: String) {
        let words = Self.words(in: text)
        held.phrases.formUnion(Self.phrases(words))
        for (index, word) in words.enumerated() where Self.standsOut(word, after: index > 0 ? words[index - 1] : nil, in: text) {
            held.words.insert(word.folded)
        }
        for number in Self.numbers(in: text) { held.numbers.insert(number.digits) }
        held.emails.formUnion(Self.emails(in: text).map(\.address))
    }

    /// Something the person typed in this chat.
    mutating func personWrote(_ text: String) {
        let words = Self.words(in: text)
        typed.phrases.formUnion(Self.phrases(words))
        typedWords.formUnion(words.map(\.folded))
        for number in Self.numbers(in: text) { typed.numbers.insert(number.digits) }
        typed.emails.formUnion(Self.emails(in: text).map(\.address))
    }

    /// The copied parts of `text`, in order, never overlapping.
    func copied(in text: String) -> [Range<String.Index>] {
        guard !isEmpty else { return [] }
        var found: [Range<String.Index>] = []
        for email in Self.emails(in: text)
        where held.emails.contains(email.address) && !typed.emails.contains(email.address) {
            found.append(email.range)
        }
        // A part of a number the person typed is theirs too. Fewer digits in
        // front of it than a number has, a country code, change nothing.
        var typedEnd = text.startIndex
        for number in Self.numbers(in: text) where number.range.upperBound > typedEnd {
            if typed.numbers.contains(number.digits, inFront: Self.shortestNumber - 1) {
                typedEnd = number.range.upperBound
            } else if held.numbers.contains(number.digits) {
                found.append(number.range)
            }
        }
        let words = Self.words(in: text)
        for word in words where held.words.contains(word.folded) && !typedWords.contains(word.folded) {
            found.append(word.range)
        }
        if words.count >= Self.phraseLength {
            for (start, hash) in Self.phrases(words).enumerated()
            where held.phrases.contains(hash) && !typed.phrases.contains(hash) {
                found.append(words[start].range.lowerBound..<words[start + Self.phraseLength - 1].range.upperBound)
            }
        }
        return Self.merged(found)
    }

    // MARK: Pieces

    private struct Word {
        let range: Range<String.Index>
        let folded: String
    }

    private static func words(in text: String) -> [Word] {
        text.split { !$0.isLetter && !$0.isNumber }.map { part in
            Word(range: part.startIndex..<part.endIndex,
                 folded: fold(part))
        }
    }

    private static func fold(_ part: Substring) -> String {
        if part.utf8.allSatisfy({ $0 < 0x80 }) { return part.lowercased() }
        return part.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: nil)
    }

    private static func phrases(_ words: [Word]) -> [Int] {
        guard words.count >= phraseLength else { return [] }
        return (0...(words.count - phraseLength)).map { start in
            var hasher = Hasher()
            for word in words[start..<(start + phraseLength)] { hasher.combine(word.folded) }
            return hasher.finalize()
        }
    }

    /// Weekdays and months are written with a capital in English and say
    /// nothing on their own.
    private static let calendarWords: Set<String> = {
        var words: Set<String> = []
        for locale in [Locale(identifier: "en_US"), .autoupdatingCurrent] {
            var calendar = Calendar(identifier: .gregorian)
            calendar.locale = locale
            for name in calendar.weekdaySymbols + calendar.monthSymbols {
                words.insert(name.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: nil))
            }
        }
        return words
    }()

    /// A name (a capital inside a sentence) or a code (letters with digits).
    private static func standsOut(_ word: Word, after previous: Word?, in text: String) -> Bool {
        let written = text[word.range]
        guard written.count >= shortestWord, written.contains(where: \.isLetter) else { return false }
        if written.contains(where: \.isNumber) { return true }
        guard written.first?.isUppercase == true, !calendarWords.contains(word.folded), let previous else { return false }
        // Only a space, a comma or an opening quote between: not a new sentence, line or list item.
        let gap = text[previous.range.upperBound..<word.range.lowerBound]
        return gap.allSatisfy { " ,\"“(‘'’-".contains($0) }
    }

    private static var numberPattern: Regex<Substring> { #/\+?\(?\d(?:[\d \u{A0}().\/\-]*\d)?/# }
    private static var datePattern: Regex<Substring> { #/\d{4}-\d{2}-\d{2}|\d{1,2}[.\/]\d{1,2}[.\/]\d{2,4}/# }

    /// Reads outward from each "@", so text without one costs nothing. In a
    /// page's address a "+" can be a space, so ann+news@a.example is also
    /// news@a.example.
    private static func emails(in text: String) -> [(range: Range<String.Index>, address: String)] {
        func isName(_ character: Character) -> Bool {
            character.isLetter || character.isNumber || "._%+-".contains(character)
        }
        return text.indices(where: { $0 == "@" }).ranges.flatMap { Array(text[$0].indices) }.flatMap { at -> [(range: Range<String.Index>, address: String)] in
            let name = text[..<at].reversed().prefix(while: isName).count
            let start = text.index(at, offsetBy: -name)
            let host = text[text.index(after: at)...].prefix { $0.isLetter || $0.isNumber || $0 == "." || $0 == "-" }
            let end = host.lastIndex { $0.isLetter || $0.isNumber }.map(text.index(after:)) ?? at
            guard name > 0, end > at, text[at..<end].contains(".") else { return [] }
            let whole = (range: start..<end, address: text[start..<end].lowercased())
            guard let plus = text[start..<at].lastIndex(of: "+"), text.index(after: plus) < at else { return [whole] }
            let ending = text.index(after: plus)..<end
            return [whole, (ending, text[ending].lowercased())]
        }
    }

    /// Every number `text` can be read to hold, by place, the longest first.
    /// People write one number in groups (555-010-0142) and several side by
    /// side (88123456 12.03.2026), so any groups in a row count as one, up to
    /// the length of the longest bank account number. A date is no number.
    private static func numbers(in text: String) -> [(range: Range<String.Index>, digits: String)] {
        let date = datePattern
        return text.matches(of: numberPattern).flatMap { match -> [(range: Range<String.Index>, digits: String)] in
            guard match.output.count >= shortestNumber else { return [] }
            let groups = match.output.split { !$0.isNumber }
            var found: [(range: Range<String.Index>, digits: String)] = []
            var dateEnd = text.startIndex
            for first in groups.indices {
                let start = first == 0 ? match.range.lowerBound : groups[first].startIndex
                var digits = "", here: [(range: Range<String.Index>, digits: String)] = []
                for (place, group) in groups[first...].enumerated() {
                    guard digits.isEmpty || digits.count + group.count <= longestNumber else { break }
                    digits += group
                    guard digits.count >= shortestNumber else { continue }
                    if place == 2, digits.count <= 8, text[groups[first].startIndex..<group.endIndex].wholeMatch(of: date) != nil {
                        dateEnd = max(dateEnd, group.endIndex)
                    }
                    here.append((start..<group.endIndex, digits))
                }
                found += here.reversed().filter { $0.range.upperBound > dateEnd }
            }
            return found
        }
    }

    static func merged(_ ranges: [Range<String.Index>]) -> [Range<String.Index>] {
        var out: [Range<String.Index>] = []
        for range in ranges.sorted(by: { $0.lowerBound < $1.lowerBound }) {
            if let last = out.last, range.lowerBound <= last.upperBound {
                out[out.count - 1] = last.lowerBound..<max(last.upperBound, range.upperBound)
            } else {
                out.append(range)
            }
        }
        return out
    }
}
