import Foundation

/// The numbers in a text, as groups of digits and what stands between them.
/// A phone or card number is a few groups in a row, so digits written after
/// it ("555-010-0142 2026") do not hide it.
struct DigitGroups {
    struct Group {
        let range: Range<String.Index>
        let digits: [UInt8]
        /// What joins it to the group before: a space, a dash, ") ". Nil when
        /// the two are not parts of one number.
        let join: Substring?
        /// Part of a date or a clock time.
        var isDateOrTime = false
    }

    let text: String
    private(set) var groups: [Group] = []

    init(_ text: String) {
        self.text = text
        var index = text.startIndex
        while let start = text[index...].firstIndex(where: { Self.digit($0) != nil }) {
            var digits: [UInt8] = []
            var end = start
            while end < text.endIndex, let digit = Self.digit(text[end]) {
                digits.append(digit)
                end = text.index(after: end)
            }
            let gap = groups.last.map { text[$0.range.upperBound..<start] }
            groups.append(Group(range: start..<end, digits: digits, join: gap.flatMap { Self.joins($0) ? $0 : nil }))
            index = end
        }
        markDatesAndTimes()
    }

    /// Runs of joined groups that hold `counts` digits together, by the index
    /// of their first group, shortest first.
    func windows(from start: Int, digits counts: ClosedRange<Int>) -> [Range<Int>] {
        var found: [Range<Int>] = []
        var total = 0
        for end in start..<groups.count {
            if end > start, groups[end].join == nil { break }
            total += groups[end].digits.count
            if total > counts.upperBound { break }
            if total >= counts.lowerBound { found.append(start..<(end + 1)) }
        }
        return found
    }

    func digits(_ window: Range<Int>) -> [UInt8] { groups[window].flatMap(\.digits) }

    func range(_ window: Range<Int>) -> Range<String.Index> {
        groups[window.lowerBound].range.lowerBound..<groups[window.upperBound - 1].range.upperBound
    }

    /// The joins inside a window.
    func joins(_ window: Range<Int>) -> [Substring] { groups[window].dropFirst().compactMap(\.join) }

    /// Whether the number goes on past the window with the punctuation used
    /// inside it, like the parts of an ISBN or a version.
    func isPartOfLonger(_ window: Range<Int>) -> Bool {
        let inside = Set(joins(window).joined().filter { !$0.isWhitespace })
        let before = groups[window.lowerBound].join
        let after = window.upperBound < groups.count ? groups[window.upperBound].join : nil
        return [before, after].contains { join in
            guard let join, !join.contains(where: \.isWhitespace) else { return false }
            return join.contains(where: inside.contains)
        }
    }

    func character(before index: String.Index) -> Character? {
        index > text.startIndex ? text[text.index(before: index)] : nil
    }

    func character(at index: String.Index) -> Character? {
        index < text.endIndex ? text[index] : nil
    }

    /// The value of a decimal digit in any script. Not "²" or "四".
    static func digit(_ character: Character) -> UInt8? {
        guard let first = character.unicodeScalars.first else { return nil }
        if first.isASCII { return first.value >= 48 && first.value <= 57 ? UInt8(first.value - 48) : nil }
        guard first.properties.generalCategory == .decimalNumber else { return nil }
        return character.wholeNumberValue.flatMap(UInt8.init(exactly:))
    }

    /// Up to three spaces, dashes, slashes, brackets or dots on one line. A
    /// dot with a space ends a sentence.
    private static func joins(_ gap: Substring) -> Bool {
        guard gap.count <= 3, !(gap.contains(".") && gap.contains(where: \.isWhitespace)) else { return false }
        return gap.allSatisfy { character in
            character.isWhitespace && !character.isNewline
                || "./()-\u{2010}\u{2011}\u{2012}\u{2013}\u{200B}\u{2060}".contains(character)
        }
    }

    private mutating func markDatesAndTimes() {
        for index in groups.indices {
            let range = groups[index].range
            if let next = character(at: range.upperBound), next == ":",
               let after = character(at: text.index(after: range.upperBound)), Self.digit(after) != nil {
                groups[index].isDateOrTime = true
            }
            if let before = character(before: range.lowerBound), before == ":",
               let earlier = character(before: text.index(before: range.lowerBound)), Self.digit(earlier) != nil {
                groups[index].isDateOrTime = true
            }
            let window = index..<(index + 3)
            if window.upperBound <= groups.count, isDate(window) {
                for part in window { groups[part].isDateOrTime = true }
            }
        }
    }

    /// 2026-12-24, 24.12.2026 or 12/24/26, and not the start of something longer.
    private func isDate(_ window: Range<Int>) -> Bool {
        let joins = joins(window)
        guard joins.count == 2, joins[0] == joins[1], ["-", ".", "/"].contains(joins[0]), !isPartOfLonger(window) else {
            return false
        }
        let lengths = groups[window].map(\.digits.count)
        guard lengths.allSatisfy({ $0 <= 4 }) else { return false }
        let values = groups[window].map { $0.digits.reduce(0) { $0 * 10 + Int($1) } }
        func isDayAndMonth(_ first: Int, _ second: Int) -> Bool {
            (1...31).contains(first) && (1...31).contains(second) && min(first, second) <= 12
        }
        if lengths[0] == 4 { return lengths[1] <= 2 && lengths[2] <= 2 && isDayAndMonth(values[1], values[2]) }
        return lengths[0] <= 2 && lengths[1] <= 2 && [2, 4].contains(lengths[2]) && isDayAndMonth(values[0], values[1])
    }
}
