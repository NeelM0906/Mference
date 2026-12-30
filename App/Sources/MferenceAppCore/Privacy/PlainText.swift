import Foundation

/// A text as the rules read it: without the signs nobody sees and the ones
/// that join a letter (accents, zero-width joiners, "prepending" marks). To
/// Swift "g" with such a sign is another character than "g", so one of them
/// would hide a key or a number, while the receiver drops it and has the
/// whole. Full-width letters, digits and punctuation become plain ones.
///
/// It cannot see through look-alikes: a Cyrillic "а" is not an "a".
struct PlainText {
    let text: String
    private let original: String
    /// For each UTF-8 byte of `text`, the character of the original it came
    /// from. Empty when both are the same.
    private var origins: [Range<String.Index>] = []

    init(_ original: String) {
        self.original = original
        if original.utf8.allSatisfy({ $0 >= 0x20 && $0 < 0x7F || $0 == 0x0A || $0 == 0x09 }) {
            text = original
            return
        }
        var plain = String.UnicodeScalarView()
        var origins: [Range<String.Index>] = []
        origins.reserveCapacity(original.utf8.count)
        for index in original.indices {
            let origin = index..<original.index(after: index)
            for scalar in original[index].unicodeScalars {
                for kept in Self.plain(scalar) {
                    // A few foreign letters join the one after or before them.
                    while kept.isASCII, let last = plain.last, !last.isASCII, Self.joins(last, kept) {
                        plain.removeLast()
                        origins.removeLast(UTF8.width(last))
                    }
                    if !kept.isASCII, let last = plain.last, last.isASCII, Self.joins(last, kept) { continue }
                    plain.append(kept)
                    origins += repeatElement(origin, count: UTF8.width(kept))
                }
            }
        }
        text = String(plain)
        self.origins = origins
    }

    /// Where a part of `text` stands in the original, in whole characters.
    func original(_ range: Range<String.Index>) -> Range<String.Index> {
        guard !origins.isEmpty, !range.isEmpty else { return range }
        let start = text.utf8.distance(from: text.startIndex, to: range.lowerBound)
        let end = text.utf8.distance(from: text.startIndex, to: range.upperBound)
        return origins[start].lowerBound..<origins[end - 1].upperBound
    }

    private static func plain(_ scalar: Unicode.Scalar) -> [Unicode.Scalar] {
        if scalar.isASCII {
            return scalar.value >= 0x20 && scalar.value != 0x7F || scalar.properties.isWhitespace ? [scalar] : []
        }
        let properties = scalar.properties
        switch properties.generalCategory {
        case .format, .control, .nonspacingMark, .enclosingMark, .spacingMark: return properties.isWhitespace ? [scalar] : []
        default: break
        }
        if properties.isGraphemeExtend || properties.isDefaultIgnorableCodePoint || properties.isEmojiModifier { return [] }
        switch scalar.value {
        case 0xFF01...0xFF5E:
            return Unicode.Scalar(scalar.value - 0xFEE0).map { [$0] } ?? []
        case 0xC0...0x24F, 0x1E00...0x1EFF:
            // "á" is "a" and an accent.
            return String(scalar).decomposedStringWithCanonicalMapping.unicodeScalars.filter { $0.properties.generalCategory != .nonspacingMark }
        default:
            return [scalar]
        }
    }

    private static func joins(_ first: Unicode.Scalar, _ second: Unicode.Scalar) -> Bool {
        var pair = String.UnicodeScalarView()
        pair.append(first)
        pair.append(second)
        return String(pair).count == 1
    }
}
