import Foundation

/// Whether a text speaks of a password, in any part of a name: "Wi-Fi
/// password", "db_pass", "userPin".
extension Passwords {
    /// Whether it speaks of one at all, with or without one in it.
    static func areMentioned(in text: String) -> Bool {
        let text = PlainText(text).text
        return isNamed(in: text) || speaks(of: shortNames + ["pass"], in: text)
    }

    static func speaks(of words: [String], in text: String) -> Bool {
        words.contains { word in ranges(of: word, in: text).contains { endsName($0, of: text) } }
    }

    /// By one of `names`, also in one word or with other signs between:
    /// "palavra-passe", "motdepasse".
    static func isNamed(in text: String) -> Bool {
        let line = text.lowercased().split { !$0.isLetter }.joined(separator: " ")
        return names.contains { line.contains($0) || $0.contains(" ") && line.contains($0.replacing(" ", with: "")) }
    }

    /// Whether a field is called one, in any language: "Kennwort", "Wi-Fi
    /// pass", "Passwort (min. 8 Zeichen)", but not "password help".
    static func isName(_ label: String) -> Bool {
        let words = label.prefix { $0 != "(" }.split { !$0.isLetter }
        return areMentioned(in: words.joined(separator: " ")) && !areMentioned(in: words.dropLast().joined(separator: " "))
    }

    static func ranges(of word: String, in text: String) -> [Range<String.Index>] {
        var found: [Range<String.Index>] = []
        var from = text.startIndex
        while let next = text.range(of: word, options: .caseInsensitive, range: from..<text.endIndex) {
            found.append(next)
            from = next.upperBound
        }
        return found
    }

    /// Whether a part of a name starts here: no letter before, or a capital
    /// after a small one.
    static func startsPart(_ word: Range<String.Index>, of text: String) -> Bool {
        guard word.lowerBound > text.startIndex else { return true }
        let before = text[text.index(before: word.lowerBound)]
        return !before.isLetter || before.isLowercase && text[word.lowerBound].isUppercase
    }

    /// "pin" as a word or a part of one ("sim_pin", "userPin"). At the end of
    /// one ("userpin", "low-pass") or before a dash ("pass-through") only when
    /// a mark or a number follows: "userpin=4821", "rootpw hunter2". A boarding
    /// pass is none.
    static func endsName(_ word: Range<String.Index>, of text: String) -> Bool {
        let after = text[word.upperBound...]
        if let next = after.first, next.isLetter, !(next.isUppercase && text[text.index(before: word.upperBound)].isLowercase) { return false }
        let before = word.lowerBound > text.startIndex ? text[text.index(before: word.lowerBound)] : " "
        let isPass = text[word].lowercased() == "pass"
        if isPass, text[..<word.lowerBound].suffix(9).lowercased().hasPrefix("boarding") { return false }
        if startsPart(word, of: text), !isPass || before != "-" && after.first != "-" { return true }
        let next = after.prefix(60).drop { " \"'".contains($0) }
        return next.first.map { ":=".contains($0) } == true || next.prefix { !$0.isWhitespace }.contains(where: \.isNumber)
    }
}
