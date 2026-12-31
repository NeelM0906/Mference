import Foundation

/// What may be a password, in a call that speaks of one at all: anything that
/// looks like one, wherever it stands. Looking only behind the name missed
/// one way to write it after another ("I changed my password to hunter2").
///
/// An ordinary word ("sunshine") counts only right after the name and "is",
/// "to", ":" or "=". Anywhere else it looks like any other word, and leaves
/// unasked.
extension Passwords {
    /// What a call speaks of, in any of its fields: "Password" may be in one
    /// and "hunter2" in the next.
    struct Mention {
        var password = false
        var pass = false
        var pin = false

        init(in texts: [String]) {
            for text in texts {
                password = password || isNamed(in: text) || speaks(of: ["pw", "senha", "senhas", "sifre"], in: text)
                pass = pass || speaks(of: ["pass"], in: text)
                pin = pin || speaks(of: ["pin", "puk"], in: text) || numberNames.contains { !ranges(of: $0, in: text).isEmpty }
            }
        }
    }

    /// Ordinary words after "password is" and the like that are none.
    private static let sayings: Set<String> = [
        "wrong", "incorrect", "invalid", "required", "needed", "expired", "reset", "manager", "protected", "changed", "weak", "strong",
        "missing", "forgotten", "lost", "stolen", "hacked", "leaked", "saved", "stored", "hidden", "empty", "encrypted", "hashed",
        "what", "that", "this", "with", "your", "must", "should", "same", "only", "being", "always", "never", "still", "already",
        "access", "unlock", "continue", "open", "login", "password",
    ]

    static func mayBe(in text: String, _ mention: Mention) -> [Range<String.Index>] {
        guard mention.password || mention.pass || mention.pin else { return [] }
        let speaksOfOne = mention.password || mention.pass
        return chunks(of: text).flatMap { chunk in
            let parts = chunk.split { "(){}[],;:=".contains($0) }.map(trimmed).filter {
                mention.pin && isPIN($0) || speaksOfOne && looksLikeOne($0)
            }
            // The parts of "5i(bHivAA" say nothing, the whole does.
            return parts.isEmpty && speaksOfOne ? [trimmed(chunk)].filter(isJumble) : parts
        }.map { $0.startIndex..<$0.endIndex }
    }

    /// The word right after a name and "is", "to", ":" or "=", whatever it is.
    static func afterName(in text: String) -> [Range<String.Index>] {
        (names + ["pw", "pass"]).flatMap { name in
            ranges(of: name, in: text).compactMap { range -> Range<String.Index>? in
                let isShort = name.count < 5
                guard !isShort || endsName(range, of: text) else { return nil }
                // The name goes on: "password_2".
                var rest = text[range.upperBound...].prefix(longest).drop { $0.isLetter || $0.isNumber || $0 == "_" }.drop(while: isFiller)
                let verb = rest.prefix(while: \.isLetter)
                var hasMark = true
                if !isShort, ["is", "was", "to"].contains(verb.lowercased()) {
                    rest = rest.dropFirst(verb.count)
                } else if let sign = rest.first, ":=".contains(sign), !["://", "::", "==", "=>"].contains(where: rest.hasPrefix) {
                    rest = rest.dropFirst()
                } else {
                    hasMark = false
                }
                var word = rest.drop { $0.isNewline && hasMark || isFiller($0) }.prefix { !$0.isWhitespace && !"\"'`”’<>(){}[]|,;".contains($0) }
                if let next = word.firstMatch(of: nextInAddress) { word = word[..<next.range.lowerBound] }
                while let last = word.last, ".!?*:".contains(last) { word.removeLast() }
                let digits = word.count(where: \.isNumber)
                // With no mark only a number: "wifi password 48213".
                guard hasMark || isDigits(word), 4...longest ~= word.count, digits > 3 || word.contains(where: \.isLetter),
                      !isThisDecade(word), !isPrice(word), !isVariable(word), !word.contains("://"), !isSwitch(word),
                      !sayings.contains(word.lowercased()), word.prefixMatch(of: measure) == nil else { return nil }
                let next = text[word.endIndex...].prefix(longest).first { !isFiller($0) && !".!?".contains($0) }
                // "z.string()" is code.
                if word.contains("."), text[word.endIndex...].first == "(" { return nil }
                // "wifi pass: sunshine", but not "game pass: call of duty"
                if isShort, let next, !next.isNewline, !",;|)}&".contains(next) { return nil }
                return word.startIndex..<word.endIndex
            }
        }
    }

    private static func isFiller(_ character: Character) -> Bool { "\"'`*”’ \t\u{A0}".contains(character) }

    /// Cut at spaces, quotes and bars. Of a web address only what stands after
    /// "?" or "#": the rest names a page.
    private static func chunks(of text: String) -> [Substring] {
        text.split { $0.isWhitespace || "\"'`“”‘’<>|".contains($0) }.flatMap { chunk in
            chunk.contains("://") ? Array(chunk.split { "?&#=+".contains($0) }.dropFirst()) : [chunk]
        }
    }

    private static func trimmed(_ chunk: Substring) -> Substring {
        var word = chunk
        while let last = word.last, ".!?*,;:)]}".contains(last) { word.removeLast() }
        while let first = word.first, "*-#([{".contains(first) { word.removeFirst() }
        return word
    }

    /// "5i(bHivAA" and "wk)mQdN": brackets, commas or colons inside, and digits
    /// too or, at every second step, a change between small letters, capitals
    /// and signs. "z.string().min(8)" is code.
    private static func isJumble(_ word: Substring) -> Bool {
        guard 6...longest ~= word.count, word.contains(where: { "(){}[],;:=?+".contains($0) }), word.contains(where: \.isLetter),
              !word.contains("()") else { return false }
        func kind(_ character: Character) -> Int { character.isUppercase ? 1 : character.isLetter ? 2 : 3 }
        return word.contains(where: \.isNumber)
            || zip(word, word.dropFirst()).count { kind($0) != kind($1) } * 2 >= word.count
    }

    /// Letters with digits or signs in them, capitals in odd places, four
    /// words and more joined by dashes, or six digits and more.
    private static func looksLikeOne(_ word: Substring) -> Bool {
        // "12-character", and a product
        guard 4...longest ~= word.count, word.prefixMatch(of: measure) == nil, word.lowercased() != "1password",
              !isPrice(word), !isVariable(word) else { return false }
        if isDigits(word) { return 6...12 ~= word.count }
        let hasDigit = word.contains(where: \.isNumber), hasLetter = word.contains(where: \.isLetter)
        if hasDigit, hasLetter { return true }
        if hasDigit || hasLetter, word.contains(where: { "!@#$%^&*+~".contains($0) }) { return true }
        if zip(word, word.dropFirst()).count(where: { $0.isLowercase && $1.isUppercase }) > 2 { return true }
        return isPassphrase(word)
    }

    /// Four to eight digits in a row, also as "PIN-4821" or "4821#". Not a
    /// year of this decade: "sim pin iphone 2026".
    private static func isPIN(_ word: Substring) -> Bool {
        let digits = word.drop { !$0.isNumber }.prefix(while: \.isNumber)
        let others = word.lowercased().filter { !$0.isNumber }
        return 4...8 ~= digits.count && !isThisDecade(digits) && word.count(where: \.isNumber) == digits.count
            && !isPrice(word) && ["", "pin", "puk", "code", "pincode"].contains(others.filter(\.isLetter))
    }

    private static func isDigits(_ word: Substring) -> Bool { !word.isEmpty && word.allSatisfy(\.isNumber) }

    private static func isThisDecade(_ word: Substring) -> Bool { word.count == 4 && word.hasPrefix("202") && isDigits(word) }

    /// "$2.99"
    private static func isPrice(_ word: Substring) -> Bool {
        word.first.map { "$€£".contains($0) } == true && word.dropFirst().allSatisfy { $0.isNumber || ".,".contains($0) }
    }

    /// "$DB_PASSWORD" and "@media", but not "$ummer2026" and "@dmin123".
    private static func isVariable(_ word: Substring) -> Bool {
        word.first.map { "$@\\".contains($0) } == true && word.dropFirst().allSatisfy { $0.isLetter || "_-.{".contains($0) }
    }
}
