import Foundation

/// Passwords a text names as such. These forms are certain, and refused; what
/// only looks like one is asked about (`mayBe(in:)`):
///
/// - a label ("password", "passcode", "pwd" and the like, also as
///   `DB_PASSWORD` or `password_confirmation`), then at most a few words that
///   say what it is for ("password for the wifi") or a bracket;
/// - then ":", "=", "is", "was", "->", a dash between spaces, or the bar of a
///   table; also in bold, as a key in quotes, as `password => 'x'`, or as
///   `<password>x</password>`;
/// - then four characters or more, on that line or up to three line breaks
///   further down, alone, in quotes or in a code block;
/// - "PIN" (also "PIN code" and "PIN number") in the same forms, with four to
///   eight digits, and with these digits right after it, as "passcode 4821";
/// - and `name:password@` in a web address.
///
/// An ordinary word ("password: help") counts only where nothing but a value
/// can stand: after "=", as a key's value, and in quotes after a mark or "my
/// password is". Four words joined by dashes are a passphrase.
///
/// Neither rule finds every password in free text. What both miss can leave.
enum Passwords {
    private static let labels = ["password", "passwort", "passwd", "passphrase", "passcode", "pwd"]
    /// Characters read of one at most, so that a hostile text takes no longer.
    static let longest = 200
    private static let closings: [Character: Character] = ["\"": "\"", "'": "'", "`": "`", "“": "”", "‘": "’"]
    // Built once: a hostile text can hold thousands of candidates.
    /// "getpass.getpass(", "Hash::make(", "os.environ[" and "input(".
    nonisolated(unsafe) private static let call = /[A-Za-z_]\w*(?:(?:(?:\.|::|->)\w+)+\(|(?:(?:\.|::|->)\w+)*[(\[]$)/
    /// "$DB_PASSWORD" and "${PASSWORD}".
    nonisolated(unsafe) private static let variable = /\$(?:[{(]|[A-Z_]+$)/
    /// "&next=1", the next part of a web address.
    nonisolated(unsafe) static let nextInAddress = /&[A-Za-z_][\w.\-]*=/
    /// "12-character", a rule for one.
    nonisolated(unsafe) static let measure =
        /\d{1,3}-?(?:char|character|digit|letter|word|day|month|hour|minute|bit)s?$/.ignoresCase()

    /// Words for one in any place, also inside a longer word.
    static let names = [
        "password", "pass word", "passwd", "pwd", "passphrase", "pass phrase", "passcode", "pass code", "pincode",
        "passkey", "pswd", "passwort", "kennwort", "geheimzahl", "mot de passe", "contraseña", "palavra passe", "parola d ordine",
        "wachtwoord", "lösenord", "passord", "adgangskode", "kodeord", "salasana", "hasło", "haslo", "heslo",
        "парол", "密码", "密碼", "パスワード", "パスコード", "暗証番号", "비밀번호",
    ].map { PlainText($0).text }
    /// Those that are made of digits, like a PIN.
    static let numberNames = ["passcode", "pass code", "pincode", "geheimzahl", "暗証番号", "パスコード"].map { PlainText($0).text }
    /// Words for one that are also a part of others: "shopping", "desenhar".
    static let shortNames = ["pin", "pins", "pw", "puk", "senha", "senhas", "sifre"]

    static func find(in text: String) -> [Range<String.Index>] {
        inAddresses(text) + (labels + ["pin"]).flatMap { label in
            ranges(of: label, in: text).compactMap { value(of: $0, in: text) }
        }
    }

    /// Whether a field with this name holds one: "Wi-Fi password", or "Password
    /// (min 8 characters)" with a single word in it.
    static func isField(_ name: String, holding text: String) -> Bool {
        // Without "(min 8 characters)"
        let letters = name.prefix { $0 != "(" }.lowercased().filter(\.isLetter)
        // "Remember password: on" and "Forgot password: marta@post.example"
        guard let label = labels.first(where: { letters.contains($0) }), text.count > 3, !isSwitch(text[...]),
              text.count > longest || text.wholeMatch(of: /\S+@\S+\.[A-Za-z]{2,}/) == nil else { return false }
        if letters.hasSuffix(label) || letters.hasSuffix("confirmation") { return true }
        // "password_strength: strong"
        return !text.contains { $0.isWhitespace || $0 == "@" } && !text.contains("://") && !text.allSatisfy(\.isLetter)
    }

    private static func value(of label: Range<String.Index>, in text: String) -> Range<String.Index>? {
        // The whole name: "DB_PASSWORD", "password_confirmation".
        var start = label.lowerBound
        for _ in 0..<40 {
            guard start > text.startIndex, isNamePart(text[text.index(before: start)]) else { break }
            start = text.index(before: start)
        }
        let before = start > text.startIndex ? text[text.index(before: start)] : nil
        let isOwned = Self.isOwned(start, in: text)
        let isPIN = text[label].lowercased() == "pin"
        // "shopping: 4821", but "userPin: 4821" is one.
        if isPIN, !startsPart(label, of: text) { return nil }
        var rest = text[label.upperBound...]
        let ending = rest.prefix(40).prefix { isNamePart($0) && $0 != "-" }
        var kind = ending.lowercased().filter { $0 != "_" && !$0.isNumber }
        guard (isPIN ? ["", "code", "number"] : ["", "s", "confirmation", "confirm", "again", "repeat", "new", "old"])
            .contains(kind) else { return nil }
        rest = rest.dropFirst(ending.count)
        if isPIN || text[label].lowercased() == "passcode" {
            let next = rest.drop { isSpace($0) || $0 == "-" }
            if kind.isEmpty, ["code", "number", "nummer"].contains(word(next)) {
                kind = word(next)
                rest = next.dropFirst(kind.count)
            }
            if let digits = digitsAfter(rest, label: label, in: text, isCode: kind == "code", isOwned: isOwned) { return digits }
        }

        if before == "<", rest.first == ">" {
            let inside = rest.dropFirst().prefix(longest).prefix { $0 != "<" }
            if isPIN { return digits(inside) }
            return isPassword(inside, isAssigned: true) ? inside.startIndex..<inside.endIndex : nil
        }
        var isKey = false
        if let quote = rest.first, "\"'".contains(quote), before == quote {
            rest = rest.dropFirst().drop(while: isSpace)
            guard rest.first == ":" || rest.first == "=" else { return nil }
            isKey = true
        }
        guard let mark = Self.mark(in: &rest, of: text, at: start, isKey: isKey) else { return nil }
        let isProduct = text[start..<label.upperBound].lowercased() == "1password"
        if isProduct, mark.isSaid || mark.isDash { return nil }
        rest = valueStart(rest)
        if isPIN { return digits(rest.drop { closings[$0] != nil }) }
        guard let (value, isQuoted) = read(rest, of: text, after: mark) else { return nil }
        let isAssigned = mark.isAssigned || isQuoted && (!mark.isSaid || isOwned)
        return isPassword(value, isAssigned: isAssigned) ? value.startIndex..<value.endIndex : nil
    }

    /// "PIN 4821", with nothing between.
    private static func digitsAfter(_ rest: Substring, label: Range<String.Index>, in text: String, isCode: Bool,
                                    isOwned: Bool) -> Range<String.Index>? {
        guard rest.first.map(isSpace) == true, let found = digits(rest.drop(while: isSpace)),
              !isHardware(label, in: text) else { return nil }
        // "PIN code 94107" is where a letter goes.
        if isCode, text[found].count > 4 { return nil }
        // "olympic pin 1984"
        let isYear = text[found].count == 4 && ["19", "20"].contains(text[found].prefix(2))
        return isYear && !isOwned && text[label] != "PIN" ? nil : found
    }

    /// "16-pin 4090 adapter", but not "iPhone 15 PIN 4821".
    private static func isHardware(_ label: Range<String.Index>, in text: String) -> Bool {
        let number = text[..<label.lowerBound].reversed().drop { " -_".contains($0) }.prefix(4).prefix(while: \.isNumber)
        return 1...3 ~= number.count && text[label] == "pin"
    }

    /// Four to eight digits that stand alone, not "4821-03", at the start.
    private static func digits(_ text: Substring) -> Range<String.Index>? {
        let found = text.prefix(9).prefix(while: \.isNumber), after = text[found.endIndex...].prefix(2)
        func isPart(_ character: Character?) -> Bool { character.map { $0.isLetter || $0.isNumber } == true }
        guard 4...8 ~= found.count, !isPart(after.first),
              !(after.first.map { "-/.:_".contains($0) } == true && isPart(after.dropFirst().first)) else { return nil }
        return found.startIndex..<found.endIndex
    }

    private struct Mark {
        /// Only a value can follow: "=", or ":" after a key.
        var isAssigned = false
        /// "is" or "was", with no ":" after it.
        var isSaid = false
        var isDash = false
        /// "password => password.length" is code, "'password' => 'x'" a setting.
        var needsQuotes = false
    }

    /// Reads on to where the value starts.
    private static func mark(in rest: inout Substring, of text: String, at label: String.Index, isKey: Bool) -> Mark? {
        func isDecoration(_ character: Character) -> Bool { "*`\"'”’".contains(character) || isSpace(character) }
        if !isKey {
            rest = rest.drop(while: isDecoration)
            if rest.first == "(", case let inside = rest.dropFirst().prefix(60).prefix(while: { $0 != ")" && !$0.isNewline }),
               inside.endIndex < text.endIndex, text[inside.endIndex] == ")" {
                rest = text[text.index(after: inside.endIndex)...].drop(while: isDecoration)
            }
            // "for the guest wifi", up to a mark or "is".
            if ["for", "to", "of", "on", "at", "in"].contains(word(rest)) {
                for _ in 0..<7 where !["is", "was"].contains(word(rest)) {
                    var next = rest.prefix(40).prefix { !$0.isWhitespace }
                    if ["-", "–", "—", "->", "→", "=>", "|"].contains(next) { break }
                    while next.last == "*" { next.removeLast() }
                    // "wifi: hunter2" and "wifi:hunter2", but no web address.
                    if let sign = next.firstIndex(where: { $0 == ":" || $0 == "=" }) {
                        if text[sign...].hasPrefix("://") { return nil }
                        rest = text[sign...]
                        break
                    }
                    guard let last = next.last, !".!?;".contains(last) else { return nil }
                    rest = rest.dropFirst(next.count).drop(while: isSpace)
                }
            }
        }
        let verb = ["is", "was"].first { $0 == word(rest) }
        if let verb { rest = rest.dropFirst(verb.count).drop(while: isSpace) }
        let sign = ["==", "::", ":=", "=>", "-->", "->", "→", ":", "=", "-", "–", "—", "|"].first { rest.hasPrefix($0) } ?? ""
        switch sign {
        case "==", "::":
            return nil
        case ":", "=", ":=":
            break
        case _ where verb != nil:
            return Mark(isSaid: true)
        case "=>", "-->", "->", "→":
            break
        case "-", "–", "—":
            guard isSpace(text[text.index(before: rest.startIndex)]),
                  rest.dropFirst().first.map(isSpace) == true else { return nil }
        case "|":
            // A pipe, unless the label stands in a table: in a line that starts
            // with a bar, or right after one.
            let before = text[..<label].reversed().prefix(longest).prefix { !$0.isNewline }
            guard before.last(where: { !isSpace($0) }) == "|" || before.first(where: { !isDecoration($0) }) == "|" else { return nil }
        default:
            return nil
        }
        rest = rest.dropFirst(sign.count)
        return Mark(isAssigned: isKey || sign == "=" || sign == ":=", isDash: ["-", "–", "—"].contains(sign),
                    needsQuotes: sign == "=>" && !isKey)
    }

    private static func valueStart(_ rest: Substring) -> Substring {
        var rest = rest.drop { $0 == "*" || isSpace($0) }
        for _ in 0..<3 where rest.first?.isNewline == true {
            rest = rest.dropFirst().drop { $0 == "*" || isSpace($0) }
        }
        // The first line of a code block names its language.
        guard rest.hasPrefix("```"), let line = rest.prefix(40).firstIndex(where: \.isNewline) else { return rest }
        return rest[line...].dropFirst()
    }

    /// What stands where a value starts: all of it in quotes, else one word.
    private static func read(_ start: Substring, of text: String, after mark: Mark) -> (value: Substring, isQuoted: Bool)? {
        var rest = start
        // A code block, or Python's three quotes, on one line.
        for fence in ["```", "\"\"\""] where rest.hasPrefix(fence) { rest = rest.dropFirst(3) }
        if let closing = rest.first.flatMap({ closings[$0] }) {
            rest = rest.dropFirst()
            let quoted = rest.prefix(longest).prefix { $0 != closing && !$0.isNewline }
            let after = text[quoted.endIndex...]
            // The apostrophe of 'don't-tell' closes nothing.
            if after.first == closing, after.dropFirst().first?.isLetter != true { return (quoted, true) }
        }
        if mark.needsQuotes || rest.first == "<" { return nil }
        var value = rest.prefix(longest).prefix { !$0.isWhitespace && $0 != "\"" }
        // "&next=1" is the next part of a web address, "a&b9" is one password.
        if mark.isAssigned, let next = value.firstMatch(of: nextInAddress) { value = value[..<next.range.lowerBound] }
        while let last = value.last, ".,;:!?)'}]*`".contains(last) { value.removeLast() }
        return (value, false)
    }

    private static func isPassword(_ value: Substring, isAssigned: Bool) -> Bool {
        guard value.count >= 4, !isSwitch(value), !value.contains("://"), !isPlaceholder(value) else { return false }
        if value.contains("(") || value.last == "[", value.prefixMatch(of: call) != nil { return false }
        if value.first == "$", value.prefixMatch(of: variable) != nil { return false }
        if value.allSatisfy({ $0.isLetter || " -/'’".contains($0) }) {
            return isAssigned || isPassphrase(value)
        }
        if isAssigned { return true }
        // "$2.99" and "8-63" are none.
        let digits = value.count(where: \.isNumber)
        guard digits == value.count || digits >= 5 || value.contains(where: \.isLetter) else { return false }
        return value.first?.isNumber != true || value.prefixMatch(of: measure) == nil
    }

    /// "correct-horse-battery-staple", but not "state-of-the-art".
    static func isPassphrase(_ value: Substring) -> Bool {
        let words = value.split(separator: "-")
        return words.count > 3 && words.allSatisfy { $0.count > 2 && $0.allSatisfy(\.isLetter) }
    }

    /// "(required)", "[hidden]", "{{password}}", "your_password" and
    /// "user.password" stand for one.
    private static func isPlaceholder(_ value: Substring) -> Bool {
        guard !value.contains(where: \.isNumber) else { return false }
        return value.first.map { "([{\\".contains($0) } == true
            || value.contains { "._[{(".contains($0) } && labels.contains { value.lowercased().contains($0) }
    }

    /// What a setting about passwords says: "true", "required|min:8".
    static func isSwitch(_ value: Substring) -> Bool {
        ["true", "false", "null", "none", "undefined", "required", "optional", "string"]
            .contains(value.prefix { $0 != "|" }.lowercased())
    }

    /// "my password", "our old wifi password".
    private static func isOwned(_ start: String.Index, in text: String) -> Bool {
        let from = text.index(start, offsetBy: -30, limitedBy: text.startIndex) ?? text.startIndex
        return text[from..<start].lowercased().split { !$0.isLetter }.suffix(3)
            .contains { ["my", "our", "his", "her", "their"].contains($0) }
    }

    private static func isNamePart(_ character: Character) -> Bool {
        character.isLetter || character.isNumber || character == "_" || character == "-"
    }

    private static func isSpace(_ character: Character) -> Bool { character.isWhitespace && !character.isNewline }

    /// The next word, in lowercase; empty when something else comes first.
    private static func word(_ text: Substring) -> String { text.prefix(8).prefix(while: \.isLetter).lowercased() }

    /// "https://marta:hunter2@example.com".
    private static func inAddresses(_ text: String) -> [Range<String.Index>] {
        text.ranges(of: "://").compactMap { mark in
            let host = text[mark.upperBound...].prefix { !$0.isWhitespace && !"/?#\"".contains($0) }
            guard let at = host.lastIndex(of: "@"), let colon = host[..<at].firstIndex(of: ":") else { return nil }
            let start = text.index(after: colon)
            return start < at ? start..<at : nil
        }
    }
}
