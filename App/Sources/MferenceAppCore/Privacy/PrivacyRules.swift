import Foundation

/// A personal detail or a secret, found by an exact rule.
struct PersonalDetail: Sendable, Hashable {
    enum Kind: String, Sendable, Hashable, CaseIterable {
        case password, key, iban, cardNumber, socialSecurityNumber, ipAddress, email, phone, possiblePassword
    }

    var kind: Kind
    var range: Range<String.Index>
}

extension PersonalDetail.Kind {
    /// For the card, and for the model when a call is refused.
    var name: String {
        switch self {
        case .password: "a password"
        case .possiblePassword: "what may be a password"
        case .key: "a key or token"
        case .cardNumber: "a card number"
        case .iban: "a bank account number"
        case .socialSecurityNumber: "a social security number"
        case .ipAddress: "an IP address"
        case .email: "an email address"
        case .phone: "a phone number"
        }
    }

    /// Refused, never asked about, also when the person typed it.
    var neverLeaves: Bool {
        switch self {
        case .password, .key, .cardNumber: true
        case .iban, .socialSecurityNumber, .ipAddress, .email, .phone, .possiblePassword: false
        }
    }
}

/// The exact rules: always on, no model. Checksums and shapes only, so they
/// know nothing of names, addresses or dates, and miss a phone number that has
/// neither a country code, nor nine or more digits with a leading 0, nor the
/// American 3-3-4 shape. Signs that hide a detail are looked through
/// (`PlainText`), encodings are not: decode web addresses and JSON first.
enum PrivacyRules {
    /// The details in `text`, in order, never overlapping. Earlier rules in
    /// `findPlain` take precedence when two match the same characters.
    static func find(in text: String, _ mention: Passwords.Mention? = nil) -> [PersonalDetail] {
        let plain = PlainText(text)
        return findPlain(in: plain.text, mention).map { PersonalDetail(kind: $0.kind, range: plain.original($0.range)) }
    }

    /// Takes `PlainText`'s text only: every reader below compares characters.
    /// `mention`: what the whole call speaks of, when `text` is a part of one.
    private static func findPlain(in text: String, _ mention: Passwords.Mention?) -> [PersonalDetail] {
        var numbers = DigitGroups(text)
        var found: [PersonalDetail] = []
        add(Passwords.find(in: text), .password, to: &found)
        add(KeyFormats.find(in: text), .key, to: &found)
        // Before cards: 16 digits inside one can pass for a card's.
        add(ibans(in: text), .iban, to: &found)
        add(cardNumbers(in: numbers), .cardNumber, to: &found)
        add(socialSecurityNumbers(in: numbers), .socialSecurityNumber, to: &found)
        add(ipAddresses(in: text), .ipAddress, to: &found)
        // Before the kinds that a person may have typed: "my password is
        // Kettle@home.blue".
        let mention = mention ?? Passwords.Mention(in: [text])
        if mention.password || mention.pass { add(Passwords.afterName(in: text), .possiblePassword, to: &found) }
        add(emails(in: text), .email, to: &found)
        numbers.take(found.map(\.range))
        add(phones(in: numbers), .phone, to: &found)
        add(Passwords.mayBe(in: text, mention), .possiblePassword, to: &found)
        return found
    }

    /// Adds the ranges that overlap nothing found before, and keeps the order.
    /// Goes through both lists once: a page may hold thousands of details.
    private static func add(_ ranges: [Range<String.Index>], _ kind: PersonalDetail.Kind, to found: inout [PersonalDetail]) {
        var earlier = found[...]
        var end: String.Index?
        var new: [PersonalDetail] = []
        for range in ranges.sorted(by: { $0.lowerBound < $1.lowerBound }) {
            earlier = earlier.drop { $0.range.upperBound <= range.lowerBound }
            guard earlier.first?.range.overlaps(range) != true, end.map({ $0 <= range.lowerBound }) ?? true else { continue }
            new.append(PersonalDetail(kind: kind, range: range))
            end = range.upperBound
        }
        found = (found + new).sorted { $0.range.lowerBound < $1.range.lowerBound }
    }

    // MARK: Card numbers

    private static func cardNumbers(in numbers: DigitGroups) -> [Range<String.Index>] {
        nonOverlapping(numbers) { start in
            // No card starts with 0, 1 or 7.
            guard let first = numbers.groups[start].digits.first, ![0, 1, 7].contains(first) else { return nil }
            return numbers.windows(from: start, digits: 12...19).last { window in
                let lengths = numbers.groups[window].map(\.digits.count)
                // 0.4111111111111111 is a fraction.
                if window.count == 1, numbers.groups[start].join == "." { return false }
                return (lengths.allSatisfy { $0 >= 3 } || Set(lengths).count == 1)
                    && isCard(numbers.digits(window)) && !isEvenList(numbers.groups[window].map(\.digits))
            }
        }
    }

    /// "4060 4070 4080 4090" or "30 32 34 36": models and sizes, one step apart.
    private static func isEvenList(_ groups: [ArraySlice<UInt8>]) -> Bool {
        guard groups.count > 2, groups.allSatisfy({ $0.count <= 6 }) else { return false }
        let values = groups.map { $0.reduce(0) { $0 * 10 + Int($1) } }
        let steps = Set(zip(values, values.dropFirst()).map { $1 - $0 })
        return steps.count == 1 && steps != [0]
    }

    static func isCard(_ digits: [UInt8]) -> Bool {
        guard digits.count >= 12 else { return false }
        let prefix = digits.prefix(4).reduce(0) { $0 * 10 + Int($1) }
        let known = switch prefix {
        case 4000...4999: [13, 16, 19].contains(digits.count)                                // Visa
        case 5100...5599, 2221...2720: digits.count == 16                                    // Mastercard
        case 3400...3499, 3700...3799: digits.count == 15                                    // American Express
        case 3000...3059, 3095, 3600...3699, 3800...3999: digits.count >= 14                 // Diners Club
        case 3528...3589, 6011, 6440...6599, 6200...6299, 8100...8199: digits.count >= 16    // JCB, Discover, UnionPay
        case 2200...2204, 6000...6099, 8200...8299: digits.count >= 16                       // Mir, RuPay
        case 5019, 5060...5099, 6362, 6363, 9792: digits.count >= 16                         // Dankort, Verve, Elo, Troy
        case 5018, 5020, 5038, 5893, 6304, 6759, 6761...6763: true                           // Maestro
        default: false
        }
        guard known else { return false }
        let sum = digits.reversed().enumerated().reduce(0) { sum, item in
            let value = Int(item.element) * (item.offset % 2 == 1 ? 2 : 1)
            return sum + (value > 9 ? value - 9 : value)
        }
        return sum % 10 == 0
    }

    // MARK: IBANs

    /// Characters in an IBAN, by country (SWIFT's IBAN registry).
    private static let ibanLengths: [String: Int] = [
        "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16, "BG": 22, "BH": 22, "BI": 27, "BR": 29,
        "BY": 28, "CH": 21, "CR": 22, "CY": 28, "CZ": 24, "DE": 22, "DJ": 27, "DK": 18, "DO": 28, "EE": 20, "EG": 29,
        "ES": 24, "FI": 18, "FK": 18, "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23, "GL": 18, "GR": 27, "GT": 28,
        "HN": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30, "KW": 30, "KZ": 20,
        "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21, "LY": 25, "MC": 27, "MD": 24, "ME": 22, "MK": 19,
        "MN": 20, "MR": 27, "MT": 31, "MU": 30, "NI": 28, "NL": 18, "NO": 15, "OM": 23, "PK": 24, "PL": 28, "PS": 29,
        "PT": 25, "QA": 29, "RO": 24, "RS": 22, "RU": 33, "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24,
        "SM": 27, "SO": 23, "ST": 25, "SV": 28, "TL": 23, "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20,
        "YE": 30,
    ]

    private static func ibans(in text: String) -> [Range<String.Index>] {
        var found: [Range<String.Index>] = []
        var previous: Character?
        for index in text.indices {
            defer { previous = text[index] }
            guard text[index].isASCII, text[index].isLetter, previous.map(isWordCharacter) != true,
                  found.last.map({ index >= $0.upperBound }) ?? true, let end = ibanEnd(in: text, from: index) else { continue }
            found.append(index..<end)
        }
        return found
    }

    private static func ibanEnd(in text: String, from start: String.Index) -> String.Index? {
        guard let length = ibanLengths[text[start...].prefix(2).uppercased()] else { return nil }
        var characters: [Character] = []
        var index = start
        while index < text.endIndex, characters.count < length {
            let character = text[index]
            if character.isASCII, character.isLetter || character.isNumber {
                characters.append(character)
            } else if characters.count < 4 || !(character == " " || character == "\u{A0}" || character == "-") {
                return nil
            }
            index = text.index(after: index)
        }
        guard characters.count == length, characters[2...3].allSatisfy(\.isNumber),
              index == text.endIndex || !isWordCharacter(text[index]) else { return nil }
        // Moved to the end, the country and check digits make the whole 1 modulo 97.
        let remainder = (characters[4...] + characters[..<4]).reduce(0) { remainder, character in
            let value = character.hexDigitValue ?? Int(character.uppercased().utf8.first!) - 55
            return (remainder * (value > 9 ? 100 : 10) + value) % 97
        }
        return remainder == 1 ? index : nil
    }

    // MARK: Social security numbers

    private static func socialSecurityNumbers(in numbers: DigitGroups) -> [Range<String.Index>] {
        nonOverlapping(numbers) { start in
            numbers.windows(from: start, digits: 9...9).first { window in
                let groups = numbers.groups[window]
                let digits = numbers.digits(window)
                switch groups.map(\.digits.count) {
                case [3, 2, 4]:
                    let joins = numbers.joins(window)
                    guard joins[0] == joins[1], joins[0].count == 1, !numbers.isPartOfLonger(window) else { return false }
                case [9]:
                    guard saysSocialSecurity(before: groups[start].range.lowerBound, in: numbers.text) else { return false }
                default:
                    return false
                }
                // Never given out: 000, 666 and 900 up, group 00, serial 0000.
                return digits[0] != 9 && digits[0...2] != [0, 0, 0] && digits[0...2] != [6, 6, 6]
                    && digits[3...4] != [0, 0] && digits[5...8] != [0, 0, 0, 0]
            }
        }
    }

    /// Nine digits in a row are one only when the words before them say so.
    private static func saysSocialSecurity(before index: String.Index, in text: String) -> Bool {
        let words = Self.words(before: index, in: text)
        return words.suffix(3).contains("ssn") || words.suffix(4).joined(separator: " ").contains("social security")
    }

    /// The words in the 30 characters before `index`, in lowercase.
    private static func words(before index: String.Index, in text: String) -> [String] {
        let start = text.index(index, offsetBy: -30, limitedBy: text.startIndex) ?? text.startIndex
        return text[start..<index].lowercased().split { !$0.isLetter }.map(String.init)
    }

    // MARK: IP addresses

    /// Addresses on the public internet. Those that every home or Mac has
    /// (192.168.1.1, 127.0.0.1, fe80::1) say nothing about a person.
    private static func ipAddresses(in text: String) -> [Range<String.Index>] {
        text.split { !($0.isASCII && $0.isHexDigit || $0 == "." || $0 == ":") }.flatMap { part in
            // A dot ends an IPv6 address ("2600::1." and "2600::1.443"), and a
            // colon an IPv4 one ("203.0.113.7:8080", "ip:203.0.113.7").
            part.split(separator: ".").compactMap { ipv6($0, in: text) } + part.split(separator: ":").compactMap { ipv4($0, in: text) }
        }
    }

    private static func ipv4(_ piece: Substring, in text: String) -> Range<String.Index>? {
        var address = piece
        while address.last == "." { address.removeLast() }
        guard isPublicIPv4(address), isApart(address, in: text) else { return nil }
        // "tool-1.2.3.4" is a version.
        return address.startIndex > text.startIndex && text[text.index(before: address.startIndex)] == "-"
            ? nil : address.startIndex..<address.endIndex
    }

    private static func ipv6(_ piece: Substring, in text: String) -> Range<String.Index>? {
        var address = piece
        if !address.hasSuffix("::"), address.last == ":" { address.removeLast() }
        for _ in 0..<4 {
            if isPublicIPv6(address), isApart(address, in: text) { return address.startIndex..<address.endIndex }
            // What stands before a colon may be a label or its end: "node:",
            // "IPv6:", "db1:", the "log:12:" of a search in files. A whole
            // "fd00:" is the start of an address at home.
            guard let colon = address.firstIndex(of: ":") else { return nil }
            let first = address[..<colon]
            if first.count == 4, ["fc", "fd", "fe", "ff"].contains(first.prefix(2).lowercased()), isApart(first, in: text) { return nil }
            address = address[address.index(after: colon)...]
        }
        return nil
    }

    /// Whether no letter or digit touches it: "v1.2.3.4" is a version.
    private static func isApart(_ part: Substring, in text: String) -> Bool {
        (part.startIndex == text.startIndex || !isWordCharacter(text[text.index(before: part.startIndex)]))
            && (part.endIndex == text.endIndex || !isWordCharacter(text[part.endIndex]))
    }

    private static func isPublicIPv4(_ text: Substring) -> Bool {
        let parts = text.split(separator: ".", omittingEmptySubsequences: false)
        let bytes = parts.compactMap { $0.count <= 3 ? UInt8($0) : nil }
        guard parts.count == 4, bytes.count == 4, zip(parts, bytes).allSatisfy({ $0 == String($1) }) else { return false }
        switch (bytes[0], bytes[1]) {
        case (0, _), (10, _), (127, _), (169, 254), (172, 16...31), (192, 168), (224..., _): return false
        default: return true
        }
    }

    private static func isPublicIPv6(_ text: Substring) -> Bool {
        guard (4...39).contains(text.utf8.count) else { return false }
        var address = in6_addr()
        guard inet_pton(AF_INET6, String(text), &address) == 1 else { return false }
        let first = withUnsafeBytes(of: address) { $0[0] }
        // 2000::/3 is all that is given out for the public internet, so the
        // "a::b" of a program is none.
        return first & 0xE0 == 0x20
    }

    // MARK: Emails

    private static func emails(in text: String) -> [Range<String.Index>] {
        PrivateText.emails(in: text).compactMap { email in
            // "react@18.2.0" is a version and "logo@2x.png" a picture.
            guard let ending = email.address.split(separator: ".").last, ending.count >= 2,
                  ending.hasPrefix("xn--") || ending.allSatisfy(\.isLetter),
                  email.address.firstMatch(of: /@[1-4]x\.[a-z]+$/) == nil else { return nil }
            return email.range
        }
    }

    // MARK: Phone numbers

    private static func phones(in numbers: DigitGroups) -> [Range<String.Index>] {
        nonOverlapping(numbers) { start in
            guard !numbers.groups[start].isTaken else { return nil }
            var begin = numbers.groups[start].range.lowerBound
            var before = numbers.character(before: begin)
            var hasBracket = false
            if before == "(" {
                hasBracket = true
                begin = numbers.text.index(before: begin)
                before = numbers.character(before: begin)
            }
            let hasPlus = before == "+"
            if hasPlus { begin = numbers.text.index(before: begin) }
            let windows = numbers.windows(from: start, digits: 8...17).filter { window in
                let digits = numbers.digits(window)
                let isInternational = hasPlus && Self.isInternational(digits)
                guard isInternational || isNational(digits, numbers.groups[window].map(\.digits), hasBracket: hasBracket),
                      !numbers.groups[window].contains(where: \.isTaken), !numbers.isPartOfLonger(window) else {
                    return false
                }
                if isInternational { return true }
                if let before, isWordCharacter(before) || before.unicodeScalars.contains(where: {
                    $0.properties.generalCategory == .currencySymbol
                }) { return false }
                if window.count == 1, !hasBracket, isPartOfName(numbers.groups[start].range, in: numbers) { return false }
                // 1.6180339887 is a decimal.
                if window.count == 2, numbers.joins(window) == ["."], numbers.groups[start].digits.count == 1 { return false }
                return !words(before: numbers.groups[start].range.lowerBound, in: numbers.text).suffix(2).contains("isbn")
            }
            // The longest one that has a phone number's shape, but not with a
            // year that stands after it.
            guard var window = windows.last else { return nil }
            let end = numbers.groups[window.upperBound - 1]
            if let shorter = windows.dropLast().last, shorter.upperBound == window.upperBound - 1, end.digits.count == 4,
               end.digits.starts(with: [2, 0, 2]) || end.digits.starts(with: [2, 0, 3]), end.join?.allSatisfy(\.isWhitespace) == true {
                window = shorter
            }
            return (window, begin)
        }
    }

    /// After "+": a country code, then the rest. +1 always has ten more digits.
    private static func isInternational(_ digits: [UInt8]) -> Bool {
        switch digits[0] {
        case 0: false
        case 1: digits.count == 11
        default: (8...15).contains(digits.count)
        }
    }

    private static func isNational(_ digits: [UInt8], _ groups: [ArraySlice<UInt8>], hasBracket: Bool) -> Bool {
        if digits[0] == 0 {
            // 00 and a country code, or 0 and an area code. A lone 0 starts a
            // decimal or an ISBN, unless it stands in brackets.
            if digits[1] == 0 { return digits[2] != 0 && (10...17).contains(digits.count) }
            guard groups[0].count > 1 || hasBracket else { return false }
            return ((groups.count > 1 ? 9 : 10)...11).contains(digits.count)
        }
        // American: 3-3-4, whatever is written together, with or without a 1.
        let hasCountry = digits[0] == 1
        guard digits.count == (hasCountry ? 11 : 10), digits[hasCountry ? 1 : 0] >= 2 else { return false }
        var ends = Set<Int>()
        var total = hasCountry ? -1 : 0
        for group in groups.dropLast() {
            total += group.count
            ends.insert(total)
        }
        return ends.isSubset(of: [0, 3, 6])
    }

    /// Digits in a file name, a web address's path or a longer code.
    private static func isPartOfName(_ range: Range<String.Index>, in numbers: DigitGroups) -> Bool {
        if let before = numbers.character(before: range.lowerBound), "/-.".contains(before) { return true }
        guard let after = numbers.character(at: range.upperBound) else { return false }
        if isWordCharacter(after) || "/-".contains(after) { return true }
        let next = numbers.character(at: numbers.text.index(after: range.upperBound))
        return after == "." && next.map(isWordCharacter) == true
    }

    // MARK: Shared

    private static func isWordCharacter(_ character: Character) -> Bool {
        character.isLetter || character.isNumber || character == "_"
    }

    /// Tries `match` at each group in turn, going on after each find.
    private static func nonOverlapping(_ numbers: DigitGroups,
                                       _ match: (Int) -> Range<Int>?) -> [Range<String.Index>] {
        nonOverlapping(numbers) { start in match(start).map { ($0, numbers.range($0).lowerBound) } }
    }

    private static func nonOverlapping(_ numbers: DigitGroups,
                                       _ match: (Int) -> (Range<Int>, String.Index)?) -> [Range<String.Index>] {
        var found: [Range<String.Index>] = []
        var start = 0
        while start < numbers.groups.count {
            if let (window, begin) = match(start) {
                found.append(begin..<numbers.range(window).upperBound)
                start = window.upperBound
            } else {
                start += 1
            }
        }
        return found
    }
}
