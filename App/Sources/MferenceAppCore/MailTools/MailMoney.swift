import Foundation

/// An amount as a mail writes it. Kept in `Decimal`, so sums are exact.
struct MailMoney: Sendable, Hashable {
    /// "USD" when the mail says so; "$" when it writes only the sign, which
    /// several countries share. The two are never added up.
    var currency: String
    var amount: Decimal

    /// "$12.99", "9.99 EUR".
    var text: String {
        let number = Self.text(amount, currency: currency)
        return currency.count == 1 ? currency + number : "\(number) \(currency)"
    }

    static func text(_ amount: Decimal, currency: String) -> String {
        let digits = noCents.contains(currency) ? 0 : 2
        return amount.formatted(.number.precision(.fractionLength(digits)).locale(Locale(identifier: "en_US")))
    }

    private static let noCents: Set<String> = ["JPY", "KRW", "¥", "₩"]
    private static let codes = "USD|EUR|GBP|CAD|AUD|NZD|CHF|JPY|INR|SEK|NOK|DKK|PLN|CZK|HUF|BRL|MXN|SGD|HKD|KRW|ZAR|TRY|ILS|AED"
    private static let signs = ["US$": "USD", "CA$": "CAD", "C$": "CAD", "A$": "AUD", "AU$": "AUD", "NZ$": "NZD",
                                "HK$": "HKD", "S$": "SGD", "R$": "BRL", "MX$": "MXN", "€": "EUR", "£": "GBP",
                                "₹": "INR", "$": "$", "¥": "¥", "₩": "₩"]

    /// Every amount in `text` that has a currency, in order. A number alone is
    /// not money, and neither is what comes off ("-$5"). Nil when a currency
    /// is not known, or could belong to the number before it or after it.
    static func all(in text: String) -> [MailMoney]? {
        let whole = NSRange(text.startIndex..., in: text)
        var found: [MailMoney] = []
        for match in pattern.matches(in: text, range: whole) {
            func group(_ name: String) -> String? {
                Range(match.range(withName: name), in: text).map { String(text[$0]) }
            }
            guard group("next") == nil, let digits = group("a") ?? group("b"), let amount = value(digits),
                  let written = group("code") ?? group("before") ?? group("after") else { return nil }
            let currency = signs[written] ?? written
            // "USD 10.00 EUR 9.20": the second is the next amount's.
            if let before = group("before"), let code = group("code"), !isSame(signs[before] ?? before, code) { return nil }
            // "NT$": another dollar.
            guard currency.count == 1 || !currency.contains("$") else { return nil }
            found.append(MailMoney(currency: currency, amount: amount))
        }
        return found
    }

    /// The same amount, as far as the mails say: "$" may be the other's dollar.
    func mayBe(_ other: MailMoney) -> Bool {
        amount == other.amount && Self.isSame(currency, other.currency)
    }

    private static func isSame(_ one: String, _ other: String) -> Bool {
        let meanings = ["$": ["USD", "CAD", "AUD", "NZD", "HKD", "SGD", "MXN"], "¥": ["JPY", "CNY"], "₩": ["KRW"]]
        return one == other || meanings[one]?.contains(other) == true || meanings[other]?.contains(one) == true
    }

    /// "EUR", or the letters of "US$".
    static func isCurrency(_ letters: String) -> Bool {
        signs[letters + "$"] != nil || codes.split(separator: "|").contains { $0 == letters }
    }

    /// Bounded in every part: a mail can hold any text, and a search cannot be
    /// stopped.
    private static let pattern: NSRegularExpression = {
        let number = #"(?:\d{1,3}(?:[.,\u00A0\u202F’' ]\d{3}){1,3}(?:[.,]\d{1,2})?|\d{1,9}(?:[.,]\d{1,2})?)(?![.,]?\d)"#
        let sign = #"(?:(?<![A-Za-z])[A-Z]{1,3})?\$|[€£₹¥₩]"#
        return ChargeReader.compiled("(?<![-\u{2212}])(?<before>\(sign)|\\b(?:\(codes))\\b)\\s?(?<a>\(number))(?:\\s?(?<code>\(codes))\\b)?"
            + "|(?<![\\w.,/\u{2212}-])(?<b>\(number))\\s?(?<after>[€£]|(?:\(codes))\\b)(?<next>\\s?\\d)?", [])
    }()

    /// "1.299,00", "1,299.00" and "12,5": a last group of one or two digits
    /// is cents, a group of three is thousands.
    static func value(_ digits: String) -> Decimal? {
        let groups = digits.split { !$0.isNumber }
        guard let last = groups.last else { return nil }
        let cents = groups.count > 1 && last.count < 3 ? last : ""
        let whole = (cents.isEmpty ? groups[...] : groups.dropLast()).joined()
        return Decimal(string: whole + (cents.isEmpty ? "" : ".\(cents)"), locale: Locale(identifier: "en_US_POSIX"))
    }
}
