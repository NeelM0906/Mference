import Foundation

/// Whether pressing a control may commit the person to something. Code
/// decides, never the model: a short list is harmless, and everything else,
/// also what code cannot tell, asks first.
enum BrowserClickRule {
    enum Verdict: Sendable, Hashable {
        /// On the short list: a plain link, search, filter, sort, a tab, the
        /// next page, quantity, add to cart.
        case harmless
        /// Asks every time.
        case asks(Reason)
        /// Places an order. Only the person presses it, whatever they allow.
        case personOnly
    }

    enum Reason: Sendable, Hashable {
        /// Every press asks on a page that takes payment.
        case checkout
        /// The control's words say so ("Book", "Delete").
        case word(String)
        /// Its label or the words on it are harmless, but not both.
        case mismatch
        case unknown
    }

    static func verdict(on control: BrowserControl, page: BrowserPageReading) -> Verdict {
        let names = [control.name] + (control.shownAs.map { [$0] } ?? [])
        let isCheckout = isCheckout(page)
        for name in names.map(plain) {
            if matches(name, orders) || (isCheckout && matches(name, pays)) { return .personOnly }
        }
        if isCheckout { return .asks(.checkout) }
        for name in names.map(plain) {
            if let word = first(name, commits) { return .asks(.word(word)) }
        }
        let fitting = names.count { matches(plain($0), harmless) }
        let isHarmless = switch control.kind {
        case .link: control.isPlainLink == true || fitting == names.count
        case .tab: true
        case .button, .clickable: fitting == names.count
        default: false
        }
        return isHarmless ? .harmless : .asks(fitting > 0 && fitting < names.count ? .mismatch : .unknown)
    }

    /// Whether the page takes payment: its address or heading says so, it has
    /// a card field, or a button that places an order.
    static func isCheckout(_ page: BrowserPageReading) -> Bool {
        let path = page.address.split(separator: "/", omittingEmptySubsequences: false).dropFirst(3).joined(separator: "/")
        if matches(plain(path), [#".*\b(?:checkout|payment|pay|billing|place order|purchase|confirm order|order confirm)\b.*"#]) { return true }
        if matches(plain(page.title), [#"(?:secure )?(?:checkout|payment|billing)\b.*|.*\bcheckout"#]) { return true }
        return page.controls.contains { control in
            control.secret == .card || [control.name, control.shownAs ?? ""].contains { matches(plain($0), orders) }
        }
    }

    /// Lower case, one space between words, signs as spaces but for a lone "+" or "-".
    private static func plain(_ text: String) -> String {
        let folded = text.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: Locale(identifier: "en_US"))
        let trimmed = folded.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "\u{2212}", with: "-")
        if trimmed == "+" || trimmed == "-" { return trimmed }
        return trimmed.split { !$0.isLetter && !$0.isNumber && $0 != "$" && $0 != "£" && $0 != "€" }.joined(separator: " ")
    }

    /// The whole of `name` fits one of `patterns`.
    private static func matches(_ name: String, _ patterns: [String]) -> Bool {
        !name.isEmpty && name.range(of: "^(?:\(patterns.joined(separator: "|")))$", options: .regularExpression) != nil
    }

    private static func first(_ name: String, _ words: [String]) -> String? {
        name.range(of: "\\b(?:\(words.joined(separator: "|")))\\b", options: .regularExpression).map { String(name[$0]) }
    }

    // MARK: Words

    /// Whole names that are harmless. Anything longer or shorter is not:
    /// "Search" is, "Search and book" is not (it is caught by its words too).
    private static let harmless = [
        #"search|find|search (?:for )?[\w ]{1,30}|find (?:a |an )?[\w ]{1,30}"#,
        #"(?:show |clear |reset |more |all )?filters?|apply filters?|filter by [\w ]{1,30}|show (?:\d+ )?results"#,
        #"sort|sort by [\w :]{1,30}"#,
        #"next|previous|prev|next page|previous page|page \d{1,4}|\d{1,4}|load more|show more|see more|more results"#,
        #"(?:increase|decrease)(?: item)? quantity|quantity|\+|-"#,
        #"add (?:[\w ]{1,60} )?to (?:the |my |your )?(?:cart|basket|bag|trolley)"#,
    ]
    /// Places an order wherever it stands.
    private static let orders = [
        // Also with "now", or with the sum: "Place order $24.00".
        #"(?:(?:place|complete|submit|confirm|finish)(?: (?:the|my|your))? (?:order|purchase|payment)|buy(?: it)?(?= now)|order(?= now))(?: now)?(?: (?:for |of |at )?[^a-z]*\d.*)?"#,
        "pay now", "pay with .*", #"pay [^a-z]*\d.*"#, "confirm and pay", "1 click .*", "one click .*",
    ]
    /// Places an order on a page that takes payment.
    private static let pays = [#".*\b(?:pay|buy|order|purchase|confirm|place|complete|book)\b.*"#]
    /// Words that mean sending, promising or deleting something.
    private static let commits = [
        "send", "post", "publish", "share", "reply", "submit", "book", "reserve", "confirm", "delete", "remove", "clear all", "erase", "subscribe",
        "unsubscribe", "pay", "buy", "order", "purchase", "donate", "transfer", "accept", "agree", "approve", "consent", "sign", "register",
        "join", "create", "save", "update", "cancel", "vote", "follow", "like", #"apply(?! filters?\b)"#, "checkout", "check out", "log in", "log out", "upload", "invite", "request",
    ]
}
