import Foundation

/// An HTTP 200 can still be an interstitial. Inspect the extracted text
/// before excerpt selection so the query cannot turn a notice into evidence.
enum WebEvidence {
    private static let notices = [
        "verify you are human", "verify that you are human", "please verify you are human",
        "please confirm you are human", "confirm you are human", "checking if the site connection is secure",
        "performing a security check", "verification successful", "please stand by while we verify",
        "please verify that you are human", "checking your browser", "performing security verification",
        "please complete the captcha", "please enable cookies", "please enable javascript",
        "enable javascript and cookies to continue", "you need to enable javascript to run this app",
        "this site requires javascript", "sorry, you have been blocked", "you have been blocked",
        "you don't have permission to access", "our systems have detected unusual traffic",
        "sign in to continue", "log in to continue", "subscribe to continue reading",
        "please accept cookies", "accept cookies to continue", "before you continue to ",
        "we use cookies", "we and our partners use cookies", "this site uses cookies",
        "this website uses cookies", "we value your privacy", "we respect your privacy",
    ]
    private static let controls: Set<String> = [
        "accept all", "reject all", "accept all cookies", "reject all cookies", "manage preferences",
        "cookie settings", "manage cookies", "privacy policy", "more options", "learn more",
        "accept", "reject", "i agree", "agree and continue", "customize", "continue",
    ]
    private static let headings: Set<String> = [
        "access denied", "403 forbidden", "403 access denied", "just a moment", "attention required",
        "security check", "are you a robot", "captcha", "cookie consent", "too many requests",
    ]

    private static func normalized(_ value: Substring) -> String {
        String(value.prefix(240)).lowercased()
            .trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
    }

    /// A title about privacy or a paragraph mentioning a CAPTCHA is not
    /// enough. Look for a wall at the start, preserving reporting after it.
    static func readable(_ text: String, title: String?) -> String? {
        guard let first = text.firstIndex(where: { !$0.isWhitespace }) else { return nil }
        let heading = normalized((title ?? "")[...])
        let wallTitle = headings.contains(heading) || heading.hasPrefix("attention required! | cloudflare")
        var rest = text[first...]
        var removed = false
        while !rest.isEmpty {
            let end = rest.firstIndex(where: \.isNewline) ?? rest.endIndex
            let line = normalized(rest[..<end])
            let notice = headings.contains(line) || notices.contains(where: line.hasPrefix)
            let diagnostic = (removed || wallTitle) && (line.hasPrefix("ray id:") || line.hasPrefix("request id:")
                || line.hasPrefix("cloudflare ray id:") || line.hasPrefix("performance & security by cloudflare")
                || line.contains("needs to review the security of your connection"))
            if diagnostic { return nil }
            if !notice && !((removed || wallTitle) && controls.contains(line)) { break }
            removed = true
            rest = rest[end...].drop(while: \.isWhitespace)
        }
        guard !rest.isEmpty else { return nil }
        // A challenge may have diagnostic text (request ID, browser, etc.)
        // following its prompt. A normal article title is left alone.
        if wallTitle && (removed || heading == "just a moment" || heading.hasPrefix("attention required! | cloudflare")) {
            return nil
        }
        return removed ? String(rest) : text
    }
}

/// Optional SearXNG metadata. Malformed or non-string values must neither
/// invalidate the result nor insert arbitrary text into the date label.
struct WebPublicationDay: Decodable {
    let day: String?

    init(from decoder: Decoder) throws {
        let value = try? decoder.singleValueContainer().decode(String.self)
        let prefix = String((value ?? "").prefix(10))
        let format = Date.ISO8601FormatStyle().year().month().day()
        if let date = try? format.parse(prefix), format.format(date) == prefix {
            day = prefix
        } else {
            day = nil
        }
    }
}
