import Foundation

/// How a sender lets people leave its list, from the headers of one message
/// (RFC 2369, RFC 8058).
enum UnsubscribeWay: Sendable, Hashable {
    /// One web request with a fixed text does it (RFC 8058).
    case oneClick(URL)
    /// The sender wants an email at this address.
    case message(to: String)
    /// Only a web page, where the person has to do something.
    case page(URL)

    /// Nil when the message names no way. `List-Unsubscribe-Post` is what
    /// makes a web address a one-click one: requesting any other address
    /// could do anything, or nothing. `allowsOneClick` false: the request
    /// could go to somebody other than the sender.
    init?(headers: MailHeaders, allowsOneClick: Bool) {
        let fields = headers.all("list-unsubscribe"), posts = headers.all("list-unsubscribe-post")
        let addresses = fields.flatMap { Self.addresses(in: MailMessageParser.decodeHeader($0)) }
        let pages = addresses.compactMap { Self.webAddress($0) }
        // A genuine message has one of each. A second one may have been added
        // later, so none is chosen.
        if allowsOneClick, fields.count == 1, posts.count == 1,
           posts[0].filter({ !$0.isWhitespace }).lowercased() == "list-unsubscribe=one-click",
           let page = pages.first(where: { $0.scheme == "https" }) {
            self = .oneClick(page)
        } else if let address = addresses.lazy.compactMap(Self.mailAddress).first {
            self = .message(to: address)
        } else if let page = pages.first {
            self = .page(page)
        } else {
            return nil
        }
    }

    /// The addresses between angle brackets, in the sender's order. Blanks
    /// inside them come from folding a long header (RFC 2369, 2).
    private static func addresses(in field: String) -> [String] {
        field.matches(of: /<([^<>]{1,4000})>/).map { $0.output.1.filter { !$0.isWhitespace } }
    }

    /// By its text alone. "127.0.0.%31" is this Mac, written so that a check
    /// of the text can miss it.
    static func isPublic(_ url: URL) -> Bool {
        WebAllowlist.isWebURL(url) && url.host(percentEncoded: true)?.contains("%") == false
    }

    private static func webAddress(_ text: String) -> URL? {
        guard let url = URL(string: text), isPublic(url) else { return nil }
        guard let scheme = url.scheme, scheme != scheme.lowercased() else { return url }
        return URL(string: scheme.lowercased() + text.dropFirst(scheme.count))
    }

    private static func mailAddress(_ text: String) -> String? {
        guard text.lowercased().hasPrefix("mailto:") else { return nil }
        let address = text.dropFirst(7).prefix { $0 != "?" }
        let plain = String(address).removingPercentEncoding ?? String(address)
        return AppleMailSender.isPlausibleAddress(plain) ? plain : nil
    }
}
