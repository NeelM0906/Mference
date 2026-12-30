import Foundation

/// Which site an address belongs to.
enum BrowserSite {
    /// The site's real name in plain letters: "xn--pypal-4ve.com" for a name
    /// that only looks like another, so two sites never read the same.
    static func name(of url: URL?) -> String? {
        guard let url, let host = URLComponents(url: url, resolvingAgainstBaseURL: true)?.encodedHost?.lowercased() else { return nil }
        var name = host.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        if name.hasSuffix(".") { name.removeLast() }
        guard !name.isEmpty, name.utf8.allSatisfy({ $0 > 0x20 && $0 < 0x7F && $0 != UInt8(ascii: "%") }) else { return nil }
        return name
    }

    /// What a permission is given for: "www.shop.example" is "shop.example" to
    /// the person who allowed it.
    static func allowed(by url: URL?) -> String? {
        name(of: url).map(withoutWWW)
    }

    private static func withoutWWW(_ name: String) -> String { name.hasPrefix("www.") ? String(name.dropFirst(4)) : name }

    /// Whether two addresses are run by the same owner, as far as names tell:
    /// "api.shop.example" and "www.shop.example". Only decides whether a held
    /// send is asked about or dropped, never whether it may leave.
    static func isSame(_ a: URL?, _ b: URL?) -> Bool {
        guard let a = name(of: a), let b = name(of: b) else { return false }
        return a == b || owner(of: a) == owner(of: b)
    }

    /// The last two labels, or three under a national suffix ("co.uk").
    private static func owner(of name: String) -> String {
        guard IPAddress(name) == nil else { return name }
        let labels = name.split(separator: ".")
        guard labels.count > 2 else { return name }
        let isNational = labels[labels.count - 1].count == 2 && labels[labels.count - 2].count <= 3
        return labels.suffix(isNational ? 3 : 2).joined(separator: ".")
    }
}
