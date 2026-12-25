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
        name(of: url).map { $0.hasPrefix("www.") ? String($0.dropFirst(4)) : $0 }
    }
}
