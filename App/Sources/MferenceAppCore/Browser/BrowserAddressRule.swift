import Foundation

/// Which addresses the browser may open at all, whoever asks.
struct BrowserAddressRule: Sendable {
    /// Why an address stays closed, in words for the model.
    enum Refusal: Error, Sendable, Hashable {
        case notAWebPage, hidesItsSite, notPublic, notEncrypted, tooLong
        /// The site's owner does not allow agents, or has not been asked.
        case notWithTheAgent(String)
        case notFound(String)

        var message: String {
            switch self {
            case .notAWebPage: "Only web addresses that start with https:// can be opened."
            case .hidesItsSite: "The address has a name or password in front of the site, which can hide where it leads. It was not opened."
            case .notPublic: "The address is on this Mac or the local network, which the browser never opens."
            case .notEncrypted: "The address starts with http://, so anyone on the way could read or change the page. Try the same address with https://."
            case .tooLong: "The address is too long to open."
            case .notWithTheAgent(let site): "Mference does not use \(site) for the person. They can open it themself in their own browser."
            case .notFound(let site): "There is no site called \(site)."
            }
        }
    }

    /// Sites whose terms bar agents, or that nobody has cleared yet (spec, N1
    /// and N2). Their subdomains count too.
    static let notWithTheAgent = ["doordash.com", "amazon.com"]

    /// No site needs a longer address, and a page could fill the memory with one.
    static let longest = 32_000

    var isAllowedHost: @Sendable (String) -> Bool
    var resolve: HostPolicy.Resolver
    /// True only in tests, whose pages are on this Mac and not encrypted.
    var isForPagesOnThisMac = false

    /// The app's rule. Tests of real pages pass their own, for this Mac.
    static let shipped = BrowserAddressRule(isAllowedHost: HostPolicy.isAllowedHost, resolve: HostPolicy.systemResolver)

    /// Every address `HostPolicy` calls local by its own look. One pattern
    /// each: these rules know no "or".
    static let localRules: String = {
        let part = "[0-9]+", names = HostPolicy.localSuffixes.map { "[^/]*" + $0.replacingOccurrences(of: ".", with: #"\."#) }
        // The first numbers of an address that is not public, as in `IPAddress.isPublic`.
        let starts = ["0", "10", "127", "22[4-9]", "23[0-9]", "24[0-9]", "25[0-5]"].map { [$0, part, part, part] }
            + [["100", "6[4-9]"], ["100", "[7-9][0-9]"], ["100", "1[01][0-9]"], ["100", "12[0-7]"], ["169", "254"], ["172", "1[6-9]"], ["172", "2[0-9]"], ["172", "3[01]"],
               ["192", "168"], ["198", "1[89]"]].map { $0 + [part, part] }
            + [["192", "0", "0"], ["192", "0", "2"], ["192", "88", "99"], ["198", "51", "100"], ["203", "0", "113"]].map { $0 + [part] }
        // A name of one word, such as "router" or "localhost", and an IPv6 address.
        let hosts = [#"[^./:@]+"#, #"\[[^/]*\]"#] + names + starts.map { $0.joined(separator: #"\."#) }
        let rules = hosts.map { host in
            ToolJSON.object(["trigger": .object(["url-filter": .string("^[a-z]+://([^/]*@)?\(host)\\.?[:/]")]), "action": .object(["type": .string("block")])])
        }
        return ToolJSON.array(rules).canonicalText
    }()

    /// Everything that can be told from the address alone.
    func refusal(for url: URL) -> Refusal? {
        guard let scheme = url.scheme?.lowercased(), scheme == "https" || scheme == "http", let site = BrowserSite.name(of: url) else {
            return .notAWebPage
        }
        if url.absoluteString.utf8.count > Self.longest { return .tooLong }
        if url.user != nil || url.password != nil { return .hidesItsSite }
        if let owner = Self.notWithTheAgent.first(where: { site == $0 || site.hasSuffix("." + $0) }) { return .notWithTheAgent(owner) }
        guard isAllowedHost(site) else { return .notPublic }
        return scheme == "https" || isForPagesOnThisMac ? nil : .notEncrypted
    }

    /// The same, and that the name leads to public addresses only.
    func check(_ url: URL) async throws(Refusal) {
        if let refusal = refusal(for: url) { throw refusal }
        let site = BrowserSite.name(of: url)!
        guard IPAddress(site) == nil else { return }
        guard let addresses = try? await resolve(site), !addresses.isEmpty else { throw .notFound(site) }
        guard addresses.allSatisfy({ isAllowedHost($0.description) }) else { throw .notPublic }
    }
}
