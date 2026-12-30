import Foundation

/// One entry of Have I Been Pwned's public list of breaches
/// (haveibeenpwned.com/API/v3, "The breach model").
struct Breach: Sendable, Hashable, Decodable {
    var title: String
    var domain: String
    /// "2013-10-04"; the list does not always know the day.
    var date: String
    var exposed: [String]
    var isVerified: Bool
    var isFabricated: Bool
    /// A list used for sending spam, not a service that lost data.
    var isSpamList: Bool
    /// That somebody had an account there can itself be private: never named
    /// in a chat.
    var isSensitive: Bool

    /// It names a service that lost data, so it can be compared.
    var isAboutAService: Bool { !domain.isEmpty && !isFabricated && !isSpamList }

    enum CodingKeys: String, CodingKey {
        case title = "Title", domain = "Domain", date = "BreachDate", exposed = "DataClasses"
        case isVerified = "IsVerified", isFabricated = "IsFabricated", isSpamList = "IsSpamList"
        case isSensitive = "IsSensitive"
    }
}

/// Downloads the list, the same request for everyone: it says nothing about
/// the person, and the comparison happens on this Mac. The list may not be
/// passed on, so it is not kept in the app or on disk, only until tomorrow
/// in memory.
actor BreachList {
    static let address = URL(string: "https://haveibeenpwned.com/api/v3/breaches")!
    /// Shown with every result, as the licence (CC BY 4.0) asks.
    static let home = URL(string: "https://haveibeenpwned.com")!
    static let credit = "Have I Been Pwned"
    static let maximumBytes = 16_000_000

    private let fetch: @Sendable (URL) async throws -> Data
    private var kept: (breaches: [Breach], at: Date)?

    /// `fetch`: tests pass a made-up list.
    init(fetch: @escaping @Sendable (URL) async throws -> Data = BreachList.download) {
        self.fetch = fetch
    }

    static func download(_ url: URL) async throws -> Data {
        let allowlist = WebAllowlist()
        allowlist.allowPage(url)
        let (data, _) = try await client(allowlist).get(url, accept: "application/json")
        // Cut off, it would look like a shorter list.
        guard data.count < maximumBytes else { throw WebError.tooLarge }
        return data
    }

    /// The source asks that a request names the app it comes from, and does
    /// not pose as another.
    static func client(_ allowlist: WebAllowlist) -> WebHTTP {
        WebHTTP(allowlist: allowlist, maxBytes: maximumBytes, timeout: 30, userAgent: "Mference")
    }

    func breaches(now: Date = .now, mayStillStart: @Sendable () async -> Bool = { true }) async throws -> [Breach] {
        if let kept, now.timeIntervalSince(kept.at) < 86_400 { return kept.breaches }
        guard await mayStillStart(), !Task.isCancelled else { throw CancellationError() }
        let breaches = try JSONDecoder().decode([Breach].self, from: try await fetch(Self.address))
        guard !breaches.isEmpty else { throw WebError.noReadableText }
        kept = (breaches, now)
        return breaches
    }
}

/// Which services seen in the person's mail are on the list.
enum LeakCheck {
    /// A service, by the domain it writes from.
    struct Service: Sendable, Hashable {
        var domain: String
        /// The first mail from it; nil for the person's own mail provider.
        var firstSeen: Date?
    }

    struct Match: Sendable, Hashable {
        var breach: Breach
        var service: Service
    }

    /// Anyone may write from these, so mail from them does not mean the
    /// person has an account there. Their own address does.
    static let mailProviders: Set<String> = [
        "gmail.com", "googlemail.com", "yahoo.com", "ymail.com", "outlook.com", "hotmail.com", "live.com", "msn.com",
        "icloud.com", "me.com", "mac.com", "aol.com", "gmx.net", "gmx.de", "gmx.com", "web.de", "proton.me",
        "protonmail.com", "mail.ru", "yandex.ru", "qq.com", "163.com", "126.com", "comcast.net", "verizon.net",
        "yahoo.co.uk", "yahoo.fr", "yahoo.de", "yahoo.co.jp", "hotmail.co.uk", "hotmail.fr", "outlook.de", "att.net",
        "sbcglobal.net", "bellsouth.net", "cox.net", "charter.net", "btinternet.com", "sky.com", "t-online.de",
        "freenet.de", "arcor.de", "orange.fr", "wanadoo.fr", "free.fr", "laposte.net", "sfr.fr", "libero.it",
        "virgilio.it", "tin.it", "telenet.be", "ziggo.nl", "wp.pl", "o2.pl", "onet.pl", "seznam.cz", "rambler.ru",
        "bk.ru", "list.ru", "inbox.ru", "yandex.com", "ukr.net", "naver.com", "daum.net", "sina.com", "rediffmail.com",
        "uol.com.br", "bol.com.br", "terra.com.br", "fastmail.com", "zoho.com", "hey.com", "tutanota.com", "pm.me",
    ]

    /// `accounts`: the person's own addresses.
    static func services(in messages: [MailMessageSummary], accounts: [String]) -> [Service] {
        let own = Set(accounts.compactMap(domain))
        var found: [String: Service] = [:]
        for message in messages where !message.isOutgoing {
            guard let domain = domain(of: message.senderAddress),
                  !mailProviders.contains(domain) else { continue }
            found[domain] = Service(domain: domain, firstSeen: min(found[domain]?.firstSeen ?? message.date, message.date))
        }
        for domain in own where found[domain] == nil { found[domain] = Service(domain: domain) }
        return found.values.sorted { $0.domain < $1.domain }
    }

    /// The newest breach first. "mail.shop.example" is shop.example's.
    static func matches(_ services: [Service], breaches: [Breach]) -> [Match] {
        let real = Dictionary(grouping: breaches.filter(\.isAboutAService),
                              by: { $0.domain.lowercased() })
        var found: [Breach: Service] = [:]
        for service in services {
            let labels = service.domain.split(separator: ".")
            for start in labels.indices.dropLast() {
                for breach in real[labels[start...].joined(separator: ".")] ?? [] {
                    let dates = [found[breach]?.firstSeen, service.firstSeen].compactMap { $0 }
                    found[breach] = Service(domain: breach.domain.lowercased(), firstSeen: dates.min())
                }
            }
        }
        return found.map { Match(breach: $0.key, service: $0.value) }
            .sorted { ($1.breach.date, $0.breach.title) < ($0.breach.date, $1.breach.title) }
    }

    private static func domain(of address: String) -> String? {
        guard let at = address.lastIndex(of: "@") else { return nil }
        let domain = address[address.index(after: at)...].lowercased()
        return domain.contains(".") ? domain : nil
    }

    // MARK: What the model reads

    /// Services listed.
    static let listed = 40

    /// `isCut`: there is older mail that was not looked at.
    static func text(_ matches: [Match], services: Int, breaches: Int, since: Date?, isCut: Bool = false) -> String {
        let looked = "\(MailText.count(services, "service")) seen in the person's mail"
            + (since.map { " since \(MailText.day($0))" } ?? "") + ", compared on this Mac with "
            + "\(MailText.count(breaches, "known breach").replacing("breachs", with: "breaches")). Nothing about the person was sent."
        let credit = "Source: \(BreachList.credit) (\(BreachList.home.absoluteString)) [1]. Name it with that link."
        guard !matches.isEmpty else {
            return "None of the \(looked) That does not show that no account was in a breach: only services that wrote "
                + "to this mailbox were compared.\n\(credit)"
        }
        let named = matches.filter { !$0.breach.isSensitive }, unnamed = matches.count - named.count
        var heading = "\(MailText.count(matches.count, "breach").replacing("breachs", with: "breaches")) at services among the \(looked) "
            + "A service had the breach. It wrote to the person, so an account there is likely, not certain, and whether it "
            + "was in the breach is not known: never say that the person's data was leaked. Never ask for a "
            + "password. Suggest a new password at each service where passwords were exposed, and wherever the same "
            + "one is used. For one address, the person can look on the source's own site."
        if unnamed > 0 {
            heading += " \(unnamed) of them \(unnamed == 1 ? "is" : "are") at services the list marks as sensitive, because having an "
                + "account there can itself be private. They are not named here: say only how many, and guess neither names nor "
                + "kinds. The person can see them on the source's own site, signed in with their address."
        }
        guard !named.isEmpty else { return [heading, credit].joined(separator: "\n") }
        var lines = named.prefix(listed).map { match in
            var line = "- \(MailText.line(match.breach.title)) (\(MailText.line(match.breach.domain))): breach of "
                + "\(MailText.line(match.breach.date))\(match.breach.isVerified ? "" : ", not verified"). Exposed: "
                + MailText.line(match.breach.exposed.joined(separator: ", "), limit: 600) + "."
            if let first = match.service.firstSeen { line += " First email from it here: \(MailText.day(first))\(isCut ? " or earlier" : "")." }
            return line
        }
        if named.count > listed { lines.append("(\(named.count - listed) older ones are not listed.)") }
        return [heading, MailText.fenced(lines), credit].joined(separator: "\n")
    }
}
