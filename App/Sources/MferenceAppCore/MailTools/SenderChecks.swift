import Foundation

/// What the mail server that took a message in found out about its sender
/// (`Authentication-Results`, RFC 8601). It may write one field for all its
/// checks or one per check, always above what the message came with. Parts of
/// a field repeat the sender's own words, so anything odd in it proves nothing.
struct SenderChecks: Sendable {
    private struct Check {
        /// "dkim", "dmarc", "spf".
        var method: String
        /// "pass", "fail", "none".
        var result: String
        /// The domain that signed the message.
        var signer: String?
    }

    private struct Field {
        /// The part the names of one provider's servers share; some give none.
        var provider: String?
        var checks: [Check] = []
        /// Not plain text, or a comment or quotes without an end, which hide
        /// what follows.
        var isBroken = false
        var text: String
    }

    private let fields: [Field]
    /// Every signature the message has. No domain: it cannot be read here,
    /// though a mail server may read it.
    private let signatures: [(domain: String?, covers: Set<String>)]

    init(_ headers: MailHeaders) {
        fields = headers.all("authentication-results").map(Self.field)
        signatures = headers.all("dkim-signature").map(Self.signature)
    }

    /// The sender may not be who it claims to be. Any field can say so: no
    /// sender writes that about itself. No result is no doubt here, as not
    /// every server adds one.
    var haveFailed: Bool {
        fields.contains { field in
            func has(_ method: String, _ result: String) -> Bool {
                field.checks.contains { $0.method == method && $0.result == result }
            }
            if field.isBroken {
                let text = field.text.lowercased()
                return text.contains("dmarc=fail") || text.contains("dkim=fail")
            }
            return has("dmarc", "fail") || has("dkim", "fail") && !has("dkim", "pass")
        }
    }

    /// True when the sender at `address` is known to have written the headers
    /// `names` itself: its own valid signature covers them (RFC 8058, 4).
    /// Nobody else's does, not even on a genuine mail: whoever sends that on
    /// can add a header and sign it.
    ///
    /// The results do not say which signature each is about. So all of them
    /// must be readable and valid, and name the same domains: an invented one
    /// does not pass.
    func prove(_ names: Set<String>, writtenBy address: String) -> Bool {
        let results = signatureResults
        guard let sender = Self.domain(address.split(separator: "@").last.map(String.init)),
              !fields.contains(where: \.isBroken), results.allSatisfy({ $0.result == "pass" }) else { return false }
        let signers = results.compactMap(\.signer), domains = signatures.compactMap(\.domain)
        guard signers.count == results.count, domains.count == signatures.count, signers.count == domains.count,
              domains.allSatisfy({ domain in
                  signers.count { Self.isDomain($0, in: domain) } == domains.count { Self.isDomain($0, in: domain) }
              }) else { return false }
        return signatures.contains { signature in
            guard let domain = signature.domain, signature.covers.isSuperset(of: names) else { return false }
            return Self.isDomain(sender, in: domain) || Self.isDomain(domain, in: sender)
        }
    }

    /// What the person's own server says about the signatures: the topmost
    /// field that has any result, as a message can come with fields somebody
    /// else wrote.
    private var signatureResults: [Check] {
        let field = fields.first { field in
            field.provider == fields.first?.provider && field.checks.contains { $0.method == "dkim" }
        }
        return field?.checks.filter { $0.method == "dkim" } ?? []
    }

    private static func isDomain(_ domain: String, in other: String) -> Bool {
        domain == other || domain.hasSuffix("." + other)
    }

    // MARK: Parsing

    /// Nil for a name without a dot: nobody signs for all of ".com".
    private static func domain(_ text: String?) -> String? { text.flatMap { $0.contains(".") ? $0.lowercased() : nil } }

    /// Without line ends or blanks that a mail server may read in another way.
    private static func isPlain(_ text: String) -> Bool { text.utf8.allSatisfy { (0x20...0x7E).contains($0) || $0 == 0x09 } }

    private static func signature(_ text: String) -> (domain: String?, covers: Set<String>) {
        // By their exact names: "D" is not "d".
        var tags: [String: String] = [:]
        var isReadable = isPlain(text)
        for tag in text.split(separator: ";") {
            let pair = tag.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
            guard pair.count == 2 else { continue }
            if tags.updateValue(pair[1], forKey: pair[0]) != nil { isReadable = false }
        }
        // Servers repeat these in their results, "=3B" decoded to ";" too: they
        // must not be able to look like one.
        let address = (tags["i"] ?? "").split(separator: "@", omittingEmptySubsequences: false).map(String.init)
        isReadable = isReadable && address.count <= 2 && ([tags["d"] ?? "", tags["s"] ?? ""] + address).allSatisfy {
            $0.utf8.allSatisfy(nameBytes.contains)
        }
        let covers = (tags["h"] ?? "").lowercased().split(separator: ":").map { $0.trimmingCharacters(in: .whitespaces) }
        return (isReadable ? domain(tags["d"]) : nil, Set(covers))
    }

    private static let nameBytes = Set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.+".utf8)

    private static func field(_ text: String) -> Field {
        let (parts, isBroken) = parts(text)
        var field = Field(isBroken: isBroken || !isPlain(text), text: text)
        for (index, part) in parts.enumerated() {
            let words = part.replacing(/[ \t]*=[ \t]*/, with: "=").split(whereSeparator: \.isWhitespace)
            guard let first = words.first?.lowercased() else { continue }
            let result = first.split(separator: "=", maxSplits: 1)
            guard result.count == 2 else {
                // "mx.example.com" and "dkim.example.com" are one provider's.
                let labels = first.split(separator: ".")
                if index == 0 { field.provider = labels.suffix(max(2, labels.count - 1)).joined(separator: ".") }
                continue
            }
            var properties: [String: String] = [:]
            for word in words.dropFirst() {
                let pair = word.split(separator: "=", maxSplits: 1)
                if pair.count == 2, properties[pair[0].lowercased()] == nil {
                    properties[pair[0].lowercased()] = String(pair[1])
                }
            }
            // A version may follow the name ("dkim/1"), a comment the result.
            field.checks.append(Check(
                method: String(result[0].prefix { $0 != "/" }), result: String(result[1].prefix { $0 != "(" }),
                signer: signer(properties["header.d"], properties["header.i"])))
        }
        return field
    }

    /// The domain of `d`, or of the address `i` when there is no `d`. The two
    /// always go together; when they do not, something else was read.
    private static func signer(_ d: String?, _ i: String?) -> String? {
        let named = domain(i?.split(separator: "@", omittingEmptySubsequences: false).last.map(String.init))
        guard let d else { return named }
        guard let signer = domain(d), i == nil || named.map({ isDomain($0, in: signer) }) ?? false else { return nil }
        return signer
    }

    /// What is between the semicolons, without comments. Quoted text is kept
    /// so that it never reads as a result. A word that a comment touches keeps
    /// a "(", so that it is no longer the domain it seems to be.
    private static func parts(_ text: String) -> (parts: [String], isBroken: Bool) {
        var parts = [""]
        var depth = 0
        var isQuoted = false, isEscaped = false
        func add(_ character: Character) { parts[parts.count - 1].append(character) }
        for character in text {
            if isEscaped {
                isEscaped = false
                if depth == 0 { add("_") }
            } else if character == "\\", isQuoted || depth > 0 {
                isEscaped = true
            } else if character == "\"", depth == 0 {
                isQuoted.toggle()
                add("_")
            } else if isQuoted {
                add(character.isWhitespace || character == "=" || character == ";" ? "_" : character)
            } else if character == "(" {
                if depth == 0, let last = parts.last?.last, !last.isWhitespace { add("(") }
                depth += 1
            } else if character == ")", depth > 0 {
                depth -= 1
                add(" ")
            } else if depth == 0 {
                if character == ";" { parts.append("") } else { add(character) }
            }
        }
        return (parts, depth > 0 || isQuoted || isEscaped)
    }
}
