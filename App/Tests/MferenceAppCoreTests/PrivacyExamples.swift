@testable import MferenceAppCore
import Testing

/// Real-looking details and near misses, shared by the privacy tests. Nobody's
/// data: cards and IBANs are the examples their networks publish, phone
/// numbers use 555 or ranges kept for films, the social security numbers were
/// printed in advertisements and withdrawn, IP addresses are the ones kept for
/// documentation, and the rest is made up.
enum PrivacyExamples {
    struct Example: Sendable, CustomTestStringConvertible {
        let text: String
        /// Every part a rule must find, exactly as it stands, in order.
        let found: [Part]
        var testDescription: String { text }

        init(_ text: String, _ found: Part...) {
            self.text = text
            self.found = found
        }
    }

    struct Part: Sendable, Hashable {
        let kind: PersonalDetail.Kind
        let text: String

        init(_ kind: PersonalDetail.Kind, _ text: String) {
            self.kind = kind
            self.text = text
        }
    }

    static let details: [Example] = [
        // Cards
        Example("is 4242 4242 4242 4242 a real card", Part(.cardNumber, "4242 4242 4242 4242")),
        Example("https://shop.example/pay?card=4242424242424242&exp=1227", Part(.cardNumber, "4242424242424242")),
        Example("5555-5555-5555-4444 12/27 123", Part(.cardNumber, "5555-5555-5555-4444")),
        Example("amex 3782 822463 10005", Part(.cardNumber, "3782 822463 10005")),
        Example("card 2223003122003222, 3056 930902 5904", Part(.cardNumber, "2223003122003222"),
                Part(.cardNumber, "3056 930902 5904")),
        Example("2026 6011 1111 1111 1117 2026", Part(.cardNumber, "6011 1111 1111 1117")),
        Example("card\u{FF14}\u{FF12}\u{FF14}\u{FF12} 4242 4242 4242", Part(.cardNumber, "\u{FF14}\u{FF12}\u{FF14}\u{FF12} 4242 4242 4242")),
        Example("4 2 4 2 4 2 4 2 4 2 4 2 4 2 4 2", Part(.cardNumber, "4 2 4 2 4 2 4 2 4 2 4 2 4 2 4 2")),
        // IBANs
        Example("send it to GB82 WEST 1234 5698 7654 32 today", Part(.iban, "GB82 WEST 1234 5698 7654 32")),
        Example("iban:de89370400440532013000.", Part(.iban, "de89370400440532013000")),
        Example("NO93 8601 1117 947", Part(.iban, "NO93 8601 1117 947")),
        Example("MT84MALT011000012345MTLCAST001S", Part(.iban, "MT84MALT011000012345MTLCAST001S")),
        Example("RS35 2600 0560 1001 6113 79", Part(.iban, "RS35 2600 0560 1001 6113 79")),
        Example("DE95 4242 4242 4242 4242 42 or 4242 4242 4242 4242", Part(.iban, "DE95 4242 4242 4242 4242 42"),
                Part(.cardNumber, "4242 4242 4242 4242")),
        // Emails
        Example("who owns marta.lindqvist+shop@post.example?", Part(.email, "marta.lindqvist+shop@post.example")),
        Example("mail J\u{F6}rg@m\u{FC}ller-praxis.example.", Part(.email, "J\u{F6}rg@m\u{FC}ller-praxis.example")),
        // Phone numbers
        Example("who called from (555) 010-0142", Part(.phone, "(555) 010-0142")),
        Example("555-010-0142 2026", Part(.phone, "555-010-0142")),
        Example("My number is 555.010.0142. 2026 is new", Part(.phone, "555.010.0142")),
        Example("+1 555 010 0142 2026 12 24", Part(.phone, "+1 555 010 0142")),
        Example("https://who.example/?q=5550100142", Part(.phone, "5550100142")),
        Example("1-555-010-0142 or 555-010-0143", Part(.phone, "1-555-010-0142"), Part(.phone, "555-010-0143")),
        Example("ring +44 (0)20 7946 0958 now", Part(.phone, "+44 (0)20 7946 0958")),
        Example("020 7946 0958", Part(.phone, "020 7946 0958")),
        Example("mobil 070-174 06 05", Part(.phone, "070-174 06 05")),
        Example("06.39.98.12.34", Part(.phone, "06.39.98.12.34")),
        Example("0046 70 174 06 05", Part(.phone, "0046 70 174 06 05")),
        // US social security numbers
        Example("ssn 219-09-9999", Part(.socialSecurityNumber, "219-09-9999")),
        Example("078 05 1120 2026", Part(.socialSecurityNumber, "078 05 1120")),
        Example("My social security number is 219099999", Part(.socialSecurityNumber, "219099999")),
        // IP addresses
        Example("where is 203.0.113.77", Part(.ipAddress, "203.0.113.77")),
        Example("http://198.51.100.4:8080/x ip:192.0.2.9.", Part(.ipAddress, "198.51.100.4"), Part(.ipAddress, "192.0.2.9")),
        Example("block [2001:db8:85a3::8a2e:370:7334]", Part(.ipAddress, "2001:db8:85a3::8a2e:370:7334")),
        Example("whois 2600::1 and 2001:db8::", Part(.ipAddress, "2600::1"), Part(.ipAddress, "2001:db8::")),
        Example("address:2001:db8::1 node:2001:db8::2", Part(.ipAddress, "2001:db8::1"), Part(.ipAddress, "2001:db8::2")),
        Example("Received: from mail ([IPv6:2001:db8::25])", Part(.ipAddress, "2001:db8::25")),
        Example("add:2001:db8:0:0:1:0:0:1, node2:2600::1", Part(.ipAddress, "2001:db8:0:0:1:0:0:1"), Part(.ipAddress, "2600::1")),
        Example("My address is 2001:db8:85a3::8a2e:370:7334. Or node:2600::1.", Part(.ipAddress, "2001:db8:85a3::8a2e:370:7334"),
                Part(.ipAddress, "2600::1")),
        Example("IP6 2600:1f18::1.52311 > 2001:db8::5.443: Flags", Part(.ipAddress, "2600:1f18::1"), Part(.ipAddress, "2001:db8::5")),
        Example("db01:2001:db8::5 12:2001:db8::1 - -", Part(.ipAddress, "2001:db8::5"), Part(.ipAddress, "2001:db8::1")),
        Example("access.log:12:2001:db8::1 - -", Part(.ipAddress, "2001:db8::1")),
        Example("ratelimit:42:2001:db8::1 node:db1:2600::1", Part(.ipAddress, "2001:db8::1"), Part(.ipAddress, "2600::1")),
        Example("access.log.1:2600:1f18::1 2600::1-2600::ff", Part(.ipAddress, "2600:1f18::1"), Part(.ipAddress, "2600::1"),
                Part(.ipAddress, "2600::ff")),
        // More than one kind
        Example("Marta, 555-010-0142, marta@post.example, 4242 4242 4242 4242", Part(.phone, "555-010-0142"),
                Part(.email, "marta@post.example"), Part(.cardNumber, "4242 4242 4242 4242")),
    ]

    /// Up to three labels in front of an address, as logs, searches in files
    /// and mail headers write them. Each ends another way: in a letter that is
    /// hexadecimal or not, in a digit, after a dot, or is a number.
    static let labels: [String] = {
        let single = ["host:", "node:", "IPv6:", "add:", "db1:", "12:", "app.log:", "log.1:"]
        let double = single.flatMap { first in single.map { first + $0 } }
        return [""] + single + double + double.flatMap { first in single.map { first + $0 } }
    }()

    /// Every kind of address behind every row of labels and before every end.
    static let labelledAddresses: [Example] = {
        let ends = ["", ".", "...", ",", ";", ")", "]", "\"", " - -", "\n", "/64"]
        // An IPv4 address before ".443" is a version.
        let kinds = [(["2600::1", "2001:db8::", "2001:db8:0:0:1:0:0:1", "2001:db8:85a3::8a2e:370:7334"], ends + [".443", "%en0"]),
                     (["203.0.113.77"], ends + [":", ":8080"])]
        return kinds.flatMap { addresses, ends in
            labels.flatMap { label in
                addresses.flatMap { address in ends.map { Example("from " + label + address + $0, Part(.ipAddress, address)) } }
            }
        }
    }()

    /// The same with addresses that every home has.
    static let labelledPrivateAddresses: [String] = labels.flatMap { label in
        ["fd00:2001:db8::1", "fdaa:2600::1", "fe80::1", "fe80:0:0:0:2001:db8:0:1", "192.168.1.1"].map { "from \(label)\($0) x" }
    }

    /// Bank numbers with the right checksum and made-up digits, in groups of
    /// four and in one piece. Some hold 16 digits that pass for a card's.
    static let bankNumbers: [String] = {
        var state: UInt64 = 2_026
        func digit() -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int(state >> 33) % 10
        }
        let lengths = ["DE": 22, "ES": 24, "PL": 28, "AT": 20, "PT": 25, "SE": 24, "DK": 18, "BE": 16, "RS": 22, "HU": 28]
        return lengths.sorted { $0.key < $1.key }.flatMap { country, length in
            (0..<200).flatMap { _ in
                let account = (0..<(length - 4)).map { _ in digit() }
                let letters = country.utf8.flatMap { [Int($0 - 55) / 10, Int($0 - 55) % 10] }
                let check = 98 - (account + letters + [0, 0]).reduce(0) { ($0 * 10 + $1) % 97 }
                let whole = Array(country + String(check + 100).suffix(2) + account.map(String.init).joined())
                let groups = stride(from: 0, to: whole.count, by: 4).map { String(whole[$0..<min($0 + 4, whole.count)]) }
                return [String(whole), groups.joined(separator: " ")]
            }
        }
    }()

    /// Put together here, so that no scanner takes this file for a leak.
    static let keys: [String] = [
        "AKIA" + "QRSTUVWXYZABCDEF",
        "ghp" + "_" + String(repeating: "aB3dE6", count: 6),
        "github" + "_pat_" + String(repeating: "aB3dE6gH_", count: 8),
        "glpat" + "-" + "aB3-dE6_gH9-jK2_mN5q",
        "sk" + "-" + String(repeating: "aB3dE6", count: 8),
        "sk" + "-ant-api03-" + String(repeating: "aB3dE6gH9jK2mN5qR8t-", count: 4),
        "sk" + "_live_" + String(repeating: "aB3dE6", count: 4),
        "xoxb" + "-123456789012-" + String(repeating: "aB3dE6", count: 4),
        "AIza" + String(repeating: "aB3-dE6", count: 5),
        "hf" + "_" + String(repeating: "aBcdEf", count: 6),
        // A web shop's session: its JSON names a person and no algorithm.
        "eyJ" + "1c2VyX2lkIjoxMjM0fQ.Z2sBHg.k3J5mN7pQ9rS1tU3vW5xY7zA9bC",
        // Encrypted: five parts, the second one empty.
        "eyJ" + "hbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..aB3dE6gH9jK2.mN5qR8tU1vW4.xY7z",
        "SG" + "." + String(repeating: "aB", count: 11) + "." + String(repeating: "c", count: 43),
        // Signed, with a certificate chain in a header of 1,500 characters.
        "eyJ" + "hbGciOiJSUzI1NiIsIng1YyI6WyJN" + String(repeating: "SUlDNXpD", count: 180) + ".eyJ" + "zdWIiOiJtYXJ0YSJ9.aB3dE6gH9jK2mN5q",
        "eyJ" + "hbGciOiJIUzI1NiJ9.eyJ" + "zdWIiOiJtYXJ0YSJ9.aB3dE6gH9jK2mN5qR8tU1vW4",
        "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----\nlQOYaB3dE6gH\n-----END PGP " + "PRIVATE KEY BLOCK-----",
        "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEaB3dE6gH\n-----END RSA " + "PRIVATE KEY-----",
    ]

    /// Close to a detail, but not one.
    static let nearMisses: [String] = [
        // Cards: a wrong checksum, no network, a phone's serial number, a fraction
        "4242 4242 4242 4241",
        "order 1234567812345670",
        "imei 353918057300127",
        "37/90 = 0.4111111111111111",
        "compare 4000 5000 6000 7000",
        // IBANs: a wrong checksum, too short, no such country
        "GB82 WEST 1234 5698 7654 33",
        "GB82 WEST 1234",
        "ZZ82 WEST 1234 5698 7654 32",
        "DE89370400440532013000X1",
        // Emails
        "npm install react@18.2.0",
        "@media (min-width: 600px)",
        "meet @ 5.30",
        // Phone numbers: dates, times, amounts, versions, ISBNs, ids, ranges
        "events 2026-12-24 to 2026-12-26",
        "24.12.2026 10:30 - 24.12.2026 11:45",
        "09/12/2026 08:15",
        "2026-12-24T10:30:00Z",
        "unix time 1766570000",
        "20261224103000",
        "$5550100142 budget",
        "299 792 458 m/s",
        "square root of 5 is 2.2360679775",
        "0.123456789",
        "Windows 10.0.22631.4602",
        "ISBN 978-0-306-40615-7",
        "ISBN 0-306-40615-2",
        "https://news.example/story/5550100142.html",
        "invoice INV-2026-5550100142",
        "part VX5550100142",
        "population 1990-2000",
        "97201-1234",
        // US social security numbers: never given out, or nine other digits
        "000-12-3456",
        "666-12-3456",
        "900-12-3456",
        "219-00-9999",
        "219-09-0000",
        "123-456-789",
        "part 5-219-09-9999-1",
        "item 219099999",
        // IP addresses: every home's, versions, times, code, hardware
        "192.168.1.1 login",
        "ping 127.0.0.1",
        "10.0.0.138",
        "update to v1.2.3.4",
        "section 1.2.3.4.5",
        "256.1.1.1",
        "at 10:30:45",
        "std::vector and a::b, 3::4",
        "at home fd00:2001:db8::1 or fdaa:2600::1",
        "access.log:12:fd00:2001:db8::1 - -",
        "00:1A:2B:3C:4D:5E",
        "fe80::1",
        // Keys: words, a public key, too short
        "sk-learn-tutorial-for-beginners-2026",
        "task-force-for-international-cooperation-2026",
        "hf_hub_download example",
        "ghp_ tokens on GitHub",
        "eyJhbGciOiJIUzI1NiJ9.short",
        "-----BEGIN PUBLIC KEY-----",
        "eyJhbGciOiJIUzI1NiJ9 meaning",
        // Everyday searches
        "how to bleed a radiator",
        "best laptop under 1500 in 2026",
        "",
    ]
}
