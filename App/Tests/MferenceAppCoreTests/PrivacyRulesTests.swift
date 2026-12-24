@testable import MferenceAppCore
import Testing

@Suite struct PrivacyRulesTests {
    func parts(_ text: String) -> [PrivacyExamples.Part] {
        PrivacyRules.find(in: text).map { PrivacyExamples.Part($0.kind, String(text[$0.range])) }
    }

    @Test(arguments: PrivacyExamples.details)
    func detailsAreFound(example: PrivacyExamples.Example) {
        #expect(parts(example.text) == example.found)
    }

    @Test(arguments: PrivacyExamples.keys)
    func keysAreFound(key: String) {
        #expect(parts(key) == [.init(.key, key)])
        #expect(parts("use token=\"\(key)\" for it") == [.init(.key, key)])
        #expect(parts("mine-\(key)").map(\.kind) == [.key])
    }

    @Test(arguments: PrivacyExamples.nearMisses)
    func nearMissesAreNot(text: String) {
        #expect(parts(text).isEmpty)
    }

    @Test func aPrivateKeyWithoutItsEndRunsToTheEnd() {
        let text = "see -----BEGIN " + "PRIVATE KEY-----\nMIIEaB3dE6gH\nfoo"
        #expect(parts(text) == [.init(.key, String(text.dropFirst(4)))])
    }

    /// Two rules on the same characters give one part, of the graver kind.
    @Test func partsNeverOverlap() {
        #expect(parts("4242-4242-4242-4242@post.example").map(\.kind) == [.cardNumber])
        #expect(parts("a@b.example@c.example").count == 1)
        #expect(parts("NO93 8601 1117 947 0701 740 605").map(\.kind) == [.iban, .phone])
    }

    @Test func aVeryLongNumberIsNotOne() {
        #expect(parts(String(repeating: "7", count: 5_000)).isEmpty)
        #expect(parts(Array(repeating: "1.1", count: 5_000).joined(separator: ".")).isEmpty)
    }
}
