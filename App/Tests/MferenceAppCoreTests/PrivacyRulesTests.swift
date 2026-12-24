import Foundation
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

    /// A text made of nothing but the starts of keys. Eight times the text may
    /// take about eight times the work, not sixty-four times. Measured in this
    /// thread's processor time, which other work on the Mac does not add to.
    @Test(arguments: ["sk-", "eyJ-", "eyJ.", "SG.", "-----BEGIN " + "PRIVATE KEY-----\n"])
    func startsOfKeysTakeNoLongerThanOtherText(part: String) {
        func work(_ length: Int) -> UInt64 {
            let text = String(repeating: part, count: length / part.count)
            let start = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            _ = PrivacyRules.find(in: text)
            return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - start
        }
        func best(_ length: Int) -> UInt64 { (0..<3).map { _ in work(length) }.min() ?? 0 }
        #expect(best(16_000) < best(2_000) * 30)
    }

    @Test func aVeryLongNumberIsNotOne() {
        #expect(parts(String(repeating: "7", count: 5_000)).isEmpty)
        #expect(parts(Array(repeating: "1.1", count: 5_000).joined(separator: ".")).isEmpty)
    }
}
