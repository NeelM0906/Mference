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

    @Test func noLabelAndNoEndHidesAnAddress() {
        let missed = PrivacyExamples.labelledAddresses.filter { parts($0.text) != $0.found }
        #expect(PrivacyExamples.labelledAddresses.count > 30_000 && missed.isEmpty, "\(missed.count), \(missed.prefix(5).map(\.text))")
        let taken = PrivacyExamples.labelledPrivateAddresses.filter { !parts($0).isEmpty }
        #expect(taken.isEmpty, "\(taken.count), \(taken.prefix(5))")
    }

    @Test func noBankNumberIsTakenForACard() {
        let wrong = PrivacyExamples.bankNumbers.filter { parts("pay to \($0) today") != [.init(.iban, $0)] }
        #expect(PrivacyExamples.bankNumbers.count == 4_000 && wrong.isEmpty, "\(wrong.count), \(wrong.prefix(3))")
    }

    /// Every key before every other. With nothing between two of them, one may
    /// take the start of the next; a private key block is always whole.
    @Test func noKeyHidesTheNextOne() {
        for first in PrivacyExamples.keys {
            for second in PrivacyExamples.keys {
                let both = [PrivacyExamples.Part(.key, first), .init(.key, second)]
                for between in ["\n", " ", ",", ";", "\"", "|", "="] { #expect(parts(first + between + second) == both) }
                let joined = parts(first + second)
                if first.hasPrefix("-----") || second.hasPrefix("-----") { #expect(joined == both) } else { #expect(joined.first?.kind == .key) }
            }
        }
    }

    /// Two files joined without a line break between them.
    @Test func aPrivateKeyRightAfterAnotherKeyIsFoundToo() {
        let token = "glpat" + "-" + "aB3-dE6_gH9-jK2_mN5q"
        let block = "-----BEGIN " + "PRIVATE KEY-----\nMIIEaB3dE6gH\n-----END " + "PRIVATE KEY-----"
        #expect(parts(token + block + "\n" + token) == [.init(.key, token), .init(.key, block), .init(.key, token)])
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
