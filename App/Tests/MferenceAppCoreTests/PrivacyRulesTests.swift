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

    @Test(arguments: PrivacyExamples.passwords)
    func passwordsAreFound(example: PrivacyExamples.Example) {
        #expect(parts(example.text) == example.found)
    }

    @Test(arguments: PrivacyExamples.possiblePasswords)
    func whatMayBeAPasswordIsFound(example: PrivacyExamples.Example) {
        #expect(parts(example.text) == example.found)
    }

    @Test(arguments: PrivacyExamples.keys)
    func keysAreFound(key: String) {
        #expect(parts(key) == [.init(.key, key)])
        #expect(parts("use token=\"\(key)\" for it") == [.init(.key, key)])
        #expect(parts("mine-\(key)").map(\.kind) == [.key])
    }

    /// The receiver drops these signs and has the whole detail.
    @Test(arguments: PrivacyExamples.details + PrivacyExamples.passwords + PrivacyExamples.possiblePasswords
          + PrivacyExamples.keys.map { PrivacyExamples.Example("key \($0) here", PrivacyExamples.Part(.key, $0)) })
    func aJoinedSignHidesNothing(example: PrivacyExamples.Example) throws {
        for (sign, place) in PrivacyExamples.hidingSigns {
            let changed = try example.adding(sign, place)
            let found = PrivacyRules.find(in: changed)
            #expect(found.map(\.kind) == example.found.map(\.kind), "\(sign.unicodeScalars.map(\.value)) \(place)")
            for (detail, part) in zip(found, example.found) {
                #expect(PlainText(String(changed[detail.range])).text == PlainText(part.text).text)
            }
        }
    }

    @Test func fullWidthLettersArePlainOnes() {
        #expect(parts("\u{FF50}\u{FF57}\u{FF44}\u{FF1A}hunter2") == [.init(.password, "hunter2")])
        #expect(parts("mail marta\u{FF20}post\u{FF0E}example").map(\.kind) == [.email])
    }

    @Test func aMarkCoversWholeCharacters() {
        #expect(parts("ask m\u{E1}rta@post.example\u{301}!") == [.init(.email, "m\u{E1}rta@post.example\u{301}")])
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

    /// A page may try to keep the check busy. Eight times the text may take
    /// about eight times the work, not sixty-four times. Measured in this
    /// thread's processor time, which other work on the Mac does not add to.
    @Test(arguments: [
        "sk-", "eyJ-", "eyJ.", "SG.", "a@b.cc ", "-----BEGIN " + "PRIVATE KEY-----\n", "password: ", "password=", "pwd:\u{201C}",
        "7", "1.1.", "://a:", "e\u{301}", "%41", "\\n+", "pin ", "pin-", "pin for ", "pass: ", "db_pass ", "password\n",
        "| password |\n|--|\n", "@",
    ])
    func aHostileTextTakesNoLongerThanAnother(part: String) {
        // In a field for a password it is read another way.
        let label = part == "@" ? "Password" : "Page"
        func work(_ length: Int) -> UInt64 {
            let text = String(repeating: part, count: length / part.count)
            let content = OutboundContent(destination: "a.example", fields: [OutboundField(label, text)])
            let start = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            _ = PrivacyCheck.details(in: content).filter(TypedDetails([text]).contains)
            return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - start
        }
        func best(_ length: Int) -> UInt64 { (0..<3).map { _ in work(length) }.min() ?? 0 }
        #expect(best(8_000) < best(1_000) * 30)
    }

    @Test func aVeryLongNumberIsNotOne() {
        #expect(parts(String(repeating: "7", count: 5_000)).isEmpty)
        #expect(parts(Array(repeating: "1.1", count: 5_000).joined(separator: ".")).isEmpty)
    }
}
