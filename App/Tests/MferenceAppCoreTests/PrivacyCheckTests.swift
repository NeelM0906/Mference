import Foundation
@testable import MferenceAppCore
import Synchronization
import Testing

@MainActor
@Suite struct PrivacyCheckTests {
    let check = PrivacyCheck()

    func request(_ text: String, to destination: String = "Web search") -> OutboundRequest {
        OutboundRequest(tool: "Search the web", content: .init(destination: destination, fields: [.init("Search", text)]),
                        conversation: UUID())
    }

    static let keys = PrivacyExamples.keys.map { PrivacyExamples.Example($0, PrivacyExamples.Part(.key, $0)) }

    /// Whatever the person typed, and wherever it stands.
    @Test func secretsAreRefusedAndNeverRepeated() async {
        let examples = PrivacyExamples.details + PrivacyExamples.passwords + Self.keys
        var refused = 0
        for example in examples {
            let verdict = await check.check(request(example.text), personWrote: [example.text])
            guard let secret = example.found.first(where: { $0.kind.neverLeaves }) else {
                #expect(verdict == .clear, "typed by the person: \(example.text)")
                continue
            }
            guard case .refuse(let reason) = verdict else {
                Issue.record("not refused: \(example.text)")
                continue
            }
            refused += 1
            #expect(!reason.contains(secret.text))
        }
        #expect(refused >= PrivacyExamples.keys.count + PrivacyExamples.passwords.count + 8)
    }

    @Test func otherDetailsAskAndAreMarked() async {
        for example in PrivacyExamples.details where !example.found.contains(where: { $0.kind.neverLeaves }) {
            let expected = example.found.map { OutboundMark($0.text, reason: $0.kind.name) }
            #expect(await check.check(request(example.text), personWrote: ["Who is this?"]) == .review(expected))
        }
    }

    /// Unlike a phone number, also when the person typed it.
    @Test func whatMayBeAPasswordAsksWhoeverTypedIt() async {
        for example in PrivacyExamples.possiblePasswords {
            let expected = example.found.map { OutboundMark($0.text, reason: "what may be a password") }
            #expect(await check.check(request(example.text), personWrote: [example.text]) == .review(expected), "\(example.text)")
        }
    }

    /// Letters and digits, with any signs among them. The numbers are the same
    /// each time.
    @Test func noRandomPasswordLeavesUnasked() async {
        var state: UInt64 = 7
        func pick(_ count: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int(state >> 33) % count
        }
        let pool = Array("abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ0123456789!@#$%^&*()-_=+[]{};:,.?/")
        var missed: [String] = []
        for index in 0..<1_000 {
            let value = "k" + String((0..<(6 + pick(6))).map { _ in pool[pick(pool.count)] }) + String(pick(10)) + "R"
            let text = ["I changed my password to \(value) today", "wifi pass \(value)", "\(value) is my password",
                        "| Site | Password |\n|---|---|\n| a.example | \(value) |"][index % 4]
            if await check.check(request(text), personWrote: [text]) == .clear { missed.append(text) }
        }
        #expect(missed.count < 10, "\(missed.count), \(missed.prefix(5))")
    }

    /// The name may stand in one field and the password in another.
    @Test(arguments: [
        ("a.example", [("Subject", "Wi-Fi password"), ("Body", "It is hunter2, see you Friday")], "hunter2"),
        ("a.example", [("Field", "Password"), ("Value", "hunter2")], "hunter2"), ("a.example", [("Field", "PIN"), ("Value", "4821")], "4821"),
        ("passwords.example", [("Search", "hunter2")], "hunter2"),
    ])
    func aCallIsReadAsAWhole(site: String, fields: [(String, String)], value: String) async {
        let content = OutboundContent(destination: site, fields: fields.map { OutboundField($0.0, $0.1) })
        let verdict = await check.check(OutboundRequest(tool: "Send", content: content, conversation: nil), personWrote: [value])
        #expect(verdict == .review([OutboundMark(value, reason: "what may be a password")]))
    }

    /// Whatever it is called, and however the two are joined.
    @Test func noNamedPasswordLeavesUnasked() async {
        var missed: [String] = []
        for (text, value) in PrivacyExamples.namedPasswords {
            switch await check.check(request(text), personWrote: [text]) {
            case .refuse: break
            case .review(let marks) where marks.contains { $0.text == value }: break
            default: missed.append(text)
            }
        }
        #expect(PrivacyExamples.namedPasswords.count > 2_000 && missed.isEmpty, "\(missed.count), \(missed.prefix(5))")
    }

    @Test(arguments: PrivacyExamples.nearMisses + PrivacyExamples.noPasswordWords + [
        "who is Taylor Swift", "plumber near Harbour Lane Portland", "https://search.example/?q=reset%20netflix%20password",
        "https://search.example/?q=reset+netflix+password",
    ])
    func ordinarySearchesAreClear(text: String) async {
        #expect(await check.check(request(text), personWrote: []) == .clear)
    }

    private nonisolated static let encodedDetails: [(String, PersonalDetail.Kind)] = [
        ("https://a.example/100%?c=is%204242424242424242", PersonalDetail.Kind.cardNumber),
        ("https://a.example/100%?m=marta%40post.example", .email),
        (#"{"text":"my token:\n"# + PrivacyExamples.keys[1] + #""}"#, .key),
        (#"{"text":"my token:\n"# + "\u{301}" + PrivacyExamples.keys[1] + #""}"#, .key),
        (#"{"text":"ring\n(555) 010-0142"}"#, .phone),
        ("https://a.example/100%?c=4242+4242+4242+4242", .cardNumber),
        ("https://a.example/?c=%FF%204242%204242%204242%204242", .cardNumber),
        (#"{"url":"https://a.example/?q=4242+4242+4242+4242"}"#, .cardNumber),
        (#"{"url":"https://a.example/?tel=%2B46+70+174+06+05"}"#, .phone),
        ("https://a.example/?q=hunter2%20is%20my%20p%61ssword", .possiblePassword),
        (#"{"text":"hunter2 is my p\u0061ssword"}"#, .possiblePassword),
    ]

    /// As a stray "%" in an address, or a connection's JSON, leaves them.
    @Test(arguments: Self.encodedDetails)
    func whatEncodingHidesIsFound(text: String, kind: PersonalDetail.Kind) {
        let content = OutboundContent(destination: "a.example", fields: [OutboundField("Page", text)])
        #expect(PrivacyCheck.details(in: content).map(\.kind) == [kind])
        #expect(!PrivacyRules.find(in: text).map(\.kind).contains(kind), "the plain rules would miss it")
    }

    /// The "n" of an escaped line break is no part of the address.
    @Test func aDecodedDetailIsMarkedOnceAndAsItReads() async {
        let json = #"{"text":"write to:\nmarta@post.example or marta+shop@post.example"}"#
        #expect(await check.check(request(json), personWrote: [])
                == .review(["marta@post.example", "marta+shop@post.example"].map { OutboundMark($0, reason: "an email address") }))
        #expect(await check.check(request(json), personWrote: ["marta@post.example, marta+shop@post.example"]) == .clear)
    }

    @Test func aDetailInALinkThePersonPastedIsTheirs() async {
        let link = "open https://news.example/u?email=marta%40post.example"
        #expect(await check.check(request("https://news.example/u?email=marta@post.example"), personWrote: [link]) == .clear)
    }

    /// The card shows "password: correcthorse", so that is what is checked.
    @Test func whatAFieldIsCalledCounts() async {
        for (label, text) in [("password", "correcthorse"), ("Wi-Fi password", "open sesame"), ("ssn", "219099999"),
                              ("Password (min 8 characters)", "hunter2"), ("password_confirmation", "hunter2"),
                              ("PIN", "4821"), ("sim_pin", "4821"), ("db_pass", "hunter2"), ("userPin", "4821"),
                              ("Wi-Fi pass", "blue kettle"), ("Kennwort", "sonne"),
                              ("Password (min 8 characters)", "correcthorse"), ("New password (again)", "sunshine")] {
            let content = OutboundContent(destination: "a.example", fields: [OutboundField(label, text)])
            let verdict = await check.check(OutboundRequest(tool: "Fill in", content: content, conversation: nil), personWrote: [])
            #expect(verdict != .clear, "\(label)")
        }
        for (label, text) in [("reset_password", "true"), ("Show password", "false"), ("password help", "how to pick one"),
                              ("Remember password", "on"), ("password_strength", "strong")] {
            #expect(PrivacyCheck.details(in: OutboundContent(destination: "a.example", fields: [OutboundField(label, text)])).isEmpty)
        }
    }

    @Test func aDetailInTheAddressCounts() async {
        #expect(await check.check(request("x", to: "203.0.113.77"), personWrote: []) != .clear)
    }

    @Test(arguments: [
        ("+46 70 174 06 05", "my number is 070-174 06 05"),
        ("070-174 06 05", "call +46701740605 2026"),
        ("555-010-0142", "5550100142"),
        ("(555) 010-0142", "+1 555 010 0142"),
        ("+44 20 7946 0958", "+44 (0)20 7946 0958"),
        ("MARTA@post.example", "I am marta@post.example."),
        ("GB82WEST12345698765432", "iban gb82 west 1234 5698 7654 32"),
        ("219 09 9999", "219-09-9999"),
        ("who called +46 70 174 06 05 2026", "+46 70 174 06 05"),
    ])
    func whatThePersonTypedIsNotAsked(outgoing: String, typed: String) async {
        #expect(await check.check(request(outgoing), personWrote: ["Hello", typed]) == .clear)
        #expect(await check.check(request(outgoing), personWrote: ["Hello"]) != .clear)
    }

    @Test func anotherNumberThanTheTypedOneAsks() async {
        let verdict = await check.check(request("555-010-0142 or 555-010-0143"), personWrote: ["555-010-0142"])
        #expect(verdict == .review([OutboundMark("555-010-0143", reason: "a phone number")]))
    }

    @Test(arguments: [
        ("news@post.example", "anna+news@post.example"),
        ("marta@post.example", "mar-ta@post.example"),
        ("jorg@post.example", "jörg@post.example"),
        ("219-09-9999", "My reference is 9099999"),
        ("555-010-0142", "My reference is 12345550100142987"),
    ])
    func aDifferentDetailStillAsks(outgoing: String, typed: String) async {
        guard case .review(let marks) = await check.check(request(outgoing), personWrote: [typed]) else {
            Issue.record("Missing review for \(outgoing)")
            return
        }
        #expect(marks.map(\.text) == [outgoing])
    }

    /// Through the real pipeline, with everything allowed: a secret is refused
    /// before the tool runs, and a phone number waits for the person.
    @Test func noSecretLeavesInACall() async throws {
        let ran = Mutex(0)
        var web = OutboundTests.web
        web.handler = { _ in
            ran.withLock { $0 += 1 }
            return ToolOutcome(content: "sent")
        }
        let approver = ScriptedApprover([.decline], granted: [.tool("web_search")])
        let pipeline = ToolPipeline(approvals: approver, outbound: check, asksBeforePrivateTextLeaves: true)
        let secrets = (PrivacyExamples.details + PrivacyExamples.passwords)
            .filter { $0.found.contains { $0.kind.neverLeaves } }.map(\.text) + PrivacyExamples.keys
        for text in secrets {
            let answer = try OutboundTests().answer([web], text: ChatText(personWrote: [text]))
            #expect(await pipeline.run(toolCall("web_search", ["query": text]), in: answer).status == .refused, "\(text)")
        }
        #expect(secrets.count > 20 && ran.withLock { $0 } == 0 && approver.asked.isEmpty)

        let answer = try OutboundTests().answer([web])
        #expect(await pipeline.run(toolCall("web_search", ["query": "who is 555-010-0142"]), in: answer).status == .declined)
        #expect(approver.asked.first?.presentation.marks?.map(\.text) == ["555-010-0142"])
        #expect(await pipeline.run(toolCall("web_search", ["query": "who is Taylor Swift"]), in: answer).status == .ran)
        #expect(approver.asked.count == 1 && ran.withLock { $0 } == 1, "a name raises no question")
    }

    /// Known limits of the password rules.
    @Test(arguments: PrivacyExamples.unseenPasswords + ["reset netflix password", "how to change a sim PIN"])
    func aMentionAloneIsClear(text: String) async {
        #expect(await check.check(request(text), personWrote: []) == .clear)
    }

    /// Known, and accepted: better once too often.
    @Test(arguments: PrivacyExamples.needlessQuestions)
    func theseAskWithoutNeed(text: String) async {
        guard case .review = await check.check(request(text), personWrote: []) else {
            Issue.record("not asked about")
            return
        }
    }
}
