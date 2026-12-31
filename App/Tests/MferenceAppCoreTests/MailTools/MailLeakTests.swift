import Foundation
@testable import MferenceAppCore
import Synchronization
import Testing

/// `check_leaks`: a public list, the same request for everyone, compared on
/// this Mac. The list here is made up, in the shape the real one has.
@MainActor
@Suite struct MailLeakTests {
    nonisolated static let list = """
        [{"Name":"Skyline","Title":"Skyline Air","Domain":"skyline.example","BreachDate":"2024-03-02",
          "DataClasses":["Email addresses","Passwords"],"IsVerified":true,"IsFabricated":false,"IsSpamList":false,"IsSensitive":false,"Extra":1},
         {"Name":"Skyline2","Title":"Skyline Air (2019)","Domain":"skyline.example","BreachDate":"2019-01-01",
          "DataClasses":["Email addresses"],"IsVerified":false,"IsFabricated":false,"IsSpamList":false,"IsSensitive":false},
         {"Name":"Post","Title":"Post Mail","Domain":"yahoo.com","BreachDate":"2016-01-01",
          "DataClasses":["Passwords"],"IsVerified":true,"IsFabricated":false,"IsSpamList":false,"IsSensitive":false},
         {"Name":"Fake","Title":"Fake","Domain":"old.example","BreachDate":"2020-01-01",
          "DataClasses":["Passwords"],"IsVerified":false,"IsFabricated":true,"IsSpamList":false,"IsSensitive":false},
         {"Name":"Spam","Title":"Spam list","Domain":"example.com","BreachDate":"2020-01-01",
          "DataClasses":["Email addresses"],"IsVerified":true,"IsFabricated":false,"IsSpamList":true,"IsSensitive":false},
         {"Name":"NoSite","Title":"Collection","Domain":"","BreachDate":"2020-01-01",
          "DataClasses":["Passwords"],"IsVerified":true,"IsFabricated":false,"IsSpamList":false,"IsSensitive":false},
         {"Name":"Other","Title":"Never Used","Domain":"line.example","BreachDate":"2020-01-01",
          "DataClasses":["Passwords"],"IsVerified":true,"IsFabricated":false,"IsSpamList":false,"IsSensitive":false},
         {"Name":"Secret","Title":"Secret Dates","Domain":"dates.example","BreachDate":"2021-01-01",
          "DataClasses":["Passwords"],"IsVerified":true,"IsFabricated":false,"IsSpamList":false,"IsSensitive":true}]
        """

    static let messages = [
        MailToolsTests.message(1, "Skyline Air", "no-reply@mail.skyline.example", "Your receipt", daysAgo: 3),
        MailToolsTests.message(2, "Skyline Air", "news@skyline.example", "Welcome", daysAgo: 900),
        MailToolsTests.message(3, "Ana", "ana@yahoo.com", "Lunch?", daysAgo: 1),
        MailToolsTests.message(4, "Old Shop", "shop@old.example", "Sale", daysAgo: 5),
        MailToolsTests.message(5, "Priya Raman", "priya@example.com", "Review", daysAgo: 5),
        MailToolsTests.message(6, "Scam", "win@line.example", "You won", daysAgo: 5, in: "Junk"),
    ]

    /// The addresses fetched, and an answer over made-up mail and the list.
    final class Requests: Sendable {
        private let urls = Mutex<[URL]>([])
        var all: [URL] { urls.withLock { $0 } }
        func add(_ url: URL) { urls.withLock { $0.append(url) } }
    }

    func check(messages: [MailMessageSummary] = messages, accounts: [MailAccount] = [], list: @escaping @Sendable () throws -> Data = { Data(MailLeakTests.list.utf8) },
               requests: Requests = Requests(), access: WebAccess = .open, web: Bool = true, times: Int = 1,
               approver: ScriptedApprover? = nil) async throws -> ToolCallResult {
        let mail = InMemoryMailSource(messages: messages, accounts: accounts)
        let plugin = MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true,
                                     now: { MailToolsTests.noon }, breaches: BreachList { url in
            requests.add(url)
            return try list()
        })
        let registry = ToolRegistry()
        _ = try registry.register(plugin)
        var areas = ToolAreasInUse()
        areas.use("mail")
        let made = registry.makeAnswer(for: ToolRequest(conversation: UUID(), chips: web ? [.web] : [], settings: MailToolsTests.reading, areas: areas),
                                       mayLeaveMac: { access })
        let answer = try #require(made)
        let pipeline = ToolPipeline(approvals: approver ?? ScriptedApprover(Array(repeating: .approveOnce, count: times)), asksBeforePrivateTextLeaves: true)
        // What else the mail tools do loads nothing.
        for other in ["list_newsletters", "list_recurring_charges"] { _ = await pipeline.run(toolCall(other), in: answer) }
        #expect(requests.all.isEmpty)
        var result = await pipeline.run(toolCall("check_leaks"), in: answer)
        for _ in 1..<times { result = await pipeline.run(toolCall("check_leaks"), in: answer) }
        return result
    }

    @Test func namesTheServicesThatHadABreach() async throws {
        let result = try await check()
        let text = result.outcome.content
        #expect(text.hasPrefix("2 breaches at services among the 4 services seen in the person's mail"))
        #expect(text.contains("- Skyline Air (skyline.example): breach of 2024-03-02. Exposed: Email addresses, Passwords. "
                              + "First email from it here: 29 March 2024."))
        #expect(text.contains("- Skyline Air (2019) (skyline.example): breach of 2019-01-01, not verified."))
        // A friend's address, a made-up breach, a spam list, Junk, and a name
        // that only ends the same.
        for absent in ["Post Mail", "Fake", "Spam list", "Never Used", "Collection"] { #expect(!text.contains(absent)) }
        #expect(text.contains("compared on this Mac with 5 known breaches"), "only those that name a service")
        #expect(text.contains("never say that the person's data was leaked"))
        #expect(!text.contains("sensitive"), "nothing to say when there is none")
    }

    /// Only the newest mail is looked at, so the first seen may not be the first.
    @Test func olderMailMayHaveComeBefore() throws {
        let list = try JSONDecoder().decode([Breach].self, from: Data(Self.list.utf8))
        let matches = LeakCheck.matches(LeakCheck.services(in: Self.messages, accounts: []), breaches: list)
        for (isCut, end) in [(true, "29 March 2024 or earlier."), (false, "29 March 2024.")] {
            #expect(LeakCheck.text(matches, services: 4, breaches: 5, since: nil, isCut: isCut).contains("First email from it here: " + end))
        }
    }

    /// That the person had an account on a dating site is not for the chat,
    /// which may be read over their shoulder: how many, and no more.
    @Test func aSensitiveServiceIsCountedAndNotNamed() async throws {
        let dates = MailToolsTests.message(7, "Secret Dates", "hello@dates.example", "New match", daysAgo: 2)
        let both = try await check(messages: Self.messages + [dates]).outcome.content
        #expect(both.hasPrefix("3 breaches at services among the 5 services") && both.contains("- Skyline Air (skyline.example)"))
        #expect(both.contains("1 of them is at services the list marks as sensitive"))
        let alone = try await check(messages: [dates]).outcome.content
        #expect(alone.hasPrefix("1 breach at services among the 1 service") && alone.contains("1 of them is at services"))
        for text in [both, alone] {
            for absent in ["Secret", "dates.example", "2021-01-01"] { #expect(!text.contains(absent)) }
        }
    }

    /// The person's own provider is a service they use.
    @Test func theirOwnMailProviderCounts() async throws {
        let text = try await check(accounts: [MailAccount(id: "A", name: "me@yahoo.com")]).outcome.content
        #expect(text.contains("- Post Mail (yahoo.com): breach of 2016-01-01. Exposed: Passwords."))
        #expect(!text.contains("me@"))
    }

    /// The model can ask for the check, but only the person starts it.
    @Test func nothingIsLoadedWithoutAYes() async throws {
        let requests = Requests(), approver = ScriptedApprover([.decline])
        #expect(try await check(requests: requests, approver: approver).status == .declined)
        #expect(requests.all.isEmpty && approver.asked.count == 1)
        let card = try #require(approver.asked.first?.presentation)
        #expect(card.title == "Check for leaks" && card.summary.hasPrefix("Have I Been Pwned"))
        #expect(card.preview?.contains("https://haveibeenpwned.com/api/v3/breaches") == true)
        #expect(card.preview?.contains("says nothing about you") == true)
    }

    /// The one request is the same for everyone.
    @Test func sendsNothingAboutThePerson() async throws {
        let requests = Requests()
        let cached = try await check(accounts: [MailAccount(id: "A", name: "me@yahoo.com")], requests: requests, times: 3)
        #expect(cached.outcome.madeProgress == false)
        #expect(ToolResultMark(cached) == .done)
        #expect(requests.all == [URL(string: "https://haveibeenpwned.com/api/v3/breaches")!], "once, without a word added")
        let plugin = MailToolsPlugin(source: InMemoryMailSource(), permissions: RecordingPermissionBroker(), errands: true)
        let spec = try #require(plugin.tools.first { $0.name == "check_leaks" })
        #expect(spec.leavesMac && spec.effect == .leavesMac)
        #expect(plugin.outbound(for: toolCall("check_leaks")) == OutboundContent(
            destination: "haveibeenpwned.com",
            fields: [OutboundField("Request", "The public list of breaches: https://haveibeenpwned.com/api/v3/breaches")]))
        let none = Requests()
        #expect(try await check(requests: none, access: .offline).status == .refused)
        #expect(try await check(requests: none, access: .offInSettings).status == .refused)
        #expect(try await check(requests: none, web: false).status == .refused)
        #expect(none.all.isEmpty)
    }

    @Test(arguments: [WebAccess.offline, .offInSettings])
    func leakCheckRechecksWebAfterReadingMail(_ access: WebAccess) async throws {
        let mail = CountingMailSource(InMemoryMailSource(messages: Self.messages))
        let requests = Requests(), now = MailToolsTests.noon
        let list = BreachList { url in
            requests.add(url)
            return Data(Self.list.utf8)
        }
        // Cover both an empty cache and a list that needs refreshing.
        if access == .offInSettings { _ = try await list.breaches(now: now.addingTimeInterval(-86_400)) }
        let before = requests.all
        let plugin = MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true,
                                     now: { now }, breaches: list)
        let registry = ToolRegistry()
        _ = try registry.register(plugin)
        var areas = ToolAreasInUse()
        areas.use("mail")
        let request = ToolRequest(conversation: UUID(), chips: [.web], settings: MailToolsTests.reading, areas: areas)
        let changedDuring = access == .offline ? "messages" : "accounts"
        let made = registry.makeAnswer(for: request, mayLeaveMac: {
            await mail.calls.contains(changedDuring) ? access : .open
        })
        let answer = try #require(made)
        let pipeline = ToolPipeline(approvals: ScriptedApprover([.approveOnce]), asksBeforePrivateTextLeaves: true)
        let result = await pipeline.run(toolCall("check_leaks"), in: answer)
        #expect(await mail.calls.contains(changedDuring))
        #expect(requests.all == before)
        #expect(ToolResultMark(result) == .notRun)
        #expect(result.outcome.madeProgress == false)
        #expect(result.outcome.content.hasPrefix("Stopped before the list was loaded, so nothing was compared."))
        #expect(!result.outcome.steps.contains { $0.kind == .failed })
        #expect(result.outcome.citations.isEmpty)
    }

    /// The real list, from a file: it may not be passed on, so it is not here.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["MFERENCE_BREACH_LIST"] != nil))
    func readsTheRealList() async throws {
        let path = try #require(ProcessInfo.processInfo.environment["MFERENCE_BREACH_LIST"])
        let list = try await BreachList(fetch: { _ in try Data(contentsOf: URL(filePath: path)) }).breaches()
        let usable = list.filter(\.isAboutAService)
        #expect(list.count > 900 && usable.count > 900)
        // Each is found by mail from its domain, or from a name below it.
        let missed = usable.filter { breach in
            let mail = MailToolsTests.message(1, "S", "news@mail.\(breach.domain)", "Welcome")
            return !LeakCheck.matches(LeakCheck.services(in: [mail], accounts: []), breaches: list).contains { $0.breach == breach }
        }
        #expect(missed.isEmpty, "\(missed.map(\.domain))")
        // Everything at once: sensitive ones are counted, never named.
        let all = usable.map { LeakCheck.Service(domain: $0.domain.lowercased(), firstSeen: nil) }
        let text = LeakCheck.text(LeakCheck.matches(all, breaches: list), services: all.count, breaches: usable.count, since: nil)
        for breach in usable where breach.isSensitive { #expect(!text.contains("(\(breach.domain))")) }
        #expect(text.contains("https://haveibeenpwned.com") && text.count < 40_000)
    }

    /// The source wants to know which app asks. Pages still get a browser's name.
    @Test func onlyThisRequestSaysItIsMference() async throws {
        let server = try LoopbackServer { _ in MailUnsubscribeTests.yes }
        defer { server.stop() }
        let base = try await server.start(), allowlist = WebAllowlist()
        allowlist.setSearchBase(base)
        _ = try await BreachList.client(allowlist).get(base, accept: "application/json")
        _ = try await WebHTTP(allowlist: allowlist).get(base)
        // "\r\n" is one character.
        let agents = server.requests.compactMap { request in
            request.split(separator: "\r\n").first { $0.lowercased().hasPrefix("user-agent: ") }.map { String($0.dropFirst(12)) }
        }
        #expect(agents == ["Mference", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
            + "(KHTML, like Gecko) Version/26.0 Safari/605.1.15"])
        let names = server.requests[0].split(separator: "\r\n").dropFirst().map { $0.prefix { $0 != ":" }.lowercased() }
        #expect(Set(names).isSubset(of: ["host", "accept", "accept-language", "accept-encoding", "connection", "user-agent",
                                         "priority"]))
    }

    /// Loaded again the next day, not sooner.
    @Test func theListIsKeptForADay() async throws {
        let requests = Requests(), now = MailToolsTests.noon
        let list = BreachList { url in
            requests.add(url)
            return Data(Self.list.utf8)
        }
        for (hours, loads) in [(0.0, 1), (23, 1), (25, 2)] {
            #expect(try await list.breaches(now: now.addingTimeInterval(hours * 3_600)).count == 8)
            #expect(requests.all.count == loads)
        }
    }

    /// The licence asks for the name and a link.
    @Test func creditsTheSource() async throws {
        let result = try await check()
        #expect(result.outcome.content.hasSuffix(
            "Source: Have I Been Pwned (https://haveibeenpwned.com) [1]. Name it with that link."))
        #expect(result.outcome.citations.map(\.url) == [URL(string: "https://haveibeenpwned.com")!])
    }

    @Test func aListThatDidNotComeIsNotAllClear() async throws {
        for list in ["[]", "<html>busy</html>", nil] as [String?] {
            let result = try await check(list: {
                guard let list else { throw WebError.badStatus(503) }
                return Data(list.utf8)
            })
            #expect(result.outcome.content.hasPrefix("The list of breaches could not be loaded, so nothing was compared."))
            #expect(result.outcome.steps.first?.kind == .failed)
            #expect(ToolResultMark(result) == .failed)
        }
    }

    @Test func findingNoneIsNotAPromise() async throws {
        let text = try await check(list: { Data(Self.list.replacing("skyline.example", with: "elsewhere.example").utf8) })
            .outcome.content
        #expect(text.hasPrefix("None of the 4 services seen in the person's mail"))
        #expect(text.contains("That does not show that no account was in a breach"))
    }
}
