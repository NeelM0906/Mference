import Foundation
@testable import MferenceAppCore
import Network
import Synchronization
import Testing

/// A web server on this Mac that remembers what it was sent.
final class LoopbackServer: Sendable {
    private let listener: NWListener
    private let received = Mutex<[String]>([])
    /// The raw requests, in order.
    var requests: [String] { received.withLock { $0 } }

    /// `answer`: the raw answer to a request's path; nil never answers.
    init(answer: @escaping @Sendable (String) -> String?) throws {
        let parameters = NWParameters.tcp
        parameters.requiredInterfaceType = .loopback
        listener = try NWListener(using: parameters, on: .any)
        listener.newConnectionHandler = { [weak self] connection in
            connection.start(queue: .global())
            self?.read(connection, soFar: Data(), answer: answer)
        }
    }

    func start() async throws -> URL {
        let ready = AsyncStream<NWListener.State> { stream in
            listener.stateUpdateHandler = { stream.yield($0) }
        }
        listener.start(queue: .global())
        for await state in ready {
            if case .ready = state, let port = listener.port { return URL(string: "http://127.0.0.1:\(port.rawValue)")! }
            if case .failed(let error) = state { throw error }
        }
        throw CancellationError()
    }

    func stop() { listener.cancel() }

    private func read(_ connection: NWConnection, soFar: Data, answer: @escaping @Sendable (String) -> String?) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [weak self] data, _, done, _ in
            guard let self else { return }
            let all = soFar + (data ?? Data())
            let text = String(decoding: all, as: UTF8.self)
            guard let end = text.range(of: "\r\n\r\n") else {
                if !done { read(connection, soFar: all, answer: answer) }
                return
            }
            let length = text.firstMatch(of: /(?i)content-length: (\d+)/).flatMap { Int($0.output.1) } ?? 0
            guard text[end.upperBound...].utf8.count >= length else {
                if !done { read(connection, soFar: all, answer: answer) }
                return
            }
            received.withLock { $0.append(text) }
            let path = text.split(separator: " ").dropFirst().first.map(String.init) ?? ""
            guard let reply = answer(path) else { return }
            connection.send(content: Data(reply.utf8), completion: .contentProcessed { _ in connection.cancel() })
        }
    }
}

/// Does something while each card waits, then approves it.
actor ActingApprover: ToolApprovalAsking {
    private var actions: [@Sendable () async -> Void]
    init(_ actions: [@Sendable () async -> Void]) { self.actions = actions }

    func approvalGranted(_ grant: ToolGrant, conversation: UUID?) async -> Bool { false }
    func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
        if !actions.isEmpty { await actions.removeFirst()() }
        return .approveOnce
    }
}

/// The answers of another one, with the boxes `ticks` says yes to.
struct TickingApprover: ToolApprovalAsking {
    let base: any ToolApprovalAsking
    var ticks: @Sendable (ToolChoice) -> Bool = { _ in true }

    func approvalGranted(_ grant: ToolGrant, conversation: UUID?) async -> Bool {
        await base.approvalGranted(grant, conversation: conversation)
    }
    func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer { await base.requestApproval(request) }
    func requestReply(_ request: ToolApprovalRequest) async -> ToolApprovalReply {
        let answer = await base.requestApproval(request)
        return ToolApprovalReply(answer, chosen: request.presentation.choices.map { Set($0.filter(ticks).map(\.id)) })
    }
}

/// `unsubscribe`: only the senders ticked on the card are contacted, once each,
/// with the standard text and nothing else.
@MainActor
@Suite struct MailUnsubscribeTests {
    nonisolated static let yes = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"

    /// The client over a server on this Mac, which the app itself refuses.
    static func client(timeout: TimeInterval = 5) -> UnsubscribeClient {
        UnsubscribeClient(timeout: timeout, mayReach: { $0.host() == "127.0.0.1" })
    }

    // MARK: The request

    @Test func sendsTheStandardTextAndNothingElse() async throws {
        let server = try LoopbackServer { _ in Self.yes }
        defer { server.stop() }
        let url = try await server.start().appending(path: "u").appending(queryItems: [URLQueryItem(name: "id", value: "7")])
        #expect(await Self.client().send(to: url) == .accepted)
        let request = try #require(server.requests.first)
        #expect(server.requests.count == 1)
        #expect(request.hasPrefix("POST /u?id=7 HTTP/1.1\r\n"))
        #expect(request.hasSuffix("\r\n\r\nList-Unsubscribe=One-Click"))
        let names = request.split(separator: "\r\n").dropFirst().prefix { $0.contains(": ") }
            .map { $0.prefix { $0 != ":" }.lowercased() }
        #expect(Set(names).isSubset(of: ["host", "content-type", "content-length", "connection", "accept",
                                         "user-agent", "accept-language", "accept-encoding", "priority"]))
        #expect(request.contains("application/x-www-form-urlencoded"))
        #expect(request.contains("\r\nUser-Agent: Mozilla/5.0 (Macintosh)\r\n") && request.contains("\r\nAccept-Language: en\r\n"),
                "it does not say which app asks, or in which language")
    }

    /// A redirect is not followed, to the same place or another.
    @Test func followsNoRedirect() async throws {
        let elsewhere = try LoopbackServer { _ in Self.yes }
        defer { elsewhere.stop() }
        let target = try await elsewhere.start()
        let server = try LoopbackServer { path in
            "HTTP/1.1 302 Found\r\nLocation: \(path == "/away" ? "\(target)/x" : "/done")\r\n"
                + "Content-Length: 0\r\nConnection: close\r\n\r\n"
        }
        defer { server.stop() }
        let base = try await server.start()
        #expect(await Self.client().send(to: base.appending(path: "away")) == .refused(status: 302))
        #expect(await Self.client().send(to: base.appending(path: "same")) == .refused(status: 302))
        #expect(server.requests.count == 2)
        #expect(elsewhere.requests.isEmpty)
    }

    @Test func saysWhenItIsNotAYes() async throws {
        let server = try LoopbackServer { path in
            path == "/silent" ? nil : path == "/closed" ? "" : "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        }
        defer { server.stop() }
        let base = try await server.start()
        #expect(await Self.client().send(to: base.appending(path: "gone")) == .refused(status: 404))
        #expect(await Self.client(timeout: 0.5).send(to: base.appending(path: "silent")) == .unknown)
        #expect(await Self.client().send(to: base.appending(path: "closed")) == .unknown)
        #expect(server.requests.count == 3, "each once, whatever comes back")
    }

    /// A server that asks for a sign-in gets none, and no second request.
    @Test(arguments: ["Basic realm=\"x\"", "Negotiate", "NTLM"])
    func neverSignsIn(method: String) async throws {
        let server = try LoopbackServer { _ in
            "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: \(method)\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        }
        defer { server.stop() }
        #expect(await Self.client().send(to: try await server.start()) == .refused(status: 401))
        #expect(server.requests.count == 1 && !server.requests[0].localizedCaseInsensitiveContains("authorization:"))
    }

    /// Every address a name leads to must be a public one.
    @Test(arguments: [(["93.184.215.14"], true), (["10.0.0.5"], false), (["93.184.215.14", "192.168.0.10"], false),
                      (["::1"], false), ([], false)] as [([String], Bool)])
    func aNameThatLeadsHomeIsNotPublic(addresses: [String], isPublic: Bool) async throws {
        let found = addresses.compactMap { IPAddress($0) }
        #expect(found.count == addresses.count)
        let url = try #require(URL(string: "https://shop.example/u"))
        #expect(await UnsubscribeClient.isPublic(url, resolver: { _ in found }) == isPublic)
    }

    /// The app's own client never reaches this Mac or its network.
    @Test(arguments: ["http://example.com/u", "https://127.0.0.1/u", "https://localhost/u", "https://10.0.0.1/u",
                      "https://printer.local/u", "https://127.0.0.%31/u", "https://a.example:22/u"])
    func refusesWhatIsNotPublic(address: String) async throws {
        #expect(await UnsubscribeClient().send(to: try #require(URL(string: address))) == .notSent)
    }

    // MARK: The tool

    /// The tool over the made-up newsletters, its requests going to a server
    /// on this Mac under the host's name ("/skyline.example/u/1").
    struct Fixture {
        let server: LoopbackServer
        let mail: InMemoryMailSource
        let approver: ScriptedApprover
        /// Another answer in the same app session.
        let newAnswer: @MainActor () throws -> ToolAnswer
        let answer: ToolAnswer
        let pipeline: ToolPipeline
        var contacted: Set<String> { Set(server.requests.compactMap { $0.split(separator: " ").dropFirst().first.map(String.init) }) }

        func run(_ call: ToolCall) async -> ToolCallResult { await pipeline.run(call, in: answer) }

        /// The ids `list_newsletters` gives, by sender address.
        func ids() async -> [String: String] {
            let text = await run(toolCall("list_newsletters")).outcome.content
            return Dictionary(uniqueKeysWithValues: text.matches(of: /- id (n[0-9a-f]{16}): (\S+) \(/).map {
                (String($0.output.2), String($0.output.1))
            })
        }
    }

    static let deals = [
        MailNewsletterTests.mailing(1, "Skyline Deals", "deals@skyline.example", link: "<https://skyline.example/u/1>", daysAgo: 1),
        // One of two similar senders: this one is kept.
        MailNewsletterTests.mailing(2, "Skyline Deals", "deals@skyline-air.example", link: "<https://skyline-air.example/u/2>", daysAgo: 2),
        MailNewsletterTests.mailing(3, "Old Shop", "shop@old.example", link: "<https://old.example/u/3>", daysAgo: 3),
        MailNewsletterTests.mailing(4, "Broken", "news@broken.example", link: "<https://broken.example/u/4>", daysAgo: 4),
        MailNewsletterTests.mailing(5, "By mail", "list@post.example", link: "<mailto:off@post.example>", post: nil, daysAgo: 5),
        MailNewsletterTests.mailing(6, "Mixed", "mixed@prize.example", link: "<https://prize.example/u/6>", daysAgo: 6),
        MailNewsletterTests.mailing(7, "Mixed", "mixed@prize.example", link: "<https://prize.example/u/7>", daysAgo: 1, in: "Junk"),
    ]

    func fixture(_ answers: [ToolApprovalAnswer] = [], web: Bool = true, mode: ToolPermissionMode = .askFirst,
                 access: WebAccess = .open, mailings: [MailNewsletterTests.Mailing] = deals,
                 ticks: @escaping @Sendable (ToolChoice) -> Bool = { _ in true }) async throws -> Fixture {
        let server = try LoopbackServer { path in
            path.contains("broken") ? "HTTP/1.1 500 Oops\r\nContent-Length: 0\r\nConnection: close\r\n\r\n" : Self.yes
        }
        let base = try await server.start()
        let mail = InMemoryMailSource(messages: mailings.map(\.message), bodies: Dictionary(
            uniqueKeysWithValues: mailings.map { ($0.message.messageID, MailBody(text: "Text", headers: $0.headers)) }))
        let plugin = MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true,
                                     now: { MailNewsletterTests.now }, send: { url in
            await Self.client().send(to: base.appending(path: (url.host() ?? "") + url.path()))
        })
        let registry = ToolRegistry()
        _ = try registry.register(plugin)
        var areas = ToolAreasInUse()
        areas.use("mail")
        let request = ToolRequest(conversation: UUID(), mode: mode, chips: web ? [.web] : [], settings: MailToolsTests.reading, areas: areas)
        let newAnswer: @MainActor () throws -> ToolAnswer = {
            let made = registry.makeAnswer(for: request, mayLeaveMac: { access })
            return try #require(made)
        }
        let approver = ScriptedApprover(answers)
        return Fixture(server: server, mail: mail, approver: approver, newAnswer: newAnswer, answer: try newAnswer(),
                       pipeline: ToolPipeline(approvals: TickingApprover(base: approver, ticks: ticks), asksBeforePrivateTextLeaves: true))
    }

    func leave(_ ids: [String?]) throws -> ToolCall {
        let ids = try ids.map { ToolJSON.string(try #require($0)) }
        return ToolCall(id: "u", name: "unsubscribe", arguments: .object(["ids": .array(ids)]), argumentsJSON: "{}")
    }

    @Test func onlyTheChosenSendersAreContacted() async throws {
        let fixture = try await fixture([.approveOnce])
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        #expect(fixture.server.requests.isEmpty, "listing contacts nobody")
        let result = await fixture.run(try leave([ids["deals@skyline.example"], ids["shop@old.example"],
                                                  ids["news@broken.example"]]))
        #expect(result.status == .ran && result.effect == .sends)
        #expect(fixture.contacted == ["/skyline.example/u/1", "/old.example/u/3", "/broken.example/u/4"])
        #expect(fixture.server.requests.count == 3, "each once")
        let text = result.outcome.content
        #expect(text.hasPrefix("2 of 3 senders took the request to stop."))
        #expect(text.contains("deals@skyline.example (Skyline Deals): took the request."))
        #expect(text.contains("news@broken.example (Broken): did not confirm the request (its server answered 500), so it "
                              + "is not known whether it counted."))
        #expect(!text.localizedCaseInsensitiveContains("unsubscribed"), "nobody knows that yet")
        #expect(result.outcome.madeProgress == true)
    }

    @Test func oneCardListsEverySenderAndItsWholeAddress() async throws {
        let fixture = try await fixture([.decline])
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        let result = await fixture.run(try leave([ids["deals@skyline.example"], ids["shop@old.example"]]))
        #expect(result.status == .declined)
        #expect(fixture.approver.asked.count == 1)
        let request = try #require(fixture.approver.asked.first)
        #expect(!request.mayAllowForChat)
        #expect(request.presentation.summary.hasPrefix("2 senders. This includes “"), "and what private text goes out")
        #expect(request.presentation.choices == [
            ToolChoice(id: ids["deals@skyline.example"]!, title: "deals@skyline.example (Skyline Deals)",
                       detail: "https://skyline.example/u/1", isOn: false),
            ToolChoice(id: ids["shop@old.example"]!, title: "shop@old.example (Old Shop)", detail: "https://old.example/u/3",
                       isOn: false),
        ])
        #expect(request.presentation.preview?.contains("List-Unsubscribe=One-Click") == true)
        #expect(fixture.server.requests.isEmpty)
    }

    /// A sender that names each mailing: leaving may not end all of its mail.
    @Test func theCardSaysWhenItIsOneOfSeveralLists() async throws {
        let campaigns = (0..<6).map { MailNewsletterTests.mailing(Int64($0), "Shop", "news@shop.example",
                                                                  link: "<https://shop.example/u/\($0)>",
                                                                  list: "Campaign \($0) <c\($0).shop.example>", daysAgo: Double($0)) }
            + [Self.deals[6]]
        let fixture = try await fixture([.decline], mailings: campaigns)
        defer { fixture.server.stop() }
        _ = await fixture.run(try leave([await fixture.ids()["news@shop.example"]]))
        #expect(fixture.approver.asked.first?.presentation.choices?.map(\.title)
            == ["news@shop.example (Shop) (only one of its several lists)"])
    }

    /// Sending asks in every mode but Read only, which refuses it.
    @Test(arguments: ToolPermissionMode.allCases)
    func nothingIsSentWithoutAYes(mode: ToolPermissionMode) async throws {
        let fixture = try await fixture([.decline], mode: mode)
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        let result = await fixture.run(try leave([ids["shop@old.example"]]))
        #expect(result.status == (mode == .readOnly ? .refused : .declined))
        #expect(fixture.server.requests.isEmpty)
    }

    @Test func webOffOrOfflineSendsNothing() async throws {
        for (web, access) in [(false, WebAccess.open), (true, .offline), (true, .offInSettings)] {
            let fixture = try await fixture([.approveOnce], web: web, access: access)
            defer { fixture.server.stop() }
            let ids = await fixture.ids()
            #expect(ids.count == 6, "listing stays on this Mac")
            #expect(await fixture.run(try leave([ids["shop@old.example"]])).status == .refused)
            #expect(fixture.approver.asked.isEmpty && fixture.server.requests.isEmpty)
        }
    }

    @Test func unsubscribeRechecksOfflineAfterJunk() async throws {
        let mail = CountingMailSource(MailNewsletterTests().source(Self.deals))
        let plugin = MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true,
                                     now: { MailNewsletterTests.now }, mayReach: { _ in
            Issue.record("DNS started while Offline")
            return true
        }, send: { _ in
            Issue.record("POST started while Offline")
            return .accepted
        })
        let registry = ToolRegistry()
        _ = try registry.register(plugin)
        var areas = ToolAreasInUse()
        areas.use("mail")
        let request = ToolRequest(conversation: UUID(), chips: [.web], settings: MailToolsTests.reading, areas: areas)
        let pipeline = ToolPipeline(approvals: TickingApprover(base: ScriptedApprover([.approveOnce])),
                                    asksBeforePrivateTextLeaves: true)
        let open = registry.makeAnswer(for: request, mayLeaveMac: { .open })
        let listing = try #require(open)
        let text = await pipeline.run(toolCall("list_newsletters"), in: listing).outcome.content
        let id = try #require(text.firstMatch(of: /id (n[0-9a-f]{16}): shop@old/)?.output.1)
        let before = await mail.calls.count { $0 == "messages" }
        let made = registry.makeAnswer(for: request, mayLeaveMac: {
            await mail.calls.count { $0 == "messages" } > before ? .offline : .open
        })
        let answer = try #require(made)
        let result = await pipeline.run(try leave([String(id)]), in: answer)
        #expect(await mail.calls.count { $0 == "messages" } > before)
        #expect(result.outcome.madeProgress == false)
        #expect(result.outcome.content.contains("Nobody was contacted"))
    }

    /// Stop while one sender is still resolving and the other's POST has already started.
    @Test func unsubscribeRechecksStopAfterDNS() async throws {
        let resolving = Mutex(false), sent = Mutex<[String]>([])
        let hold = AsyncStream<Void>.makeStream()
        defer { hold.continuation.finish() }
        let plugin = MailToolsPlugin(source: MailNewsletterTests().source(Self.deals),
                                     permissions: RecordingPermissionBroker(), errands: true,
                                     now: { MailNewsletterTests.now }, mayReach: { url in
            if url.host() == "old.example" {
                resolving.withLock { $0 = true }
                for await _ in hold.stream {}
            }
            return true
        }, send: { url in
            sent.withLock { $0.append(url.host() ?? "") }
            return .accepted
        })
        let registry = ToolRegistry()
        _ = try registry.register(plugin)
        var areas = ToolAreasInUse()
        areas.use("mail")
        let request = ToolRequest(conversation: UUID(), chips: [.web], settings: MailToolsTests.reading, areas: areas)
        let made = registry.makeAnswer(for: request, mayLeaveMac: { .open })
        let answer = try #require(made)
        let log = EventLog()
        let pipeline = ToolPipeline(approvals: TickingApprover(base: ScriptedApprover([.approveOnce, .approveOnce])),
                                    asksBeforePrivateTextLeaves: true, record: log.append)
        let text = await pipeline.run(toolCall("list_newsletters"), in: answer).outcome.content
        let shop = try #require(text.firstMatch(of: /id (n[0-9a-f]{16}): shop@old/)?.output.1)
        let deals = try #require(text.firstMatch(of: /id (n[0-9a-f]{16}): deals@skyline\.example/)?.output.1)
        let call = try leave([String(shop), String(deals)])
        let task = Task { await pipeline.run(call, in: answer) }
        await waitUntil("one send and one DNS lookup") { resolving.withLock { $0 } && sent.withLock { !$0.isEmpty } }
        task.cancel()
        #expect(await task.value.status == .stillRunning)
        hold.continuation.finish()
        await waitUntil("the final unsubscribe result") { log.late != nil }
        let result = try #require(log.late)
        #expect(sent.withLock { $0 } == ["skyline.example"])
        #expect(result.outcome.madeProgress == true)
        #expect(result.outcome.content.hasPrefix("1 of 2 senders took the request"))
        #expect(result.outcome.content.contains("deals@skyline.example (Skyline Deals): took the request."))
        #expect(result.outcome.content.contains("shop@old.example (Old Shop): was not contacted"))
        #expect(await pipeline.run(try leave([String(deals)]), in: answer).status == .badArguments)
        let retry = await pipeline.run(try leave([String(shop)]), in: answer)
        #expect(retry.outcome.content.hasPrefix("1 of 1 sender took the request"))
        #expect(sent.withLock { $0 } == ["skyline.example", "old.example"])
    }

    /// Junk is never contacted, nor is a sender nobody listed, or one that
    /// would need more than the one request.
    @Test func aCardNeverHoldsASenderThatMustNotBeContacted() async throws {
        let fixture = try await fixture([.approveOnce, .approveOnce, .approveOnce, .approveOnce])
        defer { fixture.server.stop() }
        let unlisted = await fixture.run(try leave(["n12345678"]))
        #expect(unlisted.status == .badArguments && unlisted.outcome.content.contains("Call list_newsletters"))
        let ids = await fixture.ids()
        for address in ["mixed@prize.example", "list@post.example"] {
            let result = await fixture.run(try leave([ids["shop@old.example"], ids[address]]))
            #expect(result.status == .badArguments, "the whole card is refused, not trimmed")
        }
        #expect(await fixture.run(try leave([])).status == .badArguments)
        #expect(fixture.approver.asked.isEmpty && fixture.server.requests.isEmpty)
    }

    /// The person moves a sender's mail to Junk after the list was made, or
    /// while the card waits.
    @Test(arguments: [false, true])
    func junkIsLookedAtAgainBeforeSending(whileCardWaits: Bool) async throws {
        let fixture = try await fixture([.approveOnce])
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        let call = try leave([ids["deals@skyline.example"], ids["shop@old.example"]])
        let mail = fixture.mail
        let junk = MailNewsletterTests.mailing(20, "Old Shop", "Shop@Old.example", link: nil, daysAgo: 0, in: "Junk").message
        let move: @Sendable () async -> Void = { await mail.setMessages(Self.deals.map(\.message) + [junk]) }
        if !whileCardWaits { await move() }
        let pipeline = ToolPipeline(approvals: TickingApprover(base: ActingApprover(whileCardWaits ? [move] : [])), asksBeforePrivateTextLeaves: true)
        let text = await pipeline.run(call, in: fixture.answer).outcome.content
        #expect(fixture.contacted == ["/skyline.example/u/1"])
        #expect(text.contains("shop@old.example (Old Shop): was not contacted, because it has mail in Junk"))
        #expect(await fixture.run(call).status == .badArguments, "from now on it does not get on a card")
        #expect(await fixture.run(toolCall("list_newsletters")).outcome.content.contains(
            /shop@old\.example .* Also in Junk, so it is never contacted\./))
        #expect(await fixture.run(call).status == .badArguments, "nor after another look at the list")
    }

    /// Apple Mail's index is read from a copy, so it must be copied again.
    @Test func theStoreIsOpenedAgainBeforeSending() async throws {
        let mail = CountingMailSource(InMemoryMailSource(messages: Self.deals.map(\.message), bodies: Dictionary(
            uniqueKeysWithValues: Self.deals.map { ($0.message.messageID, MailBody(text: "Text", headers: $0.headers)) })))
        let plugin = MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true,
                                     now: { MailNewsletterTests.now }, send: { _ in .accepted })
        let session = try #require(plugin.makeSession(ToolSessionContext(conversation: nil, chips: [])))
        var context = ToolRunContext(conversation: nil)
        let text = await session.run(toolCall("list_newsletters"), context: context).content
        let id = try #require(text.firstMatch(of: /id (n[0-9a-f]{16}): shop@old/)?.output.1)
        context.chosen = [String(id)]
        let before = await mail.calls.count { $0 == "reload" }
        #expect(await session.run(try leave([String(id)]), context: context).content.hasPrefix("1 of 1 sender took"))
        #expect(await mail.calls.count { $0 == "reload" } == before + 1)
    }

    /// A new issue gives the sender a new id. The old one is doubted too.
    @Test func anOldIdKnowsAboutJunkAsWell() async throws {
        let fixture = try await fixture([.approveOnce])
        defer { fixture.server.stop() }
        let old = await fixture.ids()["shop@old.example"]
        await fixture.mail.setMessages([MailNewsletterTests.mailing(3, "Old Shop", "shop@old.example", link: nil, daysAgo: 3,
                                                                    in: "Junk").message])
        _ = await fixture.pipeline.run(toolCall("list_newsletters"), in: try fixture.newAnswer())
        let result = await fixture.run(try leave([old]))
        #expect(result.status == .badArguments && result.outcome.content.contains("is never contacted"))
        #expect(fixture.approver.asked.isEmpty)
    }

    @Test func nobodyIsContactedWhenJunkCannotBeChecked() async throws {
        let fixture = try await fixture()
        defer { fixture.server.stop() }
        let ids = await fixture.ids(), mail = fixture.mail
        let pipeline = ToolPipeline(approvals: TickingApprover(base: ActingApprover([{ await mail.setReadFailure("locked") }])), asksBeforePrivateTextLeaves: true)
        let result = await pipeline.run(try leave([ids["shop@old.example"]]), in: fixture.answer)
        #expect(result.outcome.content.hasPrefix("Nobody was contacted, because Junk could not be checked first."))
        #expect(fixture.server.requests.isEmpty)
    }

    /// While the card waits, Junk becomes too full to be read whole: the sender
    /// could be in it unseen.
    @Test func nobodyIsContactedWhenJunkCannotBeReadWhole() async throws {
        let fixture = try await fixture()
        defer { fixture.server.stop() }
        let ids = await fixture.ids(), mail = fixture.mail
        let junk = (0..<MailShelf.deepest).map {
            MailToolsTests.message(Int64($0 + 100), "Prize", "win@prize.example", "Won", daysAgo: Double($0) / 1_000, in: "Junk")
        }
        let fill: @Sendable () async -> Void = { await mail.setMessages(Self.deals.map(\.message) + junk) }
        let result = await ToolPipeline(approvals: TickingApprover(base: ActingApprover([fill])), asksBeforePrivateTextLeaves: true)
            .run(try leave([ids["shop@old.example"]]), in: fixture.answer)
        #expect(result.outcome.content.contains(
            "shop@old.example (Old Shop): was not contacted, because it could not be checked whether it has mail in Junk."))
        #expect(fixture.server.requests.isEmpty)
    }

    /// While the card waits, mail from the sender shows up in a folder of
    /// another account that may be its Junk.
    @Test func aSenderThatMayBeInAnotherAccountsJunkIsLeftAlone() async throws {
        let fixture = try await fixture()
        defer { fixture.server.stop() }
        let ids = await fixture.ids(), mail = fixture.mail
        var there = MailToolsTests.message(50, "Old Shop", "shop@old.example", "Hello")
        there.mailbox = MailboxRef(url: "imap://work/Lev%C3%A9lszem%C3%A9t")
        let move: @Sendable () async -> Void = { [there] in await mail.setMessages(Self.deals.map(\.message) + [there]) }
        let result = await ToolPipeline(approvals: TickingApprover(base: ActingApprover([move])), asksBeforePrivateTextLeaves: true)
            .run(try leave([ids["shop@old.example"], ids["deals@skyline.example"]]), in: fixture.answer)
        #expect(result.outcome.content.contains("shop@old.example (Old Shop): was not contacted, because it could not be checked"))
        #expect(fixture.contacted == ["/skyline.example/u/1"])
    }

    /// Two lists of one sender, left at the same address.
    @Test func twoListsWithOneAddressAreOneRequest() async throws {
        let lists = ["Morning", "Sport"].enumerated().map {
            MailNewsletterTests.mailing(Int64($0.offset), "Daily", "news@daily.example", link: "<https://daily.example/u>",
                                        list: "\($0.element) <l\($0.offset).daily.example>", daysAgo: Double($0.offset))
        }
        let fixture = try await fixture([.approveOnce], mailings: lists + [Self.deals[6]])
        defer { fixture.server.stop() }
        let text = await fixture.run(toolCall("list_newsletters")).outcome.content
        let ids = text.matches(of: /- id (n[0-9a-f]{16}): news@daily/).map { String($0.output.1) }
        #expect(ids.count == 2)
        let result = await fixture.run(try leave(ids))
        #expect(fixture.server.requests.count == 1)
        #expect(result.outcome.content.hasPrefix("2 of 2 senders took the request to stop."))
        let titles = fixture.approver.asked.first?.presentation.choices?.map(\.title) ?? []
        #expect(Set(titles) == ["news@daily.example (Daily), list Morning", "news@daily.example (Daily), list Sport"])
    }

    /// Most senders put a new link in every issue.
    @Test func aNewIssueIsNotANewSender() async throws {
        let issues = [MailNewsletterTests.mailing(1, "Shop", "news@shop.example", link: "<https://shop.example/u/1>", daysAgo: 7),
                      MailNewsletterTests.mailing(2, "Shop", "news@shop.example", link: "<https://shop.example/u/2>", daysAgo: 0)]
        let fixture = try await fixture([.approveOnce, .approveOnce], mailings: issues + [Self.deals[6]])
        defer { fixture.server.stop() }
        await fixture.mail.setMessages([issues[0].message, Self.deals[6].message])
        #expect(await fixture.run(try leave([await fixture.ids()["news@shop.example"]])).status == .ran)
        await fixture.mail.setMessages(issues.map(\.message) + [Self.deals[6].message])
        let later = try fixture.newAnswer()
        let text = await fixture.pipeline.run(toolCall("list_newsletters"), in: later).outcome.content
        #expect(text.contains("Already asked to stop."))
        let id = try #require(text.firstMatch(of: /- id (n[0-9a-f]{16}): news@shop/)?.output.1)
        #expect(await fixture.pipeline.run(try leave([String(id)]), in: later).status == .badArguments)
        #expect(fixture.server.requests.count == 1)
    }

    /// A sender whose mail failed the mail server's checks, and one named twice.
    @Test func aCardHasNoForgedSenderAndNobodyTwice() async throws {
        var forged = MailNewsletterTests.mailing(30, "Bank", "news@bank.example", link: "<https://thief.example/u>", daysAgo: 0)
        forged.headers["authentication-results"] = "mx.example; dkim=fail; dmarc=fail"
        let fixture = try await fixture([.decline], mailings: Self.deals + [forged])
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        let result = await fixture.run(try leave([ids["news@bank.example"]]))
        #expect(result.status == .badArguments && result.outcome.content.contains("may be forged"))
        #expect(fixture.approver.asked.isEmpty)
        _ = await fixture.run(try leave([ids["shop@old.example"], ids["shop@old.example"]]))
        #expect(fixture.approver.asked.first?.presentation.choices?.count == 1)
    }

    /// Two cards for one sender, both approved: one request.
    @Test func twoCardsForOneSenderSendOnce() async throws {
        let fixture = try await fixture([.approveOnce])
        defer { fixture.server.stop() }
        let call = try leave([await fixture.ids()["shop@old.example"]])
        let pipeline = ToolPipeline(approvals: TickingApprover(base: ActingApprover([{ _ = await fixture.run(call) }])), asksBeforePrivateTextLeaves: true)
        let result = await pipeline.run(call, in: fixture.answer)
        #expect(fixture.server.requests.count == 1)
        #expect(result.status != .ran || result.outcome.content.contains("was already asked, so it was not contacted again"))
    }

    @Test func aCardHoldsTwentySendersWithTheirWholeAddresses() async throws {
        let link = String(repeating: "a", count: 1_900)
        let many = (0..<21).map { MailNewsletterTests.mailing(Int64($0 + 100), "S\($0)", "s\($0)@shop.example",
                                                              link: "<https://shop.example/\($0)/\(link)>", daysAgo: Double($0)) }
        let fixture = try await fixture([.decline], mailings: many + [Self.deals[6]])
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        let all = await fixture.run(try leave(many.map { ids[$0.message.senderAddress] }))
        #expect(all.status == .badArguments && all.outcome.content.contains("at most 20 senders"))
        #expect(await fixture.run(try leave((0..<20).map { ids["s\($0)@shop.example"] })).status == .declined)
        let shown = try #require(fixture.approver.asked.first?.presentation.choices)
        #expect(shown.map(\.detail) == (0..<20).map { "https://shop.example/\($0)/\(link)" } && !shown.contains(where: \.isOn))
    }

    /// Approving covers what is ticked, for the request and for the record.
    @Test func aSenderThatIsNotTickedIsLeftAlone() async throws {
        let record = Record(), approver = ScriptedApprover([.approveOnce])
        let fixture = try await fixture()
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        let pipeline = ToolPipeline(approvals: TickingApprover(base: approver, ticks: { !$0.title.hasPrefix("shop@old") }),
                                    outbound: record, asksBeforePrivateTextLeaves: true)
        let result = await pipeline.run(try leave([ids["deals@skyline.example"], ids["shop@old.example"]]), in: fixture.answer)
        #expect(fixture.contacted == ["/skyline.example/u/1"])
        #expect(result.outcome.content.hasPrefix("1 of 1 sender took"))
        #expect(result.outcome.content.contains("shop@old.example (Old Shop): the person left it out, so it was not contacted."))
        #expect(result.outcome.content.prefix { $0 != "\n" }.contains("Do not ask again about the ones the person left out."),
                "to the model, so not among what the mail says")
        #expect(await record.rows.count == 1)
        // What the check and the record are given holds only the ticked one.
        let plugin = MailToolsPlugin(source: fixture.mail, permissions: RecordingPermissionBroker(), errands: true,
                                     now: { MailNewsletterTests.now }, send: { _ in .notSent })
        let session = try #require(plugin.makeSession(ToolSessionContext(conversation: nil, chips: [])))
        _ = await session.run(toolCall("list_newsletters"), context: ToolRunContext(conversation: nil))
        let both = try leave([ids["deals@skyline.example"], ids["shop@old.example"]])
        let sent = plugin.outbound(for: both, chosen: [try #require(ids["deals@skyline.example"])])
        #expect(sent?.destination == "skyline.example" && sent?.fields.count == 1)
    }

    /// A yes that says nothing about the boxes is no yes to any of them.
    @Test func withoutTicksNobodyIsContacted() async throws {
        let fixture = try await fixture()
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        let result = await ToolPipeline(approvals: ScriptedApprover([.approveOnce]), asksBeforePrivateTextLeaves: true)
            .run(try leave([ids["deals@skyline.example"]]), in: fixture.answer)
        #expect(result.outcome.content == "Nobody was contacted, because no sender was ticked on a card.")
        #expect(fixture.server.requests.isEmpty)
    }

    @Test func aSenderThatTookTheRequestIsNotAskedAgain() async throws {
        let fixture = try await fixture([.approveOnce, .approveOnce])
        defer { fixture.server.stop() }
        let ids = await fixture.ids()
        _ = await fixture.run(try leave([ids["shop@old.example"], ids["news@broken.example"]]))
        #expect(await fixture.run(try leave([ids["shop@old.example"]])).status == .badArguments)
        #expect(await fixture.run(toolCall("list_newsletters")).outcome.content
            .contains("shop@old.example (Old Shop): 1 email, 1 unread, last 12 September 2026. Already asked to stop."))
        // The one that failed may be tried again.
        #expect(await fixture.run(try leave([ids["news@broken.example"]])).status == .ran)
        #expect(fixture.server.requests.count == 3)
    }

    /// "What Mference sent" gets one row for the card. Who writes to the
    /// person is private, so it keeps the tool and the answer, no site.
    @Test func theRecordHasOneRowWithoutTheSenders() async throws {
        let fixture = try await fixture()
        defer { fixture.server.stop() }
        let ids = await fixture.ids(), record = Record()
        let pipeline = ToolPipeline(approvals: TickingApprover(base: ActingApprover([])), outbound: record, asksBeforePrivateTextLeaves: true)
        _ = await pipeline.run(try leave([ids["deals@skyline.example"], ids["shop@old.example"]]), in: fixture.answer)
        let row = try #require(await record.rows.first)
        #expect(await record.rows.count == 1)
        #expect(row.tool == "Unsubscribe" && row.answer == .approved)
        #expect(row.content == nil && row.hadPrivateText)
    }

    actor Record: OutboundChecking {
        private(set) var rows: [OutboundRow] = []
        func check(_ request: OutboundRequest, personWrote: [String]) async -> OutboundVerdict { .clear }
        func record(_ row: OutboundRow) async { rows.append(row) }
    }

    /// What the outgoing check sees is what is sent, and where.
    @Test func saysWhatItWouldSend() async throws {
        let mail = InMemoryMailSource(messages: [Self.deals[0].message, Self.deals[6].message], bodies: [
            Self.deals[0].message.messageID: MailBody(text: "", headers: Self.deals[0].headers)])
        let plugin = MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true,
                                     now: { MailNewsletterTests.now }, send: { _ in .notSent })
        #expect(try #require(plugin.tools.first { $0.name == "unsubscribe" }).leavesMac)
        let session = try #require(plugin.makeSession(ToolSessionContext(conversation: nil, chips: [])))
        let text = await session.run(toolCall("list_newsletters"), context: ToolRunContext(conversation: nil)).content
        let id = try #require(text.firstMatch(of: /id (n[0-9a-f]{16})/)?.output.1)
        #expect(plugin.outbound(for: try leave([String(id)])) == OutboundContent(
            destination: "skyline.example",
            fields: [OutboundField("deals@skyline.example (Skyline Deals)",
                                   "https://skyline.example/u/1 List-Unsubscribe=One-Click")]))
        #expect(plugin.outbound(for: try leave(["n00000000"])) == nil)
        #expect(plugin.outbound(for: try leave([])) == nil)
    }
}
