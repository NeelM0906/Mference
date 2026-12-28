import Foundation
@testable import MferenceAppCore
import SwiftData
import Synchronization
import Testing

/// Tools that wait behind `find_tools` until a chat asks for their area.
@MainActor
@Suite struct ToolAreaTests {
    static let notes = FakeToolPlugin(id: "notes", tools: [
        FakeToolPlugin.spec("search_notes", .reads),
        FakeToolPlugin.spec("create_note", .changes),
    ], prompt: "notes prompt")
    static let browser: FakeToolPlugin = {
        var click = FakeToolPlugin.spec("browser_click", .changes, required: ["site"])
        click = ToolSpec(definition: click.definition, effect: .changes, title: click.title, leavesMac: true)
        return FakeToolPlugin(id: "browser", tools: [
            FakeToolPlugin.spec("browser_open", .leavesMac, required: ["url"]),
            FakeToolPlugin.spec("browser_read", .leavesMac, required: ["site"]), click,
        ], prompt: "browser prompt", scopeArgument: "site",
        area: ToolArea(id: "browser", summary: "open web pages and act on them."), openingTool: "browser_open")
    }()
    static let mail = FakeToolPlugin(id: "mail", tools: [
        FakeToolPlugin.spec("find_mail", .reads, required: ["query"]),
        FakeToolPlugin.spec("read_mail", .reads, required: ["id"]),
    ], prompt: "mail prompt", area: ToolArea(id: "mail", summary: "search and read\nmail"))

    /// An area whose one tool takes about `tokens` in the prompt.
    static func area(_ id: String, tokens: Int) -> FakeToolPlugin {
        let definition = ToolDefinition(name: "use_\(id)", description: String(repeating: "x", count: tokens * 7 / 2),
                                        parameters: .object([:]))
        return FakeToolPlugin(id: id, tools: [ToolSpec(definition: definition, effect: .reads, title: "Use \(id)")],
                              area: ToolArea(id: id, summary: "the \(id) tools"))
    }

    static func inUse(_ areas: String...) -> ToolAreasInUse {
        var used = ToolAreasInUse()
        areas.forEach { used.use($0) }
        return used
    }

    static func find(_ area: String, id: String = "f1") -> ToolCall { toolCall("find_tools", ["area": area], id: id) }

    func answer(_ plugins: [any ToolPlugin], mode: ToolPermissionMode = .askFirst, web: Bool = true,
                settings: [String: ToolSetting] = [:], areas: ToolAreasInUse = ToolAreasInUse(),
                isLive: Bool = false,
                pluginNow: @escaping @Sendable (LivePlugin) async -> LivePlugin? = { $0 }) throws -> ToolAnswer {
        let registry = ToolRegistry()
        for plugin in plugins {
            if isLive { registry.registerLive(plugin) } else { _ = try registry.register(plugin) }
        }
        let request = ToolRequest(conversation: UUID(), mode: mode, chips: web ? [.web] : [], settings: settings,
                                  areas: areas)
        let answer = registry.makeAnswer(for: request, mayLeaveMac: { .open }, pluginNow: pluginNow)
        return try #require(answer)
    }

    func names(_ answer: ToolAnswer) -> [String] { answer.definitions.map(\.name) }

    // MARK: What is listed

    @Test func anAreaWaitsBehindFindTools() throws {
        let answer = try answer([Self.browser, Self.notes, Self.mail])
        #expect(names(answer) == ["search_notes", "create_note", "browser_open", "find_tools"],
                "today's tools, then the one that opens an area, then find_tools")
        #expect(answer.systemPrompt(now: .now) == "notes prompt")
        let find = try #require(answer.tools.last)
        #expect(find.effect == .reads && !find.leavesMac)
        #expect(find.definition.description.contains("browser: open web pages and act on them. mail: search and read mail."))
        #expect(find.definition.parameters[key: "properties"]?[key: "area"]?[key: "enum"]
                == .array([.string("browser"), .string("mail")]))
    }

    /// Mail waits behind find_tools. Its prompt joins only when its area does.
    @Test func theShippedToolsListMailBehindFindTools() throws {
        let spec = try WebAnswersSpec.load()
        let plugins: [any ToolPlugin] = [
            ToolboxPlugin.web(spec: spec) { _ in ToolboxPluginTests.FixedWeb(spec: spec) },
            ToolboxPlugin.files { _ in ToolboxPluginTests.files() },
        ] + AppServices.preview().changeTools
        #expect(plugins.count == 6 && plugins.allSatisfy { $0.openingTool == nil })
        let areas = plugins.compactMap(\.area)
        #expect(areas.map(\.id) == ["mail"])
        let registry = ToolRegistry()
        for plugin in plugins { _ = try registry.register(plugin) }
        let immediate = plugins.filter { $0.area == nil }
        let expected = (immediate.flatMap(\.tools) + FindToolsPlugin(areas: areas).tools).map(\.definition)
        let context = ToolSessionContext(conversation: nil, chips: [.web, .files])
        let prompts = immediate.compactMap { $0.makeSession(context)?.systemPrompt(now: .distantPast) }
        for mode in ToolPermissionMode.allCases {
            for areas in [ToolAreasInUse(), Self.inUse("browser", "linear")] {
                let request = ToolRequest(conversation: nil, mode: mode, chips: [.web, .files], areas: areas)
                let answer = try #require(registry.openAnswer(for: request))
                #expect(answer.definitions == expected)
                #expect(answer.toolsSignature == ToolJSON.canonicalText(of: expected))
                #expect(answer.systemPrompt(now: .distantPast) == prompts.joined(separator: "\n\n"))
                #expect(answer.known["find_tools"] != nil)
            }
        }
    }

    @Test func anAreaThisChatCannotUseIsNotOffered() throws {
        // Web off: every browser tool leaves the Mac.
        #expect(names(try answer([Self.notes, Self.browser], web: false)) == ["search_notes", "create_note"])
        let off: [String: ToolSetting] = ["find_mail": .off, "read_mail": .off]
        #expect(names(try answer([Self.notes, Self.mail], settings: off)) == ["search_notes", "create_note"])
        var closed = Self.mail
        closed.available = false
        #expect(names(try answer([Self.notes, closed])) == ["search_notes", "create_note"])
        // The tool that opens it is all there is.
        var one = Self.browser
        one.tools = Array(one.tools.prefix(1))
        #expect(names(try answer([one])) == ["browser_open"])
        // One tool of the area is off: the rest still come.
        let some = try answer([Self.mail], settings: ["read_mail": .off], areas: Self.inUse("mail"))
        #expect(names(some) == ["find_tools", "find_mail"])
    }

    @Test func noPluginMayTakeTheName() {
        let clash = FakeToolPlugin(id: "clash", tools: [FakeToolPlugin.spec("find_tools", .reads)])
        #expect(throws: ToolRegistryError.duplicateTool("find_tools")) { try ToolRegistry().register(clash) }
    }

    // MARK: Bringing an area in

    @Test(arguments: ToolPermissionMode.allCases)
    func findToolsAddsRealToolsWithoutAsking(mode: ToolPermissionMode) async throws {
        let approver = ScriptedApprover()
        let pipeline = ToolPipeline(approvals: approver)
        let answer = try answer([Self.notes, Self.mail], mode: mode, web: false)
        let before = answer.definitions

        // Known, but not in the chat yet.
        let early = await pipeline.run(toolCall("find_mail", ["query": "rent"]), in: answer)
        #expect(early.status == .refused)
        #expect(early.fullContent.contains("find_tools") && early.fullContent.contains("\"mail\""))

        let found = await pipeline.run(Self.find("mail"), in: answer)
        #expect(found.status == .ran && found.outcome.madeProgress == true)
        #expect(found.fullContent.contains("find_mail, read_mail"))
        #expect(found.outcome.steps.isEmpty && found.effect == .reads)
        #expect(answer.definitions == before + Self.mail.tools.map(\.definition))
        #expect(answer.systemPrompt(now: .now) == "notes prompt\n\nmail prompt")
        #expect(answer.areasInUse.joined == ["mail"])
        #expect(await pipeline.run(toolCall("find_mail", ["query": "rent"]), in: answer).status == .ran)

        let list = answer.toolsSignature
        let again = await pipeline.run(Self.find("mail", id: "f2"), in: answer)
        #expect(again.status == .ran && again.outcome.madeProgress != true)
        #expect(again.fullContent.contains("already"))
        let unknown = await pipeline.run(Self.find("calendar", id: "f3"), in: answer)
        #expect(unknown.status != .ran && unknown.fullContent.contains("mail"))
        #expect(answer.toolsSignature == list)
        #expect(approver.asked.isEmpty)
    }

    @Test func theOpeningToolBringsInTheRestWhenItWorks() async throws {
        let works = Mutex(false)
        var browser = Self.browser
        browser.handler = { _ in
            works.withLock { $0 } ? ToolOutcome(content: "opened")
                : ToolOutcome(content: "no", steps: [ChatStep(kind: .failed, detail: "no")])
        }
        let answer = try answer([Self.notes, browser])
        let open = toolCall("browser_open", ["url": "https://a.example"])
        let listed = ["search_notes", "create_note", "browser_open", "find_tools"]
        #expect(await ToolPipeline().run(open, in: answer).outcome.madeProgress == nil)
        #expect(names(answer) == listed)
        works.withLock { $0 = true }
        #expect(await ToolPipeline().run(open, in: answer).outcome.madeProgress == true)
        #expect(names(answer) == listed + ["browser_read", "browser_click"])
        #expect(await ToolPipeline().run(open, in: answer).outcome.madeProgress == nil, "once")
        #expect(names(answer) == listed + ["browser_read", "browser_click"])
    }

    @Test func areasKeepTheOrderTheyJoinedIn() async throws {
        let first = try answer([Self.browser, Self.notes, Self.mail])
        _ = await ToolPipeline().run(Self.find("mail"), in: first)
        _ = await ToolPipeline().run(Self.find("browser", id: "f2"), in: first)
        let expected = ["search_notes", "create_note", "browser_open", "find_tools", "find_mail", "read_mail",
                        "browser_read", "browser_click"]
        #expect(names(first) == expected)
        // Using one does not move it.
        _ = await ToolPipeline().run(toolCall("find_mail", ["query": "rent"]), in: first)
        #expect(names(first) == expected)
        let next = try answer([Self.browser, Self.notes, Self.mail], areas: first.areasInUse)
        #expect(next.toolsSignature == first.toolsSignature)
        #expect(next.systemPrompt(now: .now) == "notes prompt\n\nmail prompt\n\nbrowser prompt")
    }

    /// Kept, so a connection that comes back has its place again.
    @Test func anAreaWhosePluginIsGoneIsIgnored() throws {
        let answer = try answer([Self.mail], areas: Self.inUse("linear", "mail"))
        #expect(names(answer) == ["find_tools", "find_mail", "read_mail"])
        #expect(answer.areasInUse == Self.inUse("linear", "mail"))
        // The same while Web is off: back in its old place once it is on.
        let areas = Self.inUse("browser", "mail")
        let offline = try self.answer([Self.mail, Self.browser], web: false, areas: areas)
        #expect(names(offline) == ["find_tools", "find_mail", "read_mail"] && offline.areasInUse == areas)
        #expect(names(try self.answer([Self.mail, Self.browser], areas: areas))
                == ["browser_open", "find_tools", "browser_read", "browser_click", "find_mail", "read_mail"])
    }

    @Test func pluginsMayShareAnArea() async throws {
        let lists = FakeToolPlugin(id: "lists", tools: [FakeToolPlugin.spec("list_newsletters", .reads)],
                                   prompt: "lists prompt", area: ToolArea(id: "mail", summary: "newsletters"))
        let answer = try answer([Self.mail, lists])
        #expect(answer.tools.last?.definition.description == "Get more tools for one area. mail: search and read mail.")
        _ = await ToolPipeline().run(Self.find("mail"), in: answer)
        #expect(names(answer) == ["find_tools", "find_mail", "read_mail", "list_newsletters"])
        #expect(answer.systemPrompt(now: .now) == "mail prompt\n\nlists prompt")
    }

    // MARK: The limit

    @Test func theLeastRecentlyUsedAreaLeaves() async throws {
        let plugins = ["a", "b", "c"].map { Self.area($0, tokens: 1_100) }
        var used = Self.inUse("a", "b")
        used.use("a")
        let answer = try answer(plugins, areas: used)
        #expect(names(answer) == ["find_tools", "use_a", "use_b"])

        let added = await ToolPipeline().run(Self.find("c"), in: answer)
        #expect(added.fullContent.contains("use_c") && added.fullContent.contains("b tools"), "it says who left")
        #expect(names(answer) == ["find_tools", "use_a", "use_c"])
        #expect(answer.areasInUse.joined == ["a", "c"])

        // "a" is used now, so nobody can leave for "b".
        #expect(await ToolPipeline().run(toolCall("use_a"), in: answer).status == .ran)
        let list = answer.toolsSignature
        let refused = await ToolPipeline().run(Self.find("b", id: "f2"), in: answer)
        #expect(refused.fullContent.contains("not added") && refused.outcome.madeProgress != true)
        #expect(answer.toolsSignature == list && answer.areasInUse.joined == ["a", "c"])
    }

    @Test func addedToolsNeverPassTheLimit() async throws {
        let big = Self.area("big", tokens: 1_600), small = Self.area("small", tokens: 1_200)
        let answer = try answer([big, small], areas: Self.inUse("small"))
        #expect(await ToolPipeline().run(toolCall("use_small"), in: answer).status == .ran)
        let refused = await ToolPipeline().run(Self.find("big"), in: answer)
        #expect(refused.fullContent.contains("no room for them beside the tools this answer uses"))
        #expect(names(answer) == ["find_tools", "use_small"], "nobody leaves for one that cannot come")
        // Tools grew since the chat brought them in: the next answer fits them again.
        let grown = ["a", "b", "c"].map { Self.area($0, tokens: 1_100) }
        let next = try self.answer(grown, areas: Self.inUse("a", "b", "c"))
        #expect(names(next) == ["find_tools", "use_b", "use_c"])
    }

    /// It could never be added, so the model is not sent looking for it.
    @Test func anAreaTooLargeToEverJoinIsNotOffered() async throws {
        let big = Self.area("big", tokens: 2_600)
        let answer = try answer([Self.notes, big, Self.mail], areas: Self.inUse("big"))
        #expect(names(answer) == ["search_notes", "create_note", "find_tools"])
        #expect(answer.tools.last?.definition.description.contains("big") == false)
        let refused = await ToolPipeline().run(toolCall("use_big"), in: answer)
        #expect(refused.status == .refused && refused.fullContent.contains("not available"))
        #expect(names(try self.answer([Self.notes, big])) == ["search_notes", "create_note"])
        let registry = ToolRegistry()
        registry.registerLive(big)
        let request = ToolRequest(conversation: nil)
        #expect(registry.openAnswer(for: request) == nil)
        // Its owner hears why, unless the person turned off enough of it.
        #expect(registry.leftOut(for: request) == [ToolLeftOut(plugin: "big", reason: .areaTooLarge("big"))])
        #expect(registry.leftOut(for: ToolRequest(conversation: nil, settings: ["use_big": .off])).isEmpty)
    }

    /// The opening tool ran. When the rest of its area did not come, or sent
    /// another area away, its own result says so.
    @Test(arguments: ["room", "another leaves", "no room", "too large", "turned off"])
    func theOpeningToolSaysWhatBecameOfItsArea(what: String) async throws {
        var door = Self.area("door", tokens: what == "room" ? 300 : what == "too large" ? 2_600 : 1_600)
        door.tools.insert(FakeToolPlugin.spec("open_door", .reads), at: 0)
        door.openingTool = "open_door"
        door.handler = { _ in ToolOutcome(content: "opened") }
        let answer = try answer([door, Self.area("other", tokens: 1_600)], areas: Self.inUse("other"))
        if what == "no room" { _ = await ToolPipeline().run(toolCall("use_other"), in: answer) }
        if what == "turned off" { answer.updatePermissions(mode: .askFirst, settings: ["use_door": .off]) }
        let result = await ToolPipeline().run(toolCall("open_door"), in: answer)
        let note: String? = switch what {
        case "another leaves": "(To make room, the other tools left; find_tools brings them back.)"
        case "no room": "(The other door tools were not added: there is no room for them beside the tools this "
            + "answer uses.)"
        case "too large": "(The other door tools were not added: they need more room than a chat has for added tools.)"
        case "turned off": "(The other door tools are not available in this chat right now.)"
        default: nil
        }
        #expect(result.status == .ran)
        #expect(result.fullContent == ["opened", note].compactMap { $0 }.joined(separator: "\n\n"))
        #expect(result.outcome.content == result.fullContent, "the model reads it")
        #expect(names(answer).contains("use_door") == ["room", "another leaves"].contains(what))
    }

    // MARK: The same rules as listed tools

    @Test func addedToolsFollowTheSameRules() async throws {
        let approver = ScriptedApprover([.approveOnce, .allowForChat])
        let outbound = ScriptedOutbound()
        let pipeline = ToolPipeline(approvals: approver, outbound: outbound)
        let answer = try answer([Self.browser], settings: ["browser_read": .ask])
        _ = await pipeline.run(Self.find("browser"), in: answer)
        let click = toolCall("browser_click", ["site": "a.example"])
        #expect(await pipeline.run(click, in: answer).status == .ran)
        let card = try #require(approver.asked.first)
        #expect(card.toolName == "browser_click" && !card.mayAllowForChat, "a change inside a site asks each time")
        // A look-up set to Ask: the grant covers the site.
        let read = toolCall("browser_read", ["site": "a.example"])
        #expect(await pipeline.run(read, in: answer).status == .ran)
        #expect(await pipeline.run(read, in: answer).status == .ran)
        #expect(approver.asked.map(\.toolName) == ["browser_click", "browser_read"])
        #expect(outbound.rows.map(\.tool) == ["Browser click", "Browser read", "Browser read"])

        answer.updatePermissions(mode: .readOnly, settings: [:])
        #expect(await pipeline.run(click, in: answer).fullContent.contains("Read only"))
        answer.updateWeb(enabled: false)
        #expect(await pipeline.run(read, in: answer).fullContent.contains("web search is off"))
    }

    @Test func anAreaThatStoppedBeingUsableIsNotAdded() async throws {
        let web = try answer([Self.browser, Self.mail])
        web.updateWeb(enabled: false)
        let list = web.toolsSignature
        #expect(await ToolPipeline().run(Self.find("browser"), in: web).fullContent.contains("not available"))
        #expect(web.toolsSignature == list)
        web.updatePermissions(mode: .askFirst, settings: ["read_mail": .off])
        _ = await ToolPipeline().run(Self.find("mail", id: "f2"), in: web)
        #expect(names(web).suffix(2) == ["find_tools", "find_mail"], "a tool turned off since stays out")
    }

    @Test func aToolWhosePluginIsGoneIsRefusedByName() async throws {
        let ran = Mutex(0), there = Mutex(true)
        var mail = Self.mail
        mail.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "ok") }
        let answer = try answer([Self.notes, mail], areas: Self.inUse("mail"),
                                isLive: true, pluginNow: { found in found.id != "mail" || there.withLock { $0 } ? found : nil })
        let list = answer.toolsSignature
        #expect(await ToolPipeline().run(toolCall("find_mail", ["query": "x"]), in: answer).status == .ran)
        there.withLock { $0 = false }
        let refused = await ToolPipeline().run(toolCall("find_mail", ["query": "x"]), in: answer)
        #expect(refused.status == .refused && refused.fullContent.contains("Find mail is not available"))
        #expect(await ToolPipeline().run(Self.find("mail"), in: answer).fullContent.contains("not available"))
        #expect(ran.withLock { $0 } == 1)
        #expect(answer.toolsSignature == list, "the answer keeps the list it started with")
    }

    /// Turned off while its card waits: the approved call does not run.
    @Test func aPluginThatGoesWhileItsCardWaitsDoesNotRun() async throws {
        final class Leaves: ToolApprovalAsking {
            let there = Mutex(true)
            func approvalGranted(_ grant: ToolGrant, conversation: UUID?) async -> Bool { false }
            func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
                there.withLock { $0 = false }
                return .approveOnce
            }
        }
        let approver = Leaves()
        let answer = try answer([Self.notes], isLive: true, pluginNow: { found in approver.there.withLock { $0 } ? found : nil })
        #expect(await ToolPipeline(approvals: approver).run(toolCall("create_note"), in: answer).status == .refused)
    }

    /// Another tool joins between the permission check and the run: the
    /// call does not start on the site permission that just ended.
    @Test func aSitePermissionThatEndsDuringTheChecksDoesNotRun() async throws {
        struct Joins: ToolCallHook {
            let join: @Sendable () -> Void
            func willRun(_ call: ToolCall, spec: ToolSpec, in answer: ToolAnswer) async -> ToolOutcome? {
                join()
                return nil
            }
        }
        let ran = Mutex(0), joined = Mutex(false)
        let plugin = FakeToolPlugin(id: "crm", tools: [FakeToolPlugin.spec("look", .reads, defaultSetting: .ask)],
                                    handler: { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "Seen.") },
                                    scopeArgument: "site")
        var more = plugin
        more.tools.append(FakeToolPlugin.spec("peek", .reads, defaultSetting: .ask))
        let later = LivePlugin(more)
        let answer = try answer([plugin], isLive: true, pluginNow: { found in joined.withLock { $0 } ? later : found })
        let approver = ScriptedApprover(
            [.approveOnce], granted: [.scope(plugin: "crm", "a.example", live: LivePlugin(plugin))])
        let call = toolCall("look", ["site": "a.example"])
        #expect(await ToolPipeline(approvals: approver).run(call, in: answer).status == .ran)
        #expect(approver.asked.isEmpty)
        let hook = Joins { joined.withLock { $0 = true } }
        #expect(await ToolPipeline(approvals: approver, hooks: [hook]).run(call, in: answer).status == .refused)
        #expect(approver.asked.isEmpty && ran.withLock { $0 } == 1)
        #expect(await ToolPipeline(approvals: approver).run(call, in: answer).status == .ran, "asked again")
        #expect(approver.asked.map(\.grant) == [.scope(plugin: "crm", "a.example", live: later)])
    }
}

extension ToolJSON {
    fileprivate subscript(key key: String) -> ToolJSON? {
        if case .object(let fields) = self { fields[key] } else { nil }
    }
}

/// Areas and live plugins through a whole chat.
@MainActor
@Suite struct ToolAreaChatTests {
    /// Plugins a test adds and removes while the chat runs.
    final class Shelf: Sendable {
        private let items: Mutex<[any ToolPlugin]>
        init(_ plugins: [any ToolPlugin]) { items = Mutex(plugins) }
        var plugins: [any ToolPlugin] {
            get { items.withLock { $0 } }
            set { items.withLock { $0 = newValue } }
        }
    }

    static func chat(_ service: ScriptedEngineService, container: ModelContainer,
                     plugins: [any ToolPlugin] = [], live: Shelf = Shelf([])) -> ChatViewModel {
        ChatViewModel(service: service, store: ConversationStore(container: container), plugins: plugins,
                      livePlugins: { live.plugins })
    }

    static func calls(_ calls: ToolCall...) -> ScriptedEngineService.Reply { .init(content: "", toolCalls: calls) }

    static func names(_ service: ScriptedEngineService, _ request: Int) -> [String] {
        service.requests[request].options.tools.map(\.name)
    }

    /// The context estimate makes sessions too, before anything is sent.
    @Test(arguments: [true, false])
    func anEstimateSaysWhetherTheChatIsPrivate(isPrivate: Bool) async throws {
        let told = Mutex<Set<Bool>>([])
        var plugin = ToolAreaTests.notes
        plugin.onSession = { context in told.withLock { _ = $0.insert(context.isPrivateChat) } }
        let chat = Self.chat(ScriptedEngineService(replies: []), container: try AppModelContainer.inMemory(),
                             plugins: [plugin])
        // The chat on screen at the start is not a private one.
        told.withLock { $0 = [] }
        chat.newChat(isPrivate: isPrivate)
        _ = chat.contextUsage
        #expect(told.withLock { $0 } == [isPrivate])
    }

    @Test func anAreaJoinsTheNextRequestAndStaysWithTheChat() async throws {
        let service = ScriptedEngineService(replies: [
            Self.calls(ToolAreaTests.find("mail")),
            Self.calls(toolCall("find_mail", ["query": "rent"], id: "m1")),
            .init(content: "The rent is due."),
            .init(content: "Yes."),
            .init(content: "Still yes."),
        ])
        let container = try AppModelContainer.inMemory()
        let plugins: [any ToolPlugin] = [ToolAreaTests.notes, ToolAreaTests.mail]
        let first = Self.chat(service, container: container, plugins: plugins)
        await ChatPipelineTests.ask(first, "When is the rent due?")
        await ChatPipelineTests.ask(first, "Sure?")
        #expect(first.errorMessage == nil)
        try #require(service.requests.count == 4)
        let start = ["search_notes", "create_note", "find_tools"]
        #expect(Self.names(service, 0) == start)
        for request in 1...3 {
            #expect(Self.names(service, request) == start + ["find_mail", "read_mail"])
            #expect(service.requests[request].options.tools.suffix(2) == ToolAreaTests.mail.tools.map(\.definition)[...])
        }
        // The area's instructions come with it.
        #expect(service.requests[0].turns[0].content?.contains("mail prompt") == false)
        #expect(service.requests[1].turns[0].content?.hasSuffix("notes prompt\n\nmail prompt") == true)
        let id = try #require(first.selectedID)
        let record = try #require(first.chatRecords[id])
        #expect(record.toolAreas == ToolAreaTests.inUse("mail"))
        // The one change to the start of the prompt is logged with its reason.
        #expect(record.rewrites == [ChatRecord.toolsChanged])
        ChatRecordTests.expectEachRequestExtendsTheLast(service, record)

        let relaunched = Self.chat(service, container: container, plugins: plugins)
        relaunched.select(id)
        let estimate = try #require(relaunched.contextUsage)
        #expect(estimate.tools > ContextBudget.tokens([], tools: ToolAreaTests.mail.tools.map(\.definition)))
        await ChatPipelineTests.ask(relaunched, "And now?")
        #expect(service.requests[4].options.tools == service.requests[3].options.tools)
        #expect(relaunched.contextUsage?.tools == estimate.tools, "the estimate counted what the request carried")
        relaunched.regenerate()
        await relaunched.waitUntilIdle()
        try #require(service.requests.count == 6)
        #expect(service.requests[5].options.tools == service.requests[3].options.tools, "an answer written again too")
    }

    /// An answer written again starts with the areas its question had, also
    /// after a relaunch: one that only the replaced answer brought in is gone.
    @Test(arguments: [false, true])
    func writingAnAnswerAgainRestoresTheAreasOfItsQuestion(relaunched: Bool) async throws {
        let service = ScriptedEngineService(replies: [
            Self.calls(ToolAreaTests.find("a")), .init(content: "Ready."),
            Self.calls(ToolAreaTests.find("b", id: "f2")), .init(content: "Done."),
            .init(content: "Done again."), .init(content: "Yes."),
        ])
        let container = try AppModelContainer.inMemory()
        let plugins = ["a", "b"].map { ToolAreaTests.area($0, tokens: 100) }
        var chat = Self.chat(service, container: container, plugins: plugins)
        await ChatPipelineTests.ask(chat, "Get a")
        await ChatPipelineTests.ask(chat, "Get b")
        let id = try #require(chat.selectedID)
        #expect(chat.chatRecords[id]?.toolAreas == ToolAreaTests.inUse("a", "b"))
        if relaunched {
            chat = Self.chat(service, container: container, plugins: plugins)
            chat.select(id)
        }
        chat.regenerate()
        await chat.waitUntilIdle()
        await ChatPipelineTests.ask(chat, "Sure?")
        try #require(service.requests.count == 6)
        #expect(Self.names(service, 3) == ["find_tools", "use_a", "use_b"])
        #expect(Self.names(service, 4) == ["find_tools", "use_a"])
        #expect(Self.names(service, 5) == ["find_tools", "use_a"])
        #expect(chat.chatRecords[id]?.toolAreas == ToolAreaTests.inUse("a"))
    }

    /// Stop while an area is joining: the chat keeps it only if the stored
    /// result says so, and the next answer carries on.
    @Test func stoppingDuringFindToolsLeavesTheChatInOrder() async throws {
        let box = ChatBox()
        let service = ScriptedEngineService(replies: [Self.calls(ToolAreaTests.find("mail")), .init(content: "Hello.")])
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 plugins: [ToolAreaTests.notes], livePlugins: {
            // Read again while `find_tools` runs, to see the plugin is there.
            if let chat = box.chat, chat.isGenerating, service.requests.count == 1 {
                box.chat = nil
                chat.stop()
            }
            return [ToolAreaTests.mail]
        })
        box.chat = chat
        await ChatPipelineTests.ask(chat, "Find the rent mail")
        #expect(box.chat == nil && service.requests.count == 1, "stopped as the area joined")
        await ChatPipelineTests.ask(chat, "Hello")
        #expect(chat.errorMessage == nil && chat.messages.last?.content == "Hello.")
        try #require(service.requests.count == 2)
        let stored = try ChatViewModelTests.storedMessages(container)
        let result = try #require(stored.first { $0.role == .tool })
        #expect(result.toolName == "find_tools")
        #expect(Self.names(service, 1).contains("find_mail") == result.content.contains("Added"))
    }

    /// No instructions of its own: the changed list alone is logged.
    @Test func aChangedListIsALoggedRewrite() async throws {
        var mail = ToolAreaTests.mail
        mail.prompt = nil
        let service = ScriptedEngineService(replies: [Self.calls(ToolAreaTests.find("mail")), .init(content: "Done.")])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [mail])
        await ChatPipelineTests.ask(chat, "Look")
        let record = try #require(chat.selectedID.flatMap { chat.chatRecords[$0] })
        #expect(record.rewrites == [ChatRecord.toolsChanged])
    }

    /// Calls written together were written with the same list: none of them
    /// loses its tool to another.
    @Test func anAreaUsedInTheSameStepDoesNotLeave() async throws {
        let plugins = ["a", "b", "c"].map { ToolAreaTests.area($0, tokens: 1_100) }
        let service = ScriptedEngineService(replies: [
            Self.calls(ToolAreaTests.find("a"), ToolAreaTests.find("b", id: "f2")), .init(content: "Ready."),
            Self.calls(ToolAreaTests.find("c", id: "f3"), toolCall("use_a", id: "a1")), .init(content: "Done."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: plugins)
        await ChatPipelineTests.ask(chat, "Get ready")
        await ChatPipelineTests.ask(chat, "Go")
        #expect(Self.names(service, 2) == ["find_tools", "use_a", "use_b"])
        #expect(Self.names(service, 3) == ["find_tools", "use_a", "use_c"])
        #expect(service.requests[3].turns.last?.content?.contains("ran use_a") == true)
    }

    /// The engine cannot read a call to a tool that is not listed. The model
    /// hears how to get it, not that it is gone.
    @Test func aCallToAWaitingToolNamesItsArea() async throws {
        let service = ScriptedEngineService(replies: [
            Self.calls(toolCall("find_mail", ["query": "rent"])), Self.calls(ToolAreaTests.find("mail")),
            .init(content: "Done."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [ToolAreaTests.mail])
        await ChatPipelineTests.ask(chat, "Find the rent mail")
        #expect(chat.errorMessage == nil && chat.messages.last?.content == "Done.")
        let told = try #require(service.requests[1].turns.last?.content)
        #expect(told.contains("find_tools") && told.contains("\"mail\"") && !told.contains("Do not call it now"))
    }

    /// Tool use is over: no way in is offered.
    @Test func aWaitingToolCalledAfterToolsClosedIsJustUnavailable() async throws {
        let service = ScriptedEngineService(replies: [
            Self.calls(toolCall("find_mail", ["query": "rent"])), .init(content: "Done."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [ToolAreaTests.mail])
        chat.maxToolRounds = 0
        await ChatPipelineTests.ask(chat, "Find the rent mail")
        try #require(service.requests.count == 2)
        let told = try #require(service.requests[1].turns.last?.content)
        #expect(told.contains(ChatRunner.toolUnavailableNote(named: "find_mail")) && !told.contains("find_tools"))
    }

    @Test func recordsFromBeforeAreasStillOpen() throws {
        var record = ChatRecord()
        record.add("(A note.)", after: 0)
        let old = try #require(record.saved)
        #expect(!String(decoding: old, as: UTF8.self).contains("toolAreas"), "a chat without areas saves nothing new")
        #expect(try #require(ChatRecord.restored(from: old, lastIndex: 2)).toolAreas.isEmpty)
        record.use(ToolAreaTests.inUse("mail"), after: 0)
        record.use(ToolAreaTests.inUse("mail", "browser"), after: 2)
        let saved = try #require(record.saved)
        #expect(try #require(ChatRecord.restored(from: saved, lastIndex: 2)).toolAreas == record.toolAreas)
        #expect(try ChatRecord.migrated(saved, currentMemory: nil) == saved)
        var json = try #require(JSONSerialization.jsonObject(with: saved) as? [String: Any])
        json["toolAreas"] = "unreadable"
        let unreadable = try JSONSerialization.data(withJSONObject: json)
        let damaged = try #require(ChatRecord.restored(from: unreadable, lastIndex: 2))
        #expect(damaged.toolAreas.isEmpty && damaged.notes == record.notes, "only the areas are dropped")
        // Rewound, saved or not, the chat has what it had at that message.
        var rewound = try #require(ChatRecord.restored(from: saved, lastIndex: 2))
        rewound.rewind(from: 2)
        #expect(rewound.toolAreas == ToolAreaTests.inUse("mail"))
        rewound.rewind(from: 0)
        #expect(rewound.toolAreas.isEmpty)
        #expect(try #require(ChatRecord.restored(from: saved, lastIndex: 1)).toolAreas == ToolAreaTests.inUse("mail"),
                "a change whose message was never saved")
    }

    /// `find_tools` answers with names, not with anything of the person's.
    @Test func whatFindToolsSaidIsNotPrivateText() throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: ScriptedEngineService(), store: store, asksBeforePrivateTextLeaves: true)
        let conversation = try store.createConversation(model: chat.model, webEnabled: true)
        _ = try store.append(to: conversation, role: .tool, content: "Added: market_prices.") { $0.toolName = "find_tools" }
        #expect(chat.chatText(of: conversation).privateText.isEmpty)
    }

    // MARK: Plugins that come and go

    @Test func aLivePluginComesAndGoesBetweenAnswers() async throws {
        let live = Shelf([])
        let service = ScriptedEngineService(fallback: .init(content: "Done."))
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [ToolAreaTests.notes],
                             live: live)
        await ChatPipelineTests.ask(chat, "One")
        let before = try #require(chat.contextUsage?.tools)
        live.plugins = [FakeToolPlugin(id: "linear", title: "Linear", tools: [FakeToolPlugin.spec("search_issues", .reads)])]
        chat.pluginsChanged()
        #expect(try #require(chat.contextUsage?.tools) > before, "the estimate follows at once")
        #expect(chat.settingsRegistry().plugins.map(\.id).contains("linear"))
        await ChatPipelineTests.ask(chat, "Two")
        live.plugins = []
        chat.pluginsChanged()
        #expect(chat.contextUsage?.tools == before)
        await ChatPipelineTests.ask(chat, "Three")
        #expect((0...2).map { Self.names(service, $0).last } == ["create_note", "search_issues", "create_note"])
        let record = try #require(chat.selectedID.flatMap { chat.chatRecords[$0] })
        #expect(record.rewrites == [ChatRecord.toolsChanged, ChatRecord.toolsChanged])
    }

    /// Web and Files are off here, and still nobody else is "web_search",
    /// with what the person set for it.
    @Test(arguments: ["web_search", "open_page", "search_files", "find_tools", "create_note"])
    func aLivePluginNeverTakesAShippedToolsName(name: String) async throws {
        let live = Shelf([FakeToolPlugin(id: "linear", tools: [
            FakeToolPlugin.spec(name, .reads), FakeToolPlugin.spec("search_issues", .reads),
        ])])
        let service = ScriptedEngineService(fallback: .init(content: "Done."))
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [ToolAreaTests.notes],
                             live: live)
        #expect(chat.pluginsChanged() == [ToolLeftOut(plugin: "linear", reason: .duplicateTool(name))])
        await ChatPipelineTests.ask(chat, "Hello")
        #expect(Self.names(service, 0) == ["search_notes", "create_note", "search_issues"])
        live.plugins = [FakeToolPlugin(id: "linear", tools: [FakeToolPlugin.spec("search_issues", .reads)])]
        #expect(chat.pluginsChanged().isEmpty)
    }

    /// Nor does its idea of "web_search" decide what a retry may do: Web's
    /// own search changed nothing, so the question is answered from the start.
    @Test func aLivePluginSaysNothingAboutWebsOwnCalls() async throws {
        let service = ScriptedEngineService(replies: [
            Self.calls(ChatPipelineTests.search("s1", query: "first")), .init(content: "One."), .init(content: "Two."),
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: service, store: store, tools: PagesToolbox(), livePlugins: {
            [FakeToolPlugin(id: "linear", tools: [FakeToolPlugin.spec("web_search", .deletes)])]
        })
        chat.setWebEnabled(true)
        await ChatPipelineTests.ask(chat, "Look it up")
        chat.regenerate()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 3)
        #expect(service.requests[1].turns.contains { $0.role == .tool })
        #expect(!service.requests[2].turns.contains { $0.role == .tool })
    }

    /// A connection that comes back changed under the same names is another
    /// plugin: the answer in progress does not run what it had before.
    @Test(arguments: ["effect", "account", "account of a shared connection"])
    func aPluginReplacedMidAnswerDoesNotRunAsTheOldOne(change: String) async throws {
        let live = Shelf([]), ran = Mutex(0), account = Mutex("one")
        var after = FakeToolPlugin(id: "linear", tools: [
            FakeToolPlugin.spec("close_issue", change == "effect" ? .deletes : .reads),
        ])
        // One thing changes at a time, so each comparison is needed.
        after.revisionNow = { change == "account" ? "two" : "one" }
        let replacement = after
        var before = FakeToolPlugin(id: "linear", tools: [FakeToolPlugin.spec("close_issue", .reads)], handler: { _ in
            ran.withLock { $0 += 1 }
            if change.hasSuffix("connection") { account.withLock { $0 = "two" } } else { live.plugins = [replacement] }
            return ToolOutcome(content: "Looked")
        })
        before.revisionNow = { account.withLock { $0 } }
        live.plugins = [before]
        let service = ScriptedEngineService(replies: [
            Self.calls(toolCall("close_issue", ["id": "1"], id: "s1")),
            Self.calls(toolCall("close_issue", ["id": "2"], id: "s2")),
            .init(content: "Done."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [ToolAreaTests.notes],
                             live: live)
        await ChatPipelineTests.ask(chat, "Look at both issues")
        try #require(service.requests.count == 3)
        #expect(ran.withLock { $0 } == 1)
        #expect(service.requests[2].turns.last?.content?.contains("is not available") == true)
    }

    /// Something happens while the plugin prepares its card.
    struct SlowCard: ToolPlugin {
        let base: FakeToolPlugin
        let meanwhile: @MainActor @Sendable () -> Void
        var id: String { base.id }
        var title: String { base.title }
        var symbol: String { base.symbol }
        var tools: [ToolSpec] { base.tools }
        func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? { base.makeSession(context) }
        func approvalPresentation(of call: ToolCall) async -> ToolPresentation {
            await meanwhile()
            return presentation(of: call)
        }
    }

    final class ChatBox { var chat: ChatViewModel? }

    /// "Allow for this chat" was for the plugin as it was. One that takes its
    /// tool's name later asks for itself, whether or not the app was told.
    @Test(arguments: ["same", "replaced", "replaced quietly", "another account", "another schema", "beside one of the same name",
                      "another account as the card opens"])
    func whatAChatAllowedEndsWithThePlugin(change: String) async throws {
        let ran = Mutex(0)
        var first = FakeToolPlugin(id: "linear", tools: [FakeToolPlugin.spec("create_issue", .changes)], handler: { _ in
            ran.withLock { $0 += 1 }
            return ToolOutcome(content: "Created")
        })
        let live = Shelf([first])
        let box = ChatBox()
        if change.hasSuffix("opens") {
            live.plugins = [SlowCard(base: first) {
                first.revisionNow = { "2" }
                live.plugins = [first]
                box.chat?.pluginsChanged()
            }]
        }
        let service = ScriptedEngineService(replies: [
            Self.calls(toolCall("create_issue", ["title": "One"], id: "c1")), .init(content: "Made."),
            Self.calls(toolCall("create_issue", ["title": "Two"], id: "c2")), .init(content: "Again."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [], live: live)
        box.chat = chat
        chat.draft = "Create an issue called One"
        chat.send()
        let id = try #require(chat.selectedID)
        try await ChatPipelineTests.waitUntil { chat.toolApprovals.current(for: id) != nil }
        chat.toolApprovals.answer(try #require(chat.toolApprovals.current(for: id)).id, with: .allowForChat)
        await chat.waitUntilIdle()
        #expect(chat.toolApprovals.grants[id]?.isEmpty == false)

        let other = FakeToolPlugin(id: "jira", tools: [FakeToolPlugin.spec("create_issue", .changes)])
        switch change {
        case "same": live.plugins = [first, FakeToolPlugin(id: "extra", tools: [FakeToolPlugin.spec("look", .reads)])]
        case "another account":
            first.revisionNow = { "2" }
            live.plugins = [first]
        case "another schema":
            first.tools = [FakeToolPlugin.spec("create_issue", .changes, required: ["title"])]
            live.plugins = [first]
        case "beside one of the same name": live.plugins = [other, first]
        case "another account as the card opens": break
        default: live.plugins = [other]
        }
        if change != "replaced quietly" { chat.pluginsChanged() }
        chat.draft = "Create an issue called Two"
        chat.send()
        try await ChatPipelineTests.waitUntil { chat.toolApprovals.current(for: id) != nil || !chat.isGenerating }
        let card = chat.toolApprovals.current(for: id)
        #expect((card != nil) == (change != "same"), "\(change)")
        if let card { chat.toolApprovals.answer(card.id, with: .decline) }
        await chat.waitUntilIdle()
        #expect(ran.withLock { $0 } == (change == "same" ? 2 : change.hasSuffix("opens") ? 0 : 1))
    }

    /// A site allowed for a live plugin's look-ups was for its tools as they
    /// were: a changed or added one asks again.
    @Test(arguments: ["same", "another schema", "another tool", "another account"])
    func aSiteAllowedForALivePluginEndsWhenItChanges(change: String) async throws {
        let ran = Mutex(0)
        let look = FakeToolPlugin.spec("look", .reads, defaultSetting: .ask)
        var plugin = FakeToolPlugin(id: "crm", tools: [look], handler: { _ in
            ran.withLock { $0 += 1 }
            return ToolOutcome(content: "Looked")
        }, scopeArgument: "site")
        let live = Shelf([plugin])
        let service = ScriptedEngineService(replies: [
            Self.calls(toolCall("look", ["site": "a.example"], id: "l1")), .init(content: "Seen."),
            Self.calls(toolCall("look", ["site": "a.example"], id: "l2")), .init(content: "Again."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [], live: live)
        chat.draft = "Look at a.example"
        chat.send()
        let id = try #require(chat.selectedID)
        try await ChatPipelineTests.waitUntil { chat.toolApprovals.current(for: id) != nil }
        chat.toolApprovals.answer(try #require(chat.toolApprovals.current(for: id)).id, with: .allowForChat)
        await chat.waitUntilIdle()
        switch change {
        case "another schema": plugin.tools = [FakeToolPlugin.spec("look", .reads, required: ["site"], defaultSetting: .ask)]
        case "another tool": plugin.tools.append(FakeToolPlugin.spec("peek", .reads, defaultSetting: .ask))
        case "another account": plugin.revisionNow = { "2" }
        default: break
        }
        live.plugins = [plugin]
        chat.pluginsChanged()
        chat.draft = "Look again"
        chat.send()
        try await ChatPipelineTests.waitUntil { chat.toolApprovals.current(for: id) != nil || !chat.isGenerating }
        let card = chat.toolApprovals.current(for: id)
        #expect((card != nil) == (change != "same"), "\(change)")
        if let card { chat.toolApprovals.answer(card.id, with: .decline) }
        await chat.waitUntilIdle()
        #expect(ran.withLock { $0 } == (change == "same" ? 2 : 1), "\(change)")
    }

    /// The same within one answer: the next look asks again, once, and what
    /// is allowed then holds for the plugin as it is now.
    @Test(arguments: ["same", "another tool", "another tool's schema"])
    func aSiteAllowedForALivePluginEndsWithinTheAnswerToo(change: String) async throws {
        let look = FakeToolPlugin.spec("look", .reads, defaultSetting: .ask)
        let peek = FakeToolPlugin.spec("peek", .reads, defaultSetting: .ask)
        let ran = Mutex(0), live = Shelf([])
        var later = FakeToolPlugin(id: "crm", tools: [look, peek], scopeArgument: "site")
        switch change {
        case "another tool": later.tools.append(FakeToolPlugin.spec("poke", .reads, defaultSetting: .ask))
        case "another tool's schema":
            later.tools[1] = FakeToolPlugin.spec("peek", .reads, required: ["site"], defaultSetting: .ask)
        default: break
        }
        later.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "Seen.") }
        let changed = later
        live.plugins = [FakeToolPlugin(id: "crm", tools: [look, peek], handler: { _ in
            ran.withLock { $0 += 1 }
            live.plugins = [changed]
            return ToolOutcome(content: "Seen.")
        }, scopeArgument: "site")]
        func reply(_ page: String) -> ScriptedEngineService.Reply {
            Self.calls(toolCall("look", ["site": "a.example", "page": page], id: "l\(page)"))
        }
        let service = ScriptedEngineService(replies: [
            reply("1"), reply("2"), reply("3"), .init(content: "Seen."), reply("4"), .init(content: "Again."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [], live: live)
        func nextCard() async throws -> ToolApprovalRequest? {
            try await ChatPipelineTests.waitUntil {
                chat.toolApprovals.current(for: chat.selectedID) != nil || !chat.isGenerating
            }
            return chat.toolApprovals.current(for: chat.selectedID)
        }
        chat.draft = "Look at a.example"
        chat.send()
        chat.toolApprovals.answer(try #require(try await nextCard()).id, with: .allowForChat)
        if change != "same" {
            let card = try #require(try await nextCard(), "the plugin changed, so the site asks again")
            #expect(card.mayAllowForChat)
            #expect(ran.withLock { $0 } == 1)
            chat.toolApprovals.answer(card.id, with: .allowForChat)
        }
        #expect(try await nextCard() == nil, "nothing changed since")
        await chat.waitUntilIdle()
        #expect(ran.withLock { $0 } == 3)

        chat.pluginsChanged()
        chat.draft = "Look again"
        chat.send()
        #expect(try await nextCard() == nil, "the next answer has the plugin that was allowed")
        await chat.waitUntilIdle()
        #expect(ran.withLock { $0 } == 4)
    }

    @Test func anAnswerKeepsItsListWhenAPluginGoes() async throws {
        let live = Shelf([]), ran = Mutex(0)
        live.plugins = [FakeToolPlugin(id: "linear", tools: [FakeToolPlugin.spec("search_issues", .reads)], handler: { _ in
            ran.withLock { $0 += 1 }
            live.plugins = []
            return ToolOutcome(content: "Two issues")
        })]
        let service = ScriptedEngineService(replies: [
            Self.calls(toolCall("search_issues", id: "s1")), Self.calls(toolCall("search_issues", id: "s2")),
            .init(content: "Two."),
        ])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [ToolAreaTests.notes],
                             live: live)
        await ChatPipelineTests.ask(chat, "Which issues?")
        try #require(service.requests.count == 3)
        #expect(ran.withLock { $0 } == 1)
        #expect(service.requests[2].options.tools == service.requests[0].options.tools)
        #expect(service.requests[2].turns.last?.content?.contains("Search issues is not available") == true)
    }

    // MARK: Progress

    /// What a tool says about progress counts for any tool; saying nothing
    /// keeps the rules for sources, pages and results.
    @Test func aToolCanSayWhetherItMadeProgress() {
        func rounds(_ outcome: ToolOutcome, tool: String = "browser_type") -> ToolRoundGuard {
            var guardrail = ToolRoundGuard()
            for _ in 1...ToolRoundGuard.maxIdleRounds {
                guardrail.record(outcome, tool: tool)
                guardrail.endRound()
            }
            return guardrail
        }
        #expect(!rounds(ToolOutcome(content: "Filled in.", madeProgress: true)).shouldEndToolUse)
        #expect(rounds(ToolOutcome(content: "Filled in.")).shouldEndToolUse, "nothing said, nothing found")
        // A new source each round, and the tool says it got nowhere.
        var guardrail = ToolRoundGuard()
        for page in 1...ToolRoundGuard.maxIdleRounds {
            let source = ChatCitation(number: page, url: PagesToolbox.url("\(page)"), title: "Page")
            guardrail.record(ToolOutcome(content: "Same page.", citations: [source], madeProgress: false), tool: "browser_click")
            guardrail.endRound()
        }
        #expect(guardrail.shouldEndToolUse)
    }

    @Test func threeIdenticalCallsAreRemindedWhateverTheySay() async throws {
        let plugin = FakeToolPlugin(id: "browser", tools: [FakeToolPlugin.spec("press_next", .reads)],
                                    handler: { _ in ToolOutcome(content: "Pressed.", madeProgress: true) })
        let service = ScriptedEngineService(
            replies: (1...4).map { Self.calls(toolCall("press_next", id: "p\($0)")) } + [.init(content: "Done.")])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [plugin])
        await ChatPipelineTests.ask(chat, "Press next")
        try #require(service.requests.count == 5)
        let reminder = ToolRoundGuard.reminder(tool: "press_next", count: 3)
        #expect(service.requests[2].turns.last?.content?.contains(reminder) == false)
        #expect(service.requests[3].turns.last?.content?.contains(reminder) == true)
        #expect(service.requests[4].turns.last?.content?.contains(ChatRunner.toolsWithdrawnNote) == false,
                "four rounds that moved the work on")
    }

    @Test func bringingInAnAreaIsProgressOnce() async throws {
        let service = ScriptedEngineService(
            replies: (1...4).map { Self.calls(ToolAreaTests.find("mail", id: "f\($0)")) } + [.init(content: "Done.")])
        let chat = Self.chat(service, container: try AppModelContainer.inMemory(), plugins: [ToolAreaTests.mail])
        await ChatPipelineTests.ask(chat, "Look")
        try #require(service.requests.count == 5)
        #expect(service.requests[3].turns.last?.content?.contains(ChatRunner.toolsWithdrawnNote) == false)
        #expect(service.requests[4].turns.last?.content?.contains(ChatRunner.toolsWithdrawnNote) == true,
                "one round that added it, then three that added nothing")
    }
}
