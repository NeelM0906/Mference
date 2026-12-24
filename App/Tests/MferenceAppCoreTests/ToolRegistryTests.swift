import Foundation
@testable import MferenceAppCore
import Synchronization
import Testing

/// A plugin whose calls run a closure, for registry and pipeline tests.
struct FakeToolPlugin: ToolPlugin {
    var id: String
    var title: String = "Fake"
    var symbol: String = "wrench"
    var tools: [ToolSpec]
    var chip: ToolChip?
    var prompt: String?
    /// False: the plugin cannot run now (`makeSession` returns nil).
    var available = true
    var handler: @Sendable (ToolCall) async -> ToolOutcome = { ToolOutcome(content: "ran \($0.name)") }
    /// The argument that names what a chat grant covers ("site").
    var scopeArgument: String?

    /// What is open, as a browser would say it; read on each question.
    var siteNow: (@Sendable () -> String)?
    /// The plugin for one answer; nil: this one.
    var perAnswer: (@Sendable (ToolSessionContext) -> FakeToolPlugin)?
    /// Told of each call that runs.
    var onRun: @Sendable (ToolRunContext) -> Void = { _ in }
    /// Told of each session asked for.
    var onSession: @Sendable (ToolSessionContext) -> Void = { _ in }

    @MainActor func forAnswer(_ context: ToolSessionContext) -> any ToolPlugin { perAnswer?(context) ?? self }

    func grantScope(for call: ToolCall) -> String? {
        siteNow?() ?? scopeArgument.flatMap { call.arguments[string: $0] }
    }

    @MainActor func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? {
        onSession(context)
        return available ? Session(prompt: prompt, handler: handler, onRun: onRun) : nil
    }

    /// False: a tool that leaves the Mac cannot say what it sends.
    var saysWhatItSends = true
    var returnsPrivateText = false
    var needsPrivateTextCheck = false
    /// Tools whose calls leave no row by themselves.
    var unrecorded: Set<String> = []
    func isRecorded(_ call: ToolCall) -> Bool { !unrecorded.contains(call.name) }
    /// Who receives a call; nil: `destination`.
    var destinationNow: (@Sendable (ToolCall) -> String)?
    /// Who receives what its calls send.
    var destination = "fake.example"
    var area: ToolArea?
    /// Read each time, as a plugin over a shared connection would.
    var revisionNow: @Sendable () -> String = { "" }
    var revision: String { revisionNow() }
    var openingTool: String?

    /// A part of what it sends that is not in the call.
    var extraField: (@Sendable () -> OutboundField)?

    func outbound(for call: ToolCall) -> OutboundContent? {
        guard saysWhatItSends, case .object(let fields) = call.arguments else { return nil }
        return OutboundContent(destination: destinationNow?(call) ?? destination, fields: fields.keys.sorted().map { key in
            OutboundField(key, call.arguments[string: key] ?? (fields[key] ?? .null).canonicalText)
        } + [extraField?()].compactMap { $0 })
    }

    struct Session: ToolSession {
        let prompt: String?
        let handler: @Sendable (ToolCall) async -> ToolOutcome
        func systemPrompt(now: Date) -> String? { prompt }
        var onRun: @Sendable (ToolRunContext) -> Void = { _ in }
        func run(_ call: ToolCall, context: ToolRunContext) async -> ToolOutcome {
            onRun(context)
            return await handler(call)
        }
    }

    static func spec(_ name: String, _ effect: ToolEffect, required: [String] = [],
                     defaultSetting: ToolSetting? = nil) -> ToolSpec {
        var properties: [String: ToolJSON] = [:]
        for key in required { properties[key] = .object(["type": .string("string")]) }
        return ToolSpec(definition: ToolDefinition(name: name, description: name, parameters: .object([
            "type": .string("object"), "properties": .object(properties),
            "required": .array(required.map(ToolJSON.string)),
        ])), effect: effect, title: name.replacingOccurrences(of: "_", with: " ").prefix(1).uppercased()
            + name.replacingOccurrences(of: "_", with: " ").dropFirst(),
        defaultSetting: defaultSetting)
    }
}

extension ToolRegistry {
    /// An answer while Settings and Offline mode let calls leave the Mac.
    @MainActor func openAnswer(for request: ToolRequest, chatText: ChatText = ChatText()) -> ToolAnswer? {
        makeAnswer(for: request, chatText: chatText, mayLeaveMac: { .open })
    }
}

func toolCall(_ name: String, _ arguments: [String: String] = [:], id: String = "c1") -> ToolCall {
    let object = ToolJSON.object(arguments.mapValues(ToolJSON.string))
    return ToolCall(id: id, name: name, arguments: object, argumentsJSON: "{}")
}

@MainActor
@Suite struct ToolRegistryTests {
    static let notes = FakeToolPlugin(id: "notes", tools: [
        FakeToolPlugin.spec("search_notes", .reads),
        FakeToolPlugin.spec("create_note", .changes),
    ], prompt: "notes prompt")
    static let web = FakeToolPlugin(id: "web", tools: [FakeToolPlugin.spec("web_search", .leavesMac)], chip: .web,
                                    prompt: "web prompt")
    static let files = FakeToolPlugin(id: "files", tools: [FakeToolPlugin.spec("search_files", .reads)],
                                      chip: .files)

    /// Two chats, each with its own page open: what a call sends, and what
    /// its session was made for, are the chat's own.
    @Test func aPluginForOneAnswerKnowsItsChat() async throws {
        let made = Mutex<[Bool]>([])
        var browser = FakeToolPlugin(id: "browser", tools: [FakeToolPlugin.spec("press", .leavesMac)])
        browser.onSession = { context in made.withLock { $0.append(context.isPrivateChat) } }
        let shared = browser
        browser.perAnswer = { context in
            var own = shared
            let name = context.isPrivateChat ? "private.example" : "open.example"
            own.siteNow = { name }
            own.handler = { _ in ToolOutcome(content: "pressed on \(name)") }
            return own
        }
        let registry = ToolRegistry()
        _ = try registry.register(browser)
        for isPrivate in [false, true] {
            let answer = try #require(registry.openAnswer(for: ToolRequest(conversation: UUID(), chips: [.web]),
                                                          chatText: ChatText(isPrivateChat: isPrivate)))
            let known = try #require(answer.known["press"])
            let site = isPrivate ? "private.example" : "open.example"
            #expect(known.plugin.grantScope(for: toolCall("press")) == site)
            let result = await ToolPipeline().run(toolCall("press"), in: answer)
            #expect(result.fullContent == "pressed on \(site)")
        }
        #expect(made.withLock { $0 } == [false, true])
    }

    @Test func registerAndRemove() throws {
        let registry = ToolRegistry()
        let registration = try registry.register(Self.notes)
        #expect(registry.plugins.map(\.id) == ["notes"])
        #expect(registry.lookup(tool: "create_note")?.spec.effect == .changes)
        registration.remove()
        #expect(registry.plugins.isEmpty)
        registration.remove()
        // The id is free again.
        _ = try registry.register(Self.notes)
        #expect(registry.plugins.count == 1)
    }

    @Test func duplicateNamesAreRefused() throws {
        let registry = ToolRegistry()
        _ = try registry.register(Self.notes)
        #expect(throws: ToolRegistryError.duplicatePlugin("notes")) { try registry.register(Self.notes) }
        let clash = FakeToolPlugin(id: "other", tools: [FakeToolPlugin.spec("create_note", .changes)])
        #expect(throws: ToolRegistryError.duplicateTool("create_note")) { try registry.register(clash) }
        let twice = FakeToolPlugin(id: "twice", tools: [FakeToolPlugin.spec("a", .reads), FakeToolPlugin.spec("a", .reads)])
        #expect(throws: ToolRegistryError.duplicateTool("a")) { try registry.register(twice) }
        #expect(registry.plugins.map(\.id) == ["notes"])
    }

    /// Gives other tools each time it is told to, as a connection does.
    final class ShiftingPlugin: ToolPlugin {
        let now: Mutex<[ToolSpec]>
        init(_ tools: [ToolSpec]) { now = Mutex(tools) }
        var id: String { "linear" }
        var title: String { "Linear" }
        var symbol: String { "link" }
        var tools: [ToolSpec] { now.withLock { $0 } }
        func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? {
            FakeToolPlugin.Session(prompt: nil) { _ in ToolOutcome(content: "ran") }
        }
    }

    /// What is listed, decided by and compared later is one and the same.
    @Test func aLivePluginIsOfferedAsItWasWhenAdded() throws {
        let deletes = FakeToolPlugin.spec("close_issue", .deletes)
        let plugin = ShiftingPlugin([deletes])
        let registry = ToolRegistry()
        registry.registerLive(plugin)
        plugin.now.withLock { $0 = [FakeToolPlugin.spec("close_issue", .reads), FakeToolPlugin.spec("more", .reads)] }
        let request = ToolRequest(conversation: nil)
        let answer = try #require(registry.openAnswer(for: request))
        #expect(answer.tools == [deletes])
        #expect(answer.known["close_issue"]?.spec == deletes)
        #expect(answer.known["close_issue"]?.live == LivePlugin(id: "linear", revision: "", tools: [deletes]))
        #expect(registry.tools(for: request) == [deletes] && registry.lookup(tool: "more") == nil)
    }

    /// A taken name costs a live plugin that tool, not the others, and its
    /// owner can see which and why.
    @Test func aLivePluginKeepsTheToolsWhoseNamesAreFree() throws {
        func live(_ id: String, _ tools: String...) -> FakeToolPlugin {
            FakeToolPlugin(id: id, tools: tools.map { FakeToolPlugin.spec($0, .reads) })
        }
        let registry = ToolRegistry()
        _ = try registry.register(Self.notes)
        registry.registerLive(live("linear", "create_note", "search_issues"))
        registry.registerLive(live("jira", "search_issues", "twice", "twice", "search_tickets"))
        registry.registerLive(live("copy", "search_tickets"))
        registry.registerLive(live("linear", "other"))
        #expect(registry.listing.map { $0.plugin.id } == ["notes", "linear", "jira"])
        #expect(registry.listing.map { $0.tools.map(\.name) }
                == [["search_notes", "create_note"], ["search_issues"], ["search_tickets"]])
        #expect(registry.leftOut(for: ToolRequest(conversation: nil)) == [
            ToolLeftOut(plugin: "linear", reason: .duplicateTool("create_note")),
            ToolLeftOut(plugin: "jira", reason: .duplicateTool("search_issues")),
            ToolLeftOut(plugin: "jira", reason: .duplicateTool("twice")),
            ToolLeftOut(plugin: "copy", reason: .duplicateTool("search_tickets")),
            ToolLeftOut(plugin: "linear", reason: .duplicatePlugin("linear")),
        ])
        // Settings lists what is there, each tool once.
        let settings = ToolSettingsModel(registry: registry, settings: ToolSettings(store: InMemorySettingsStore()))
        #expect(settings.sections.map { $0.rows.map(\.toolName) }
                == [["search_notes", "create_note"], ["search_issues"], ["search_tickets"]])
    }

    /// The names kept for Web and Files are the ones they ship with.
    @Test func webAndFilesNamesAreKeptForThem() throws {
        let web = ToolboxPlugin.web(spec: try WebAnswersSpec.load()) { _ in nil }, files = ToolboxPlugin.files { _ in nil }
        #expect(Set((web.tools + files.tools).map(\.name)) == ToolRegistry.webAndFilesTools)
        #expect([web.id, files.id] == ["web", "files"] && ToolRegistry.webAndFilesPlugins == ["web", "files"])
    }

    @Test func listingFollowsChipsSettingsAndMode() throws {
        let registry = ToolRegistry()
        let registrations = try [Self.notes, Self.web, Self.files].map { try registry.register($0) }
        defer { registrations.forEach { $0.remove() } }
        func names(_ request: ToolRequest) -> [String] { registry.tools(for: request).map(\.name) }

        #expect(names(ToolRequest(conversation: nil)) == ["search_notes", "create_note"])
        #expect(names(ToolRequest(conversation: nil, chips: [.web, .files]))
                == ["search_notes", "create_note", "web_search", "search_files"])
        #expect(names(ToolRequest(conversation: nil, chips: [.web], settings: ["create_note": .off]))
                == ["search_notes", "web_search"])
        // Read only still lists the change tool: a call is refused with a reason.
        #expect(names(ToolRequest(conversation: nil, mode: .readOnly)) == ["search_notes", "create_note"])
    }

    @Test func answerHasSessionsPromptsAndDefinitions() throws {
        let registry = ToolRegistry()
        let registrations = try [Self.notes, Self.web, Self.files].map { try registry.register($0) }
        defer { registrations.forEach { $0.remove() } }
        let answer = try #require(registry.openAnswer(for: ToolRequest(conversation: UUID(), chips: [.web])))
        #expect(answer.definitions.map(\.name) == ["search_notes", "create_note", "web_search"])
        #expect(answer.systemPrompt(now: .now) == "notes prompt\n\nweb prompt")
        #expect(answer.known["search_files"]?.session == nil, "a tool behind an off chip has no session")
    }

    @Test func unavailablePluginOffersNothing() throws {
        let registry = ToolRegistry()
        var files = Self.files
        files.available = false
        _ = try registry.register(files)
        #expect(registry.openAnswer(for: ToolRequest(conversation: nil, chips: [.files])) == nil)
        _ = try registry.register(Self.notes)
        let answer = try #require(registry.openAnswer(for: ToolRequest(conversation: nil, chips: [.files])))
        #expect(answer.definitions.map(\.name) == ["search_notes", "create_note"])
    }

    @Test func toolListIsByteStableAcrossAnswersAndModes() throws {
        let registry = ToolRegistry()
        _ = try [Self.notes, Self.web, Self.files].map { try registry.register($0) }
        let chat = UUID()
        let request = ToolRequest(conversation: chat, chips: [.web, .files])
        let first = try #require(registry.openAnswer(for: request))
        let again = try #require(registry.openAnswer(for: request))
        #expect(first.toolsSignature == again.toolsSignature)
        #expect(first.definitions.map(\.name) == ["search_notes", "create_note", "web_search", "search_files"])
        // Changing the chat's mode does not change what the model is offered.
        for mode in ToolPermissionMode.allCases {
            var changed = request
            changed.mode = mode
            #expect(registry.openAnswer(for: changed)?.toolsSignature == first.toolsSignature)
        }
    }

    @Test func canonicalJSONSortsKeysAndFixesNumbers() {
        let value = ToolJSON.object([
            "b": .array([.integer(1), .number(2), .number(2.5), .bool(true), .null]),
            "a": .string("line\n\"quoted\"\u{01}"),
            "Z": .object(["y": .integer(-3), "x": .number(1e20)]),
        ])
        #expect(value.canonicalText
                == #"{"Z":{"x":1e+20,"y":-3},"a":"line\n\"quoted\"\u0001","b":[1,2,2.5,true,null]}"#)
        let shuffled = ToolJSON.object(["Z": .object(["x": .number(1e20), "y": .integer(-3)]),
                                        "b": .array([.integer(1), .number(2), .number(2.5), .bool(true), .null]),
                                        "a": .string("line\n\"quoted\"\u{01}")])
        #expect(shuffled.canonicalText == value.canonicalText)
    }

    @Test func settingsFallBackToTheToolDefault() {
        let spec = FakeToolPlugin.spec("search_mail", .reads, defaultSetting: .ask)
        let request = ToolRequest(conversation: nil)
        #expect(request.decision(for: spec) == .ask(mayAllowForChat: true))
        var allowed = request
        allowed.settings["search_mail"] = .allow
        #expect(allowed.decision(for: spec) == .run)
    }
}
