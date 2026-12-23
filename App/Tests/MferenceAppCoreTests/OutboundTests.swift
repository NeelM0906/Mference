import Foundation
@testable import MferenceAppCore
import Synchronization
import Testing

/// Remembers what the pipeline showed it and answers from a script.
final class ScriptedOutbound: OutboundChecking {
    private let state: Mutex<(verdict: OutboundVerdict, checked: [OutboundRequest], rows: [OutboundRow])>
    init(_ verdict: OutboundVerdict = .clear) { state = Mutex((verdict, [], [])) }
    var checked: [OutboundRequest] { state.withLock { $0.checked } }
    var rows: [OutboundRow] { state.withLock { $0.rows } }
    func check(_ request: OutboundRequest, personWrote: [String]) async -> OutboundVerdict {
        state.withLock { $0.checked.append(request); return $0.verdict }
    }
    func record(_ row: OutboundRow) async { state.withLock { $0.rows.append(row) } }
}

@MainActor
@Suite struct OutboundTests {
    static let files = FakeToolPlugin(id: "files", tools: [FakeToolPlugin.spec("search_files", .reads)],
                                      handler: { _ in ToolOutcome(content: "The flat is at 14 Harbour Lane, Portland.") },
                                      returnsPrivateText: true)
    static let web = FakeToolPlugin(id: "web", tools: [FakeToolPlugin.spec("web_search", .leavesMac)], chip: .web)

    func answer(_ plugins: [any ToolPlugin], text: ChatText = ChatText()) throws -> ToolAnswer {
        let registry = ToolRegistry()
        for plugin in plugins { _ = try registry.register(plugin) }
        return try #require(registry.makeAnswer(for: ToolRequest(conversation: UUID(), chips: [.web]), chatText: text))
    }

    @Test func aSearchWithTextFromAFileAsksAndShowsIt() async throws {
        let approver = ScriptedApprover([.decline, .approveOnce]), outbound = ScriptedOutbound()
        let pipeline = ToolPipeline(approvals: approver, outbound: outbound, asksBeforePrivateTextLeaves: true)
        let answer = try answer([Self.files, Self.web], text: ChatText(personWrote: ["Find a plumber near my flat"]))
        #expect(await pipeline.run(toolCall("search_files"), in: answer).status == .ran)
        let search = toolCall("web_search", ["query": "plumber Harbour Lane"])
        let declined = await pipeline.run(search, in: answer)
        #expect(declined.status == .declined)
        #expect(declined.fullContent.contains("“Harbour”"), "the model hears what to leave out")
        let card = try #require(approver.asked.first)
        #expect(card.presentation.marks?.map(\.text) == ["Harbour", "Lane"])
        #expect(card.presentation.preview == "query: plumber Harbour Lane")
        #expect(!card.mayAllowForChat)
        #expect(outbound.rows.isEmpty, "a declined search left nothing")

        #expect(await pipeline.run(search, in: answer).status == .ran)
        #expect(outbound.rows.map(\.fields) == [[OutboundField("query", "plumber [hidden] [hidden]")]])
        #expect(outbound.rows.first?.answer == .approved)

        #expect(await pipeline.run(toolCall("web_search", ["query": "plumber"]), in: answer).status == .ran)
        #expect(approver.asked.count == 2, "an ordinary search asks nothing")
        #expect(outbound.rows.last?.answer == .notAsked)
    }

    @Test func aChatGrantDoesNotCoverPrivateText() async throws {
        let approver = ScriptedApprover([.decline], granted: [.tool("web_search")])
        let answer = try answer([Self.web], text: ChatText(privateText: ["Ask for Marta Lindqvist at the office"]))
        let pipeline = ToolPipeline(approvals: approver, asksBeforePrivateTextLeaves: true)
        #expect(await pipeline.run(toolCall("web_search", ["query": "Marta Lindqvist"]), in: answer).status == .declined)
    }

    @Test func aToolThatCannotShowWhatItSendsIsRefused() async throws {
        let ran = Mutex(0)
        var silent = Self.web
        silent.saysWhatItSends = false
        silent.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "sent") }
        #expect(await ToolPipeline().run(toolCall("web_search", ["query": "x"]), in: try answer([silent])).status == .refused)
        #expect(ran.withLock { $0 } == 0)
    }

    @Test func theCheckCanRefuseAndAPrivateChatKeepsNoText() async throws {
        let refusing = ScriptedOutbound(.refuse("That is a password."))
        let call = toolCall("web_search", ["query": "hunter2"])
        #expect(await ToolPipeline(outbound: refusing).run(call, in: try answer([Self.web])).status == .refused)
        #expect(refusing.rows.isEmpty)
        let recording = ScriptedOutbound()
        let secret = try answer([Self.web], text: ChatText(isPrivateChat: true))
        #expect(await ToolPipeline(outbound: recording).run(call, in: secret).status == .ran)
        #expect(recording.rows.count == 1 && recording.rows.allSatisfy(\.fields.isEmpty))
    }

    /// Every tool the app ships that leaves the Mac says what it sends.
    @Test func everyShippedToolThatLeavesSaysWhatItSends() throws {
        let spec = try WebAnswersSpec.load()
        let web = ToolboxPlugin.web(spec: spec) { _ in nil }
        #expect(!web.returnsPrivateText && ToolboxPlugin.files { _ in nil }.returnsPrivateText)
        #expect(web.outbound(for: toolCall("web_search", ["query": "kettle"]))
                == OutboundContent(destination: "Web search", fields: [OutboundField("Search", "kettle")]))
        #expect(web.outbound(for: toolCall("open_page", ["url": "https://a.example/s?q=Harbour%20Lane+14"]))
                == OutboundContent(destination: "a.example",
                                   fields: [OutboundField("Page", "https://a.example/s?q=Harbour Lane 14")]))
        let plugins: [any ToolPlugin] = [web, ToolboxPlugin.files { _ in nil }] + (try AppServices.preview()).changeTools
        for plugin in plugins {
            for tool in plugin.tools where tool.leavesMac {
                #expect(plugin.outbound(for: toolCall(tool.name, ["query": "x", "url": "https://a.example"])) != nil)
            }
        }
    }
}
