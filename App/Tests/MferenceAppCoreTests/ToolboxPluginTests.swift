import Foundation
@testable import MferenceAppCore
import Testing

/// The Web and Files toolboxes as registry plugins: same tool names,
/// schemas and results as calling the toolboxes directly.
@MainActor
@Suite struct ToolboxPluginTests {
    /// A stand-in web toolbox with the real spec's tools and fixed results.
    struct FixedWeb: ChatToolbox {
        let spec: WebAnswersSpec
        func systemPrompt(now: Date) -> String? { spec.systemPrompt(now: now) }
        var definitions: [ToolDefinition] { spec.tools }
        func run(_ call: ToolCall) async -> ToolOutcome {
            ToolOutcome(content: "[1] Page one\n[2] Page two", steps: [.search("q", results: 2)],
                        citations: [ChatCitation(number: 1, url: URL(string: "https://a.example")!, title: "A"),
                                    ChatCitation(number: 2, url: URL(string: "https://b.example")!, title: "B")])
        }
    }

    static func files() -> FilesToolbox { FilesToolbox { _ in FindChatToolsTests.results } }

    @Test func webPluginOffersTheSpecTools() throws {
        let spec = try WebAnswersSpec.load()
        let plugin = ToolboxPlugin.web(spec: spec) { _ in FixedWeb(spec: spec) }
        #expect(plugin.tools.map(\.definition) == spec.tools)
        #expect(plugin.tools.map(\.name) == ["web_search", "open_page"])
        #expect(plugin.tools.allSatisfy { $0.effect == .leavesMac })
        #expect(plugin.chip == .web)
        #expect(plugin.presentation(of: toolCall("web_search", ["query": "rain in Oslo"]))
                == ToolPresentation(title: "Search the web", summary: "rain in Oslo", kind: .web))
        #expect(plugin.presentation(of: toolCall("open_page", ["url": "https://www.yr.no/en/forecast"])).summary
                == "www.yr.no")
    }

    @Test func filesPluginGivesTheToolboxResult() async throws {
        let plugin = ToolboxPlugin.files { _ in Self.files() }
        #expect(plugin.tools.map(\.definition) == Self.files().definitions)
        #expect(plugin.tools.first?.effect == .reads)
        #expect(plugin.chip == .files)
        let registry = ToolRegistry()
        _ = try registry.register(plugin)
        let answer = try #require(registry.makeAnswer(for: ToolRequest(conversation: UUID(), chips: [.files])))
        let search = toolCall("search_files", ["query": "pets"])
        let direct = await Self.files().run(search)
        let piped = await ToolPipeline().run(search, in: answer)
        #expect(piped.status == .ran)
        #expect(piped.outcome == direct)
        #expect(answer.systemPrompt(now: .now) == Self.files().systemPrompt(now: .now))
    }

    @Test func pluginsAreOffOutsideTheirChips() throws {
        let spec = try WebAnswersSpec.load()
        let registry = ToolRegistry()
        _ = try registry.register(ToolboxPlugin.web(spec: spec) { _ in FixedWeb(spec: spec) })
        _ = try registry.register(ToolboxPlugin.files { _ in Self.files() })
        #expect(registry.makeAnswer(for: ToolRequest(conversation: nil)) == nil)
        #expect(registry.makeAnswer(for: ToolRequest(conversation: nil, chips: [.files]))?.definitions.map(\.name)
                == ["search_files"])
        // Find off: the plugin has no toolbox, so Files offers nothing.
        let off = ToolRegistry()
        _ = try off.register(ToolboxPlugin.files { _ in nil })
        #expect(off.makeAnswer(for: ToolRequest(conversation: nil, chips: [.files])) == nil)
    }

    @Test func fencedWebAndFilesResultsAreNeverCut() async throws {
        let spec = try WebAnswersSpec.load()
        struct LongWeb: ChatToolbox {
            let spec: WebAnswersSpec
            func systemPrompt(now: Date) -> String? { nil }
            var definitions: [ToolDefinition] { spec.tools }
            func run(_ call: ToolCall) async -> ToolOutcome {
                let block = { (code: String) in
                    "<<<WEB CONTENT \(code)>>>\n" + String(repeating: "page text ", count: 1_000)
                        + "\n<<<END WEB CONTENT \(code)>>>"
                }
                return ToolOutcome(content: [block("a"), block("b"), block("c")].joined(separator: "\n"))
            }
        }
        let registry = ToolRegistry()
        _ = try registry.register(ToolboxPlugin.web(spec: spec) { _ in LongWeb(spec: spec) })
        let answer = try #require(registry.makeAnswer(for: ToolRequest(conversation: nil, chips: [.web])))
        let pipeline = ToolPipeline(limits: ToolPipelineLimits(maxResultCharacters: 4_000))
        let result = await pipeline.run(toolCall("web_search", ["query": "x"]), in: answer)
        #expect(result.charactersLeftOut == 0)
        #expect(result.outcome.content == result.fullContent)
        #expect(result.outcome.content.contains("<<<END WEB CONTENT a>>>"))
        #expect(!ToolboxPlugin.files { _ in nil }.mayShortenResults)
    }

    @Test func pipelineToolboxMatchesCombinedToolbox() async throws {
        let spec = try WebAnswersSpec.load()
        let registry = ToolRegistry()
        _ = try registry.register(ToolboxPlugin.web(spec: spec) { _ in FixedWeb(spec: spec) })
        _ = try registry.register(ToolboxPlugin.files { _ in Self.files() })
        let answer = try #require(registry.makeAnswer(for: ToolRequest(conversation: UUID(), chips: [.web, .files])))
        let adapter = PipelineToolbox(answer: answer, pipeline: ToolPipeline())
        let combined = CombinedToolbox([FixedWeb(spec: spec), Self.files()])
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        #expect(adapter.definitions == combined.definitions)
        #expect(adapter.systemPrompt(now: now) == combined.systemPrompt(now: now))
        let search = toolCall("web_search", ["query": "lease law"])
        let files = toolCall("search_files", ["query": "lease"], id: "c2")
        #expect(await adapter.run(search) == (await combined.run(search)))
        #expect(await adapter.run(files) == (await combined.run(files)))
    }
}
