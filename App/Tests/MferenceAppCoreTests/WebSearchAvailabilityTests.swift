import Foundation
import MferenceAppCore
import Testing

/// The model check's held-out run: after many searches every provider
/// refused this Mac (rate limits, a CAPTCHA), each search came back empty,
/// and the model rewrote its query five or six times without the person
/// being told. An extension of the serialized `WebToolboxTests`: the stub
/// transport's table is shared.
extension WebToolboxTests {
    static func blockedReply(_ engines: [[String]] = [["brave", "Suspended: too many requests"],
                                                        ["duckduckgo", "Suspended: CAPTCHA"],
                                                        ["wikidata", "Suspended: access denied"]],
                             results: [[String: String]] = []) -> StubURLProtocol.Reply {
        let body: [String: Any] = ["query": "q", "results": results, "unresponsive_engines": engines]
        return .init(contentType: "application/json", body: try! JSONSerialization.data(withJSONObject: body))
    }

    /// SearXNG's `/config`: the engines a general search uses are the
    /// enabled ones in "general" (a disabled one and an image engine do not count).
    static func configReply(general: [String] = ["brave", "duckduckgo", "wikidata"]) -> StubURLProtocol.Reply {
        var engines: [[String: Any]] = general.map { ["name": $0, "categories": ["general", "web"], "enabled": true] }
        engines.append(["name": "bing", "categories": ["general"], "enabled": false])
        engines.append(["name": "flickr", "categories": ["images"], "enabled": true])
        return .init(contentType: "application/json",
                     body: try! JSONSerialization.data(withJSONObject: ["engines": engines, "categories": ["general"]]))
    }

    static var configKey: String { "\(base.absoluteString)/config" }

    static let webTools: Set<String> = ["web_search", "open_page"]

    static var searchRequests: Int {
        StubURLProtocol.requests.filter { $0.path().hasSuffix("/search") }.count
    }

    @Test func blockedProvidersMakeWebSearchUnavailable() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply(), Self.configKey: Self.configReply()])
        let toolbox = try Self.depthToolbox()
        let log = ProgressLog()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]), progress: log.report)

        #expect(outcome.content.contains("Web search is temporarily unavailable"))
        #expect(outcome.content.contains("say plainly that the web could not be checked"))
        #expect(outcome.withdrawnTools == Self.webTools)
        #expect(outcome.steps == [.webSearchUnavailable])
        #expect(log.all.contains(.finished(.webSearchUnavailable)))
        #expect(Self.searchRequests == 1)
        // The engine list is read only to judge an empty answer.
        #expect(StubURLProtocol.requests.filter { $0.path().hasSuffix("/config") }.count == 1)

        // A rewrite in the same answer does not ask again.
        let again = await toolbox.run(Self.call("web_search", ["query": "ferry timetable"]))
        #expect(Self.searchRequests == 1)
        #expect(again.content.contains("still unavailable"))
        #expect(again.withdrawnTools == Self.webTools)
        #expect(again.steps.isEmpty)
    }

    @Test func emptyResultsWithNothingBlockedAreJustNoResults() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.searchReply([])])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(outcome.content.hasPrefix("No results for"))
        #expect(outcome.withdrawnTools.isEmpty)
        #expect(outcome.steps == [.search("ferry times", results: 0)])
    }

    /// Two searches that both found nothing end the searching: a third
    /// rewrite is refused without a request.
    @Test func searchingStopsAfterTwoEmptySearches() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.searchReply([])])
        let toolbox = try Self.depthToolbox()
        let first = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(first.withdrawnTools.isEmpty)
        let second = await toolbox.run(Self.call("web_search", ["query": "ferry timetable"]))
        #expect(second.withdrawnTools == Self.webTools)
        #expect(second.content.contains("\(WebToolbox.maxEmptySearches) searches found nothing"))
        #expect(Self.searchRequests == 2)
        let third = await toolbox.run(Self.call("web_search", ["query": "ferry schedule"]))
        #expect(Self.searchRequests == 2)
        #expect(third.withdrawnTools == Self.webTools)
        #expect(third.steps.isEmpty)
    }

    /// The cap is for answers where every search came back empty.
    @Test func emptySearchesAfterResultsAreNotCapped() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "snippet")]),
            "https://one.example/a": Self.page("One", "Ferries leave hourly."),
        ])
        let toolbox = try Self.depthToolbox()
        _ = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        StubURLProtocol.reset([Self.searchKey: Self.searchReply([])])
        let second = await toolbox.run(Self.call("web_search", ["query": "ferry fares"]))
        let third = await toolbox.run(Self.call("web_search", ["query": "ferry prices"]))
        #expect(second.withdrawnTools.isEmpty)
        #expect(third.withdrawnTools.isEmpty)
        #expect(Self.searchRequests == 2)
    }

    /// R11-1: one suspended engine among healthy ones, timeouts, or a
    /// network error are an empty search, not "rate-limiting this Mac".
    @Test func onlyEveryGeneralEngineSuspendedIsABlock() async throws {
        for engines in [[["duckduckgo", "Suspended: CAPTCHA"]],
                        [["brave", "timeout"], ["duckduckgo", "timeout"], ["wikidata", "timeout"]],
                        [["brave", "HTTP error"], ["duckduckgo", "Suspended: CAPTCHA"], ["wikidata", "HTTP error"]]] {
            StubURLProtocol.reset([Self.searchKey: Self.blockedReply(engines), Self.configKey: Self.configReply()])
            let outcome = try await Self.depthToolbox().run(Self.call("web_search", ["query": "ferry times"]))
            #expect(outcome.content.hasPrefix("No results for"), "\(engines)")
            #expect(outcome.withdrawnTools.isEmpty)
            #expect(outcome.steps == [.search("ferry times", results: 0)])
        }
        // Without the engine list, an empty answer is not called a block.
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply()])
        let unknown = try await Self.depthToolbox().run(Self.call("web_search", ["query": "ferry times"]))
        #expect(unknown.content.hasPrefix("No results for"))
    }

    @Test func searXNGReportsItsEnginesAndTheirState() throws {
        let response = try SearXNGClient.parseResponse(Self.blockedReply().body, limit: 8)
        #expect(response.results.isEmpty)
        #expect(response.unresponsiveEngines.map(\.name) == ["brave", "duckduckgo", "wikidata"])
        #expect(response.unresponsiveEngines.first?.reason == "Suspended: too many requests")
        #expect(response.suspendedEngines == ["brave", "duckduckgo", "wikidata"])
        #expect(response.isBlocked(generalEngines: ["brave", "duckduckgo", "wikidata"]))
        #expect(!response.isBlocked(generalEngines: ["brave", "duckduckgo", "wikidata", "mojeek"]))
        #expect(!response.isBlocked(generalEngines: []))
        // Results with every engine suspended but one: not blocked.
        let partial = try SearXNGClient.parseResponse(
            Self.blockedReply(results: [["url": "https://a.example/", "title": "A", "content": ""]]).body, limit: 8)
        #expect(partial.results.count == 1)
        #expect(!partial.isBlocked(generalEngines: ["brave", "duckduckgo", "wikidata"]))
        let general = try SearXNGClient.parseGeneralEngines(Self.configReply().body)
        #expect(general == ["brave", "duckduckgo", "wikidata"])
    }
}

/// The chat side: a tool result that ends tool use, and how the steps show.
@MainActor
@Suite struct WebSearchUnavailableChatTests {
    /// Web search that is unavailable, beside Files that works.
    struct EndingToolbox: ChatToolbox, ChatToolboxProvider {
        var withFiles = false
        func systemPrompt(now: Date) -> String? { nil }
        var definitions: [ToolDefinition] {
            [ToolDefinition(name: "web_search", description: "Search", parameters: .object([:]))]
                + (withFiles ? [ToolDefinition(name: "search_files", description: "Files", parameters: .object([:]))] : [])
        }
        func run(_ call: ToolCall) async -> ToolOutcome {
            if call.name == "search_files" { return ToolOutcome(content: "lease.pdf: rent €1,200") }
            return ToolOutcome(content: "Web search is temporarily unavailable.", steps: [.webSearchUnavailable],
                               withdrawnTools: ["web_search"])
        }
        func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
        func webUsageChanged(enabled: Bool) {}
        var needsWebConsent: Bool { false }
        func grantWebConsent() {}
    }

    @MainActor
    @Test func aToolThatEndsToolUseMakesTheModelAnswer() async throws {
        let second = ToolCall(id: "call-2", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatProgressTests.searchCall, second]),
            .init(content: "I could not check the web just now."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: EndingToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Ferry times?"
        chat.send()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        let final = service.requests[1]
        #expect(final.options.tools.isEmpty)
        #expect(final.turns.last?.content?.hasSuffix(ChatViewModel.toolsWithdrawnNote) == true)
        // Not the person's Answer now: no short note, the model's own thinking.
        #expect(final.options.thinking == nil)
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .tool, .assistant])
        #expect(stored[3].content == ChatViewModel.notRunNote)
        #expect(stored[4].steps.filter { $0.kind != .elapsed } == [.webSearchUnavailable])
    }

    /// R11-2: web search ending leaves Files offered.
    @Test func webSearchEndingLeavesOtherToolsOffered() async throws {
        let files = ToolCall(id: "call-3", name: "search_files", arguments: .object([:]), argumentsJSON: "{}")
        let laterWeb = ToolCall(id: "call-4", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatProgressTests.searchCall, files, laterWeb]),
            .init(content: "Your lease says €1,200; I could not check current rents."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: EndingToolbox(withFiles: true))
        chat.setWebEnabled(true)
        chat.draft = "Compare my lease with current rents"
        chat.send()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        #expect(service.requests[1].options.tools.map(\.name) == ["search_files"])
        #expect(service.requests[1].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == false)
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .tool, .tool, .assistant])
        #expect(stored[3].content == "lease.pdf: rent €1,200")
        #expect(stored[4].content == ChatViewModel.toolNoLongerAvailableNote)
    }

    @Test func theStepsSayWebSearchIsUnavailable() {
        let steps: [ChatStep] = [.webSearchUnavailable, .elapsed(seconds: 12)]
        #expect(ChatStepsSummary.title(steps: steps, hasReasoning: true) == "Web search unavailable · 12 s")
        // After an empty search too (R11-4).
        #expect(ChatStepsSummary.title(steps: [.search("ferry times", results: 0), .webSearchUnavailable,
                                               .elapsed(seconds: 9)], hasReasoning: false)
                == "1 search · web search unavailable · 9 s")
        let text = AnswerProgressText(steps: [.search("ferry times", results: 0), .webSearchUnavailable],
                                      activity: nil)
        #expect(text.done == ["Searched the web: “ferry times”", ChatStep.webSearchUnavailable.detail ?? ""])
        #expect(text.failedLines == [1])
    }
}

@Suite struct WebAnswersV5YearTests {
    /// R10-2: "do not state it" could hold back this year's dates the pages
    /// give; it is the current year that is not stated unless asked.
    @Test func v5DoesNotStateTheCurrentYearUnlessAsked() throws {
        let prompt = try WebAnswersSpec.load().systemPrompt(now: WebToolboxTests.december2026)
        #expect(prompt.contains("It is 2026 now: use it to reason about time and in search queries; "
                                + "do not state the current year unless asked."))
        #expect(!prompt.contains("do not state it unless asked"))
    }
}
