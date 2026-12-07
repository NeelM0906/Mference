import Foundation
import MferenceAppCore
import Testing

/// The model check's held-out run: after many searches every provider
/// refused this Mac (rate limits, a CAPTCHA), each search came back empty,
/// and the model rewrote its query five or six times without the person
/// being told. An extension of the serialized `WebToolboxTests`: the stub
/// transport's table is shared.
extension WebToolboxTests {
    static func blockedReply() -> StubURLProtocol.Reply {
        let body: [String: Any] = [
            "query": "q", "results": [] as [Any],
            "unresponsive_engines": [["brave", "Suspended: too many requests"], ["duckduckgo", "CAPTCHA"],
                                     ["wikidata", "Suspended: access denied"]],
        ]
        return .init(contentType: "application/json", body: try! JSONSerialization.data(withJSONObject: body))
    }

    static var searchRequests: Int {
        StubURLProtocol.requests.filter { $0.path().hasSuffix("/search") }.count
    }

    @Test func blockedProvidersMakeWebSearchUnavailable() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply()])
        let toolbox = try Self.depthToolbox()
        let log = ProgressLog()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]), progress: log.report)

        #expect(outcome.content.contains("Web search is temporarily unavailable"))
        #expect(outcome.content.contains("say plainly that the web could not be checked"))
        #expect(outcome.endsToolUse)
        #expect(outcome.steps == [.webSearchUnavailable])
        #expect(log.all.contains(.finished(.webSearchUnavailable)))
        #expect(Self.searchRequests == 1)

        // A rewrite in the same answer does not ask again.
        let again = await toolbox.run(Self.call("web_search", ["query": "ferry timetable"]))
        #expect(Self.searchRequests == 1)
        #expect(again.content.contains("still unavailable"))
        #expect(again.endsToolUse)
        #expect(again.steps.isEmpty)
    }

    @Test func emptyResultsWithNothingBlockedAreJustNoResults() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.searchReply([])])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(outcome.content.hasPrefix("No results for"))
        #expect(!outcome.endsToolUse)
        #expect(outcome.steps == [.search("ferry times", results: 0)])
    }

    /// Two searches that both found nothing end the searching: a third
    /// rewrite is refused without a request.
    @Test func searchingStopsAfterTwoEmptySearches() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.searchReply([])])
        let toolbox = try Self.depthToolbox()
        let first = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(!first.endsToolUse)
        let second = await toolbox.run(Self.call("web_search", ["query": "ferry timetable"]))
        #expect(second.endsToolUse)
        #expect(second.content.contains("Two searches found nothing"))
        #expect(Self.searchRequests == 2)
        let third = await toolbox.run(Self.call("web_search", ["query": "ferry schedule"]))
        #expect(Self.searchRequests == 2)
        #expect(third.endsToolUse)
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
        #expect(!second.endsToolUse)
        #expect(!third.endsToolUse)
        #expect(Self.searchRequests == 2)
    }

    @Test func searXNGReportsItsBlockedEngines() throws {
        let data = Self.blockedReply().body
        let response = try SearXNGClient.parseResponse(data, limit: 8)
        #expect(response.results.isEmpty)
        #expect(response.unresponsiveEngines.map(\.name) == ["brave", "duckduckgo", "wikidata"])
        #expect(response.unresponsiveEngines.first?.reason == "Suspended: too many requests")
        #expect(response.isBlocked)
        // An answer with results is not blocked, whatever else failed.
        #expect(try !SearXNGClient.parseResponse(Self.searchJSON([("https://a.example/", "A", "")]), limit: 8).isBlocked)
    }
}

/// The chat side: a tool result that ends tool use, and how the steps show.
@MainActor
@Suite struct WebSearchUnavailableChatTests {
    struct EndingToolbox: ChatToolbox, ChatToolboxProvider {
        func systemPrompt(now: Date) -> String? { nil }
        var definitions: [ToolDefinition] {
            [ToolDefinition(name: "web_search", description: "Search", parameters: .object([:]))]
        }
        func run(_ call: ToolCall) async -> ToolOutcome {
            ToolOutcome(content: "Web search is temporarily unavailable.", steps: [.webSearchUnavailable],
                        endsToolUse: true)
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

    @Test func theStepsSayWebSearchIsUnavailable() {
        let steps: [ChatStep] = [.webSearchUnavailable, .elapsed(seconds: 12)]
        #expect(ChatStepsSummary.title(steps: steps, hasReasoning: true) == "Web search unavailable · 12 s")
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
