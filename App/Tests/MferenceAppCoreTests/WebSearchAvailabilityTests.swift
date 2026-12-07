import Foundation
import MferenceAppCore
import Testing

/// The model check's held-out run: after many searches every provider
/// refused this Mac (rate limits, a CAPTCHA), each search came back empty,
/// and the model rewrote its query five or six times without the person
/// being told. An extension of the serialized `WebToolboxTests`: the stub
/// transport's table is shared.
extension WebToolboxTests {
    /// As the held-out run saw it: every web engine refused (Wikipedia
    /// answered with nothing; the currency and dictionary engines did not run).
    static func blockedReply(_ engines: [[String]] = [["brave", "Suspended: too many requests"],
                                                        ["duckduckgo", "Suspended: CAPTCHA"],
                                                        ["google cse", "Suspended: too many requests"],
                                                        ["wikidata", "Suspended: access denied"]],
                             results: [[String: String]] = []) -> StubURLProtocol.Reply {
        let body: [String: Any] = ["query": "q", "results": results, "unresponsive_engines": engines]
        return .init(contentType: "application/json", body: try! JSONSerialization.data(withJSONObject: body))
    }

    /// SearXNG's `/config` in the shape of the bundled defaults (R12-1):
    /// "general" also holds Wikipedia, Wikidata and currency and dictionary
    /// engines that run only for matching queries; the engines that search
    /// the web are the enabled ones in both "general" and "web".
    static func configReply(web: [String] = ["brave", "duckduckgo", "google cse"]) -> StubURLProtocol.Reply {
        var engines: [[String: Any]] = web.map { ["name": $0, "categories": ["general", "web"], "enabled": true] }
        engines += [["name": "wikipedia", "categories": ["general"], "enabled": true],
                    ["name": "wikidata", "categories": ["general"], "enabled": true],
                    ["name": "currency", "categories": ["currency", "general"], "enabled": true],
                    ["name": "dictzone", "categories": ["general", "translate"], "enabled": true],
                    ["name": "mymemory translated", "categories": ["general", "translate"], "enabled": true],
                    ["name": "bing", "categories": ["general", "web"], "enabled": false],
                    ["name": "brave.images", "categories": ["images", "web"], "enabled": true]]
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
        // R14-2: Files may still be offered beside the web.
        #expect(outcome.content.contains("use your other tools if you have any"))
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
        #expect(second.content.contains("say that the web had nothing on it"))
        #expect(second.content.contains("use your other tools if you have any"))
        #expect(Self.searchRequests == 2)
        let third = await toolbox.run(Self.call("web_search", ["query": "ferry schedule"]))
        #expect(Self.searchRequests == 2)
        #expect(third.withdrawnTools == Self.webTools)
        #expect(third.steps.isEmpty)
    }

    /// R14-1: empty because every web engine failed (a timeout, a challenge
    /// page, refusals mixed with errors) is not "the web had nothing on it".
    @Test func emptyBecauseTheProvidersFailedIsNotNothingOnTheWeb() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply([["brave", "too many requests"],
                                                                   ["duckduckgo", "CAPTCHA"],
                                                                   ["google cse", "timeout"]]),
                               Self.configKey: Self.configReply()])
        let toolbox = try Self.depthToolbox()
        let first = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(first.content.hasPrefix("No results for"))
        #expect(first.content.contains("the search providers did not answer"))
        #expect(first.steps == [.search("ferry times", results: 0)])
        let second = await toolbox.run(Self.call("web_search", ["query": "ferry timetable"]))
        #expect(second.withdrawnTools == Self.webTools)
        #expect(second.content.contains("say plainly that the web could not be checked"))
        #expect(!second.content.contains("had nothing on it"))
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

    /// R11-1, R12-2: one refusing engine among healthy ones, timeouts, or
    /// network errors are an empty search, not "rate-limiting this Mac",
    /// also while SearXNG holds an engine back after one ("Suspended: timeout").
    @Test func onlyEveryWebEngineRefusingIsABlock() async throws {
        for engines in [[["duckduckgo", "Suspended: CAPTCHA"]],
                        [["brave", "Suspended: CAPTCHA"], ["duckduckgo", "Suspended: CAPTCHA"]],
                        [["brave", "timeout"], ["duckduckgo", "timeout"], ["google cse", "timeout"]],
                        [["brave", "Suspended: timeout"], ["duckduckgo", "Suspended: HTTP connection error"],
                         ["google cse", "Suspended: network error"]],
                        [["brave", "HTTP error"], ["duckduckgo", "Suspended: CAPTCHA"], ["google cse", "HTTP error"]]] {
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

    /// The search that meets a refusal reports it without "Suspended: ";
    /// later ones, while SearXNG holds the engine back, with it.
    @Test func aRefusalIsABlockWithOrWithoutSuspended() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply([["brave", "too many requests"],
                                                                   ["duckduckgo", "CAPTCHA"],
                                                                   ["google cse", "Suspended: access denied"]]),
                               Self.configKey: Self.configReply()])
        let outcome = try await Self.depthToolbox().run(Self.call("web_search", ["query": "ferry times"]))
        #expect(outcome.steps == [.webSearchUnavailable])
    }

    @Test func searXNGReportsItsEnginesAndTheirState() throws {
        let response = try SearXNGClient.parseResponse(Self.blockedReply().body, limit: 8)
        #expect(response.results.isEmpty)
        #expect(response.unresponsiveEngines.map(\.name) == ["brave", "duckduckgo", "google cse", "wikidata"])
        #expect(response.unresponsiveEngines.first?.reason == "Suspended: too many requests")
        #expect(response.refusingEngines == ["brave", "duckduckgo", "google cse", "wikidata"])
        #expect(response.isBlocked(webEngines: ["brave", "duckduckgo", "google cse"]))
        #expect(!response.isBlocked(webEngines: ["brave", "duckduckgo", "google cse", "mojeek"]))
        #expect(!response.isBlocked(webEngines: []))
        // Results with every engine refusing but one: not blocked.
        let partial = try SearXNGClient.parseResponse(
            Self.blockedReply(results: [["url": "https://a.example/", "title": "A", "content": ""]]).body, limit: 8)
        #expect(partial.results.count == 1)
        #expect(!partial.isBlocked(webEngines: ["brave", "duckduckgo", "google cse"]))
        // A held-back timeout is not a refusal.
        let held = try SearXNGClient.parseResponse(
            Self.blockedReply([["brave", "Suspended: timeout"], ["duckduckgo", "CAPTCHA"]]).body, limit: 8)
        #expect(held.refusingEngines == ["duckduckgo"])
        let web = try SearXNGClient.parseWebEngines(Self.configReply().body)
        #expect(web == ["brave", "duckduckgo", "google cse"])
    }

    /// R12-3: refused after earlier searches found pages, the model answers
    /// from those pages (open_page still reads them), not from memory.
    @Test func aBlockAfterResultsKeepsWhatWasRead() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "snippet")]),
            "https://one.example/a": Self.page("One", "Ferries leave hourly."),
        ])
        let toolbox = try Self.depthToolbox()
        _ = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply(), Self.configKey: Self.configReply()])
        let blocked = await toolbox.run(Self.call("web_search", ["query": "ferry fares"]))
        #expect(blocked.steps == [.webSearchUnavailable])
        #expect(blocked.withdrawnTools == ["web_search"])
        #expect(blocked.content.contains("from the results and pages above"))
        #expect(!blocked.content.contains("Answer from what you know"))
        let again = await toolbox.run(Self.call("web_search", ["query": "ferry prices"]))
        #expect(again.withdrawnTools == ["web_search"])
        #expect(again.content.contains("from the results and pages above"))
    }

    /// R12-5: Answer now while the engine list is read is a stop, not an
    /// empty search.
    @Test func aCancelWhileReadingTheEngineListIsAStop() async throws {
        var slowConfig = Self.configReply()
        slowConfig.hangs = true
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply(), Self.configKey: slowConfig])
        let toolbox = try Self.depthToolbox()
        let task = Task { await toolbox.run(Self.call("web_search", ["query": "ferry times"])) }
        for _ in 0..<200 where !StubURLProtocol.requests.contains(where: { $0.path().hasSuffix("/config") }) {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(StubURLProtocol.requests.contains { $0.path().hasSuffix("/config") })
        task.cancel()
        let outcome = await task.value
        #expect(outcome.content.contains("Stopped"))
        #expect(outcome.steps.isEmpty)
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
        let unknown = ToolCall(id: "call-5", name: "lookup", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatProgressTests.searchCall, second, unknown]),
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
        // R12-4, R13-1: the note carries the result that ended tool use (the
        // last turn is a later call's "Not run"), not "from the tool results
        // above", which would contradict it.
        #expect(final.turns.last?.content?.hasSuffix(
            ChatViewModel.toolsEndedNote(after: "Web search is temporarily unavailable.")) == true)
        #expect(final.turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == false)
        // Not the person's Answer now: no short note, the model's own thinking.
        #expect(final.options.thinking == nil)
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .tool, .tool, .assistant])
        #expect(stored[3].content == ChatViewModel.toolNoLongerAvailableNote)
        // Any call after tool use ended, not only a withdrawn tool's.
        #expect(stored[4].content == ChatViewModel.toolNoLongerAvailableNote)
        #expect(stored[5].steps.filter { $0.kind != .elapsed } == [.webSearchUnavailable])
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
        // No closing note while Files is offered: the last turn is the tool result as stored.
        #expect(service.requests[1].turns.last?.content == ChatViewModel.toolNoLongerAvailableNote)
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
        // R12-7: beside a file search too.
        #expect(ChatStepsSummary.title(steps: [.webSearchUnavailable, .searchFiles("lease", results: 1)],
                                       hasReasoning: false) == "Searched your files · web search unavailable")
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
