import Foundation
import MferenceAppCore
import Synchronization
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
        // Round 16 ask 3: a blocked answer still stated today's date.
        #expect(outcome.content.contains("Do not state today's date or the current year unless asked."))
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
        #expect(blocked.content.contains("Do not state today's date or the current year unless asked."))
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
        // A third call in the same round (a call to a tool no toolbox has
        // cannot reach the app: the engine fails that generation).
        let unknown = ToolCall(id: "call-5", name: "web_search", arguments: .object(["query": .string("ferry")]),
                               argumentsJSON: "{\"query\":\"ferry\"}")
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
        #expect(final.options.tools == service.requests[0].options.tools)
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
        // A later call to the tool that ended tool use, in the same round.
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
        // The withdrawn web search stays listed (its calls are answered "Not run").
        #expect(service.requests[1].options.tools == service.requests[0].options.tools)
        // No closing note while Files is offered: the last turn is the tool result as stored.
        // Then the answer-only note.
        #expect(service.requests[1].turns.last?.content
            == ChatViewModel.toolNoLongerAvailableNote + "\n\n" + ChatViewModel.answerOnlyNote)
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

/// Round 16 (the model check after c1cdcda4): Quick did not always say that
/// the web was blocked, and wrote "[1]" with no search behind it.
@MainActor
@Suite struct WebRound16Tests {
    /// Ask 1: the app says so itself when every search was refused and no
    /// page was read, whatever the model writes.
    @Test func theAppSaysWhenTheWebWasNotChecked() {
        let notice = ChatStepsSummary.webUnavailableNotice
        #expect(ChatStepsSummary.webUnavailableNotice(steps: [.webSearchUnavailable, .elapsed(seconds: 4)]) == notice)
        #expect(ChatStepsSummary.webUnavailableNotice(steps: [.search("ferry times", results: 0),
                                                               .webSearchUnavailable]) == notice)
        // Not when something was found or read before the refusal.
        #expect(ChatStepsSummary.webUnavailableNotice(steps: [.search("ferry times", results: 4),
                                                               .webSearchUnavailable]) == nil)
        #expect(ChatStepsSummary.webUnavailableNotice(
            steps: [.readPage(URL(string: "https://one.example/")!, title: "One"), .webSearchUnavailable]) == nil)
        #expect(ChatStepsSummary.webUnavailableNotice(steps: [.search("ferry times", results: 0)]) == nil)
        #expect(notice.contains("not checked against the web"))
    }

    @Test func aBlockedAnswerCarriesTheNotice() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatProgressTests.searchCall]),
            .init(content: "Ferries leave every hour."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: WebSearchUnavailableChatTests.EndingToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Ferry times?"
        chat.send()
        await chat.waitUntilIdle()
        let answer = try #require(chat.messages.last)
        #expect(answer.role == .assistant)
        #expect(answer.webNotice == ChatStepsSummary.webUnavailableNotice)
        // An answer that searched normally carries none.
        #expect(ChatMessageItem(id: UUID(), role: .assistant, content: "x", steps: [.search("q", results: 3)])
                    .webNotice == nil)
    }

    /// Ask 2: source numbers with no source behind them are removed; real
    /// ones, links, code and indexes stay.
    /// Numbers from 100 up are markers only once the chat numbers its
    /// sources across answers (web answers v6 live); before that, "[404]"
    /// in an answer is prose and stays.
    @Test func numbersFrom100CountOnlyWithChatWideNumbering() {
        let live = WebAnswersSpec.currentVersion >= WebAnswersSpec.chatWideVersion
        #expect(CitationMarkers.maxNumber == (live ? 999 : 99))
        #expect(CitationMarkers.removingUnknown("It returned [404] and [7].", valid: [], upTo: 99)
                == "It returned [404] and.")
        #expect(CitationMarkers.removingUnknown("It returned [404] and [7].", valid: [], upTo: 999)
                == "It returned and.")
        #expect(CitationMarkers.removingUnknown("See [99] and [100].", valid: [])
                == (live ? "See and." : "See and [100]."))
    }

    @Test func markersWithoutASourceAreRemoved() {
        #expect(CitationMarkers.removingUnknown("The latest is X [1]. More [3] here.", valid: [])
                == "The latest is X. More here.")
        #expect(CitationMarkers.removingUnknown("Sale ends Sunday [2] and [5].", valid: [2])
                == "Sale ends Sunday [2] and.")
        #expect(CitationMarkers.removingUnknown("[1] First.\nParis ([2]) is big.", valid: [])
                == "First.\nParis is big.")
        // Line endings are kept as written.
        #expect(CitationMarkers.removingUnknown("Line [1].\r\nNext.", valid: []) == "Line.\r\nNext.")
        // A long chat numbers past 99 (once chat-wide numbering is live);
        // four digits stay a year.
        #expect(CitationMarkers.removingUnknown("Old [100] and [999], gone [123].", valid: [100, 999], upTo: 999)
                == "Old [100] and [999], gone.")
        #expect(CitationMarkers.removingUnknown("In [2024] it rose.", valid: []) == "In [2024] it rose.")
        #expect(CitationMarkers.segments("See [120].", valid: [120]) == [.text("See "), .citation(120), .text(".")])
        let kept = "Use a[1] or `b[2]` or [link](https://a.example) [x]."
        #expect(CitationMarkers.removingUnknown(kept, valid: []) == kept)
        let fenced = "Code:\n```\nlet v = [1]\n```\nDone [1]."
        #expect(CitationMarkers.removingUnknown(fenced, valid: []) == "Code:\n```\nlet v = [1]\n```\nDone.")
    }

    /// R16-1: brackets that are not source numbers stay, with or without
    /// sources: intervals, lists, years, signs, other fences, indented code,
    /// reference definitions, CRLF text.
    @Test func bracketedNumbersThatAreNotCitationsStay() {
        for text in ["p is in [0, 1].", "It returns [1, 2, 3].", "Filed in [2024].", "Range [-1, 1].",
                     "[1, 2] and [3, 4]", "~~~\nlet v = [1]\n~~~", "Code:\n    let v = [1]", "\tx = [2]",
                     "[1]: https://a.example", "Paris[1] is a city.", "A list:\r\n```\r\nlet v = [1]\r\n```"] {
            #expect(CitationMarkers.removingUnknown(text, valid: []) == text, "\(text)")
            #expect(CitationMarkers.removingUnknown(text, valid: [1, 2, 3]) == text, "\(text)")
        }
    }

    /// PR review: a code span opened by a run of backticks closes only at a
    /// run of the same length, so "[1]" inside ``…`` is code and stays.
    @Test func codeSpansOfAnyBacktickRunKeepTheirMarkers() {
        for text in ["Use ``[1]`` here.", "Write ``x `y` [1]`` as is.", "A `[1]` span.", "Say ``` `[1]` x"] {
            #expect(CitationMarkers.removingUnknown(text, valid: []) == text, "\(text)")
        }
        // A span ends at its closing run; a marker after it is text.
        #expect(CitationMarkers.removingUnknown("Run `x` [1].", valid: []) == "Run `x`.")
        // An unmatched backtick is plain text, not the start of code.
        #expect(CitationMarkers.removingUnknown("It costs 5` [1].", valid: []) == "It costs 5`.")
        #expect(CitationMarkers.removingUnknown("A ``b` [1].", valid: []) == "A ``b`.")
    }

    @Test func bracketedNumbersDoNotSendTheAnswerBack() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "A probability is in [0, 1].")])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: WebSearchUnavailableChatTests.EndingToolbox())
        chat.setWebEnabled(true)
        chat.draft = "What range does a probability take?"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        #expect(chat.messages.last?.content == "A probability is in [0, 1].")
    }

    /// R16-2: Stop or an error before the second answer writes anything
    /// keeps the first one (without its numbers), not nothing.
    @Test func aStopDuringTheSecondTryKeepsTheFirstAnswer() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "The most recent one is X [1]."),
            .init(content: "Searching", delay: .seconds(5)),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service,
                                                                 tools: WebSearchUnavailableChatTests.EndingToolbox())
        chat.setWebEnabled(true)
        chat.draft = "What is the most recent one?"
        chat.send()
        for _ in 0..<500 where service.requests.count < 2 { try await Task.sleep(for: .milliseconds(10)) }
        try #require(service.requests.count == 2)
        chat.stop()
        await chat.waitUntilIdle()
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant])
        #expect(stored.last?.content == "The most recent one is X.")
    }

    @Test func anErrorDuringTheSecondTryKeepsTheFirstAnswer() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "The most recent one is X [1]."),
            .init(content: "", error: .busy),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service,
                                                                 tools: WebSearchUnavailableChatTests.EndingToolbox())
        chat.setWebEnabled(true)
        chat.draft = "What is the most recent one?"
        chat.send()
        await chat.waitUntilIdle()
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant])
        #expect(stored.last?.content == "The most recent one is X.")
    }

    /// Ask 2: with web search offered, an answer that cites sources without
    /// having searched is sent back once to search first.
    @Test func citingWithoutSearchingAsksForASearchOnce() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "The most recent one is X [1]."),
            .init(content: "The most recent one I know of is X [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service,
                                                                 tools: WebSearchUnavailableChatTests.EndingToolbox())
        chat.setWebEnabled(true)
        chat.draft = "What is the most recent one?"
        chat.send()
        await chat.waitUntilIdle()

        try #require(service.requests.count == 2)
        let retry = service.requests[1]
        #expect(retry.options.tools.map(\.name) == ["web_search"])
        #expect(retry.turns.last?.content?.hasSuffix(ChatViewModel.searchBeforeCitingNote) == true)
        // The second answer is kept, without the number that has no source.
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant])
        #expect(stored[1].content == "The most recent one I know of is X.")
        #expect(chat.messages.last?.content == "The most recent one I know of is X.")
    }

    /// Not when the web was blocked meanwhile: there is nothing to call.
    @Test(arguments: [WebAccess.open, .offline, .offInSettings])
    func citingWithTheWebBlockedAsksForNoSearch(access: WebAccess) async throws {
        /// A web whose Settings change as the model writes.
        final class SwitchedWeb: ChatToolboxProvider {
            let access = Mutex(WebAccess.open)
            func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { WebSearchUnavailableChatTests.EndingToolbox() }
            func webUsageChanged(enabled: Bool) {}
            var needsWebConsent: Bool { access.withLock { $0 == .offInSettings } }
            var webUnavailableReason: String? { access.withLock { $0 == .offline ? "Offline mode is on" : nil } }
            func grantWebConsent() {}
        }
        let web = SwitchedWeb()
        let service = ScriptedEngineService(chooser: { _, _ in
            web.access.withLock { $0 = access }
            return .init(content: "The most recent one is X [1].")
        })
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: web)
        chat.setWebEnabled(true)
        chat.draft = "What is the most recent one?"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == (access == .open ? 2 : 1))
        let told = service.requests.contains { $0.turns.last?.content?.contains(ChatViewModel.searchBeforeCitingNote) == true }
        #expect(told == (access == .open))
        #expect(chat.messages.last?.content == "The most recent one is X.")
    }

    @Test func anAnswerWithoutMarkersIsNotSentBack() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Hello there.")])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: WebSearchUnavailableChatTests.EndingToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Hi"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        #expect(chat.messages.last?.content == "Hello there.")
    }

    /// Without tools in the answer, brackets are the model's own text.
    @Test func withoutToolsMarkersAreLeftAlone() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "See note [1].")])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Hi"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        #expect(chat.messages.last?.content == "See note [1].")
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

/// PR #301 review: Web turned off (Settings or offline mode) after a search
/// returned stops the automatic page reads, and an empty search whose engine
/// list could not be read is not "the web had nothing on it". An extension
/// of the serialized `WebToolboxTests`: the stub transport's table is shared.
extension WebToolboxTests {
    /// Allows the first `allowed` permission checks, then says Web is off.
    final class TurnsOff: Sendable {
        private let checks = Mutex(0)
        let allowed: Int
        init(after allowed: Int) { self.allowed = allowed }
        func isAllowed() -> Bool { checks.withLock { $0 += 1; return $0 <= allowed } }
    }

    static func toolbox(isAllowed: @escaping @Sendable () async -> Bool) throws -> WebToolbox {
        let http = WebHTTP(allowlist: WebAllowlist(), protocolClasses: [StubURLProtocol.self],
                           resolver: FakeDNS().resolver, requiresConnectedAddress: false)
        return WebToolbox(spec: try WebAnswersSpec.load(), http: http, searchBase: { base }, isAllowed: isAllowed,
                          now: { december2026 }, readDeadline: .seconds(10))
    }

    static var pageRequests: [URL] {
        StubURLProtocol.requests.filter { $0.host() != base.host() }
    }

    @Test func webTurnedOffAfterTheSearchReadsNoPages() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "snippet one"),
                                              ("https://two.example/b", "Two", "snippet two")]),
            "https://one.example/a": Self.page("One", "Ferries leave hourly."),
            "https://two.example/b": Self.page("Two", "Ferries leave hourly."),
        ])
        let web = TurnsOff(after: 1)
        let toolbox = try Self.toolbox { web.isAllowed() }
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(Self.pageRequests.isEmpty, "\(Self.pageRequests)")
        #expect(outcome.content.contains("Results for"))
        #expect(outcome.content.contains("Web search was turned off before the pages were read"))
        #expect(!outcome.steps.contains { $0.kind == .readPage })
    }

    /// Reads already under way when Web is turned off are not used.
    @Test func pagesArrivingAfterWebIsTurnedOffAreNotUsed() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "s"),
                                              ("https://two.example/b", "Two", "s"),
                                              ("https://three.example/c", "Three", "s")]),
            "https://one.example/a": Self.page("One", "Ferries leave hourly."),
            "https://two.example/b": Self.page("Two", "Ferries leave hourly."),
            "https://three.example/c": Self.page("Three", "Ferries leave hourly."),
        ])
        // Checks: the call and before the reads (on), then off.
        let web = TurnsOff(after: 2)
        let toolbox = try Self.toolbox { web.isAllowed() }
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(!outcome.steps.contains { $0.kind == .readPage })
        #expect(!outcome.content.contains("Ferries leave hourly"))
        #expect(outcome.content.contains("Web search was turned off while the pages were read; answer from the "
            + "snippets above."))
    }

    /// Pages read before Web was turned off are kept; a page that arrives
    /// after it is not used, and no replacement starts.
    @Test func webTurnedOffWhileReadingKeepsThePagesReadBefore() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "s"),
                                              ("https://two.example/b", "Two", "s"),
                                              ("https://three.example/c", "Three", "s"),
                                              ("https://four.example/d", "Four", "s")]),
            "https://one.example/a": Self.page("One", "Ferries leave hourly."),
            "https://two.example/b": .init(status: 404, delay: 2),
            "https://three.example/c": .init(status: 404, delay: 2),
            "https://four.example/d": Self.page("Four", "Ferries leave hourly."),
        ])
        // Checks: the call, before the reads, page one (on), then off.
        let web = TurnsOff(after: 3)
        let toolbox = try Self.toolbox { web.isAllowed() }
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(outcome.steps.filter { $0.kind == .readPage }.map(\.url) == [URL(string: "https://one.example/a")])
        #expect(!Self.pageRequests.contains { $0.host() == "four.example" })
        #expect(outcome.content.contains("Web search was turned off while the pages were read; answer from the "
            + "snippets and excerpts above."))
    }

    @Test func webTurnedOffWhileReadingStartsNoFurtherPages() async throws {
        // Three reads start at once; each fails, and with Web still on the
        // fourth result would be tried in their place.
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "s"),
                                              ("https://two.example/b", "Two", "s"),
                                              ("https://three.example/c", "Three", "s"),
                                              ("https://four.example/d", "Four", "s")]),
            "https://four.example/d": Self.page("Four", "Ferries leave hourly."),
        ])
        let web = TurnsOff(after: 2)
        let toolbox = try Self.toolbox { web.isAllowed() }
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        // A read cancelled before its request is sent makes none, so only
        // the bound and the replacement are certain.
        #expect(Self.pageRequests.count <= WebToolbox.autoReadPages, "\(Self.pageRequests)")
        #expect(!Self.pageRequests.contains { $0.host() == "four.example" })
        #expect(outcome.content.contains("Web search was turned off while the pages were read"))

        // With Web on throughout, the fourth result is read in their place.
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "s"),
                                              ("https://two.example/b", "Two", "s"),
                                              ("https://three.example/c", "Three", "s"),
                                              ("https://four.example/d", "Four", "s")]),
            "https://four.example/d": Self.page("Four", "Ferries leave hourly."),
        ])
        let open = try Self.toolbox { true }
        _ = await open.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(Self.pageRequests.count == WebToolbox.autoReadPages + 1)
    }

    /// With Web on throughout, rechecking the setting changes nothing: the
    /// same pages are read and the result text is the same as with no check.
    @Test func webOnThroughoutReadsTheSamePagesAndSaysTheSame() async throws {
        let replies: [String: StubURLProtocol.Reply] = [
            Self.searchKey: Self.searchReply([("https://one.example/a", "One", "snippet one"),
                                              ("https://two.example/b", "Two", "snippet two"),
                                              ("https://three.example/c", "Three", "snippet three"),
                                              ("https://four.example/d", "Four", "snippet four")]),
            "https://one.example/a": Self.page("One", "Ferries leave hourly from the north pier."),
            "https://three.example/c": Self.page("Three", "The first ferry leaves at six."),
            "https://four.example/d": Self.page("Four", "Ferries run until midnight."),
        ]
        StubURLProtocol.reset(replies)
        let unchecked = await (try Self.depthToolbox()).run(Self.call("web_search", ["query": "ferry times"]))
        let uncheckedPages = Set(Self.pageRequests)
        StubURLProtocol.reset(replies)
        let web = TurnsOff(after: .max)
        let checked = await (try Self.toolbox { web.isAllowed() }).run(Self.call("web_search", ["query": "ferry times"]))
        #expect(Set(Self.pageRequests) == uncheckedPages)
        #expect(uncheckedPages.count == 4)
        // The content boundary carries a fresh random code on each call.
        func fixed(_ text: String) -> String {
            text.replacing(/WEB CONTENT [0-9a-f]{8}>>>/, with: "WEB CONTENT x>>>")
        }
        #expect(fixed(checked.content) == fixed(unchecked.content))
        #expect(checked.steps == unchecked.steps)
        #expect(checked.citations == unchecked.citations)
        #expect(!checked.content.contains("turned off"))
        #expect(checked.steps.filter { $0.kind == .readPage }.count == WebToolbox.autoReadPages)
    }

    /// Empty with engines failing and SearXNG's engine list unreadable: the
    /// web may not have been checked, so the cap does not say it had nothing.
    @Test func anUnreadableEngineListIsNotNothingOnTheWeb() async throws {
        StubURLProtocol.reset([Self.searchKey: Self.blockedReply([["brave", "timeout"], ["duckduckgo", "CAPTCHA"]])])
        let toolbox = try Self.depthToolbox()
        let first = await toolbox.run(Self.call("web_search", ["query": "ferry times"]))
        #expect(first.content.hasPrefix("No results for"))
        #expect(first.content.contains("may not have been checked"))
        #expect(first.withdrawnTools.isEmpty)
        let second = await toolbox.run(Self.call("web_search", ["query": "ferry timetable"]))
        #expect(second.withdrawnTools == Self.webTools)
        #expect(second.content.contains("say plainly that the web could not be checked"))
        #expect(!second.content.contains("had nothing on it"))
    }
}
