import Foundation
import MferenceAppCore
import MferenceEngine
import Synchronization
import Testing

/// A web toolbox that reports a search, then a page being read, and waits
/// at `gate` before finishing the read.
struct ProgressToolbox: ChatToolbox, ChatToolboxProvider {
    let reading: FakeEngineLatch
    let gate: FakeEngineLatch
    static let page = URL(string: "https://kayak.example/flights")!

    func systemPrompt(now: Date) -> String? { "Use the tools." }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome { await run(call, progress: { _ in }) }

    func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        progress(.started(.searching("cheapest flights lisbon")))
        progress(.finished(.search("cheapest flights lisbon", results: 5)))
        progress(.started(.reading([Self.page])))
        reading.open()
        try? await gate.wait()
        progress(.finished(.readPage(Self.page, title: "Flights")))
        return ToolOutcome(content: "[1] Flights from €148",
                           steps: [.search("cheapest flights lisbon", results: 5), .readPage(Self.page, title: "Flights")],
                           citations: [ChatCitation(number: 1, url: Self.page, title: "Flights", isRead: true)])
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

/// A tool that searches, then reads until it is cancelled, and returns what
/// it had by then (as `WebToolbox` does).
struct CancellableToolbox: ChatToolbox, ChatToolboxProvider {
    let started: FakeEngineLatch

    func systemPrompt(now: Date) -> String? { "Use the tools." }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome { await run(call, progress: { _ in }) }

    func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        progress(.finished(.search("partial", results: 3)))
        progress(.started(.reading([URL(string: "https://slow.example/")!])))
        started.open()
        try? await Task.sleep(for: .seconds(30))
        return ToolOutcome(content: "partial results", steps: [.search("partial", results: 3)])
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

/// A clock tests move by hand.
final class ToolClock: Sendable {
    private let date: Mutex<Date>
    init(_ date: Date) { self.date = Mutex(date) }
    var now: Date { date.withLock { $0 } }
    func advance(_ seconds: TimeInterval) { date.withLock { $0 = $0.addingTimeInterval(seconds) } }
}

/// A toolbox whose call moves the chat's clock forward.
struct SlowClockToolbox: ChatToolbox, ChatToolboxProvider {
    let clock: ToolClock
    let advance: TimeInterval

    func systemPrompt(now: Date) -> String? { nil }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome {
        clock.advance(advance)
        return await StubToolbox().run(call)
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

/// Review issue #7: long tool loops show their steps, can be cut short with
/// Answer now, stop at a time budget, and a stop before any text says so.
@MainActor
@Suite struct ChatProgressTests {
    static let searchCall = ToolCall(id: "call-1", name: "web_search",
                                     arguments: .object(["query": .string("q")]), argumentsJSON: #"{"query":"q"}"#)

    /// Polls `condition` on the main actor (progress arrives asynchronously).
    static func eventually(_ condition: @MainActor () -> Bool) async throws {
        for _ in 0..<400 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        Issue.record("condition never became true")
    }

    @Test func stepsShowWhileToolsRun() async throws {
        let reading = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "TAP is cheapest [1]."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: ProgressToolbox(reading: reading, gate: gate))
        chat.setWebEnabled(true)
        chat.draft = "Cheapest flights to Lisbon?"
        chat.send()
        try await reading.wait()
        try await Self.eventually { chat.answerProgress?.activity == .reading([ProgressToolbox.page]) }

        let progress = try #require(chat.answerProgress)
        #expect(progress.canAnswerNow)
        #expect(chat.visibleStreaming?.steps == [.search("cheapest flights lisbon", results: 5)])
        let text = AnswerProgressText(steps: chat.visibleStreaming?.steps ?? [], activity: progress.activity)
        #expect(text.done == ["Searched the web: “cheapest flights lisbon”"])
        #expect(text.active == "Reading kayak.example")

        gate.open()
        await chat.waitUntilIdle()
        #expect(chat.answerProgress == nil)
        let answer = try #require(chat.messages.last)
        #expect(answer.content == "TAP is cheapest [1].")
        #expect(answer.steps.filter { $0.kind != .elapsed }
                == [.search("cheapest flights lisbon", results: 5), .readPage(ProgressToolbox.page, title: "Flights")])
    }

    @Test func answerNowDuringAToolCallWritesFromWhatWasGathered() async throws {
        let started = FakeEngineLatch()
        let second = ToolCall(id: "call-2", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall, second]),
            .init(content: "From what it found."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: CancellableToolbox(started: started))
        chat.setWebEnabled(true)
        chat.draft = "Search twice"
        chat.send()
        try await started.wait()
        chat.stopToolsAndAnswer()
        await chat.waitUntilIdle()

        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .tool, .assistant])
        #expect(stored[2].content == "partial results")
        #expect(stored[3].toolCallID == "call-2")
        #expect(stored[3].content.hasPrefix("Not run"))
        #expect(stored[4].content == "From what it found.")
        #expect(stored[4].finish == .stop)
        #expect(stored[4].steps.contains(.search("partial", results: 3)))
        #expect(service.requests.count == 2)
        let final = service.requests[1]
        #expect(final.options.tools.isEmpty)
        #expect(final.turns.last?.content?.hasSuffix(
            ChatViewModel.toolsWithdrawnNote + " " + ChatViewModel.shortAnswerNote) == true)
        // The system turn is the same every round (prompt-prefix reuse).
        #expect(final.turns.first == service.requests[0].turns.first)
        #expect(chat.errorMessage == nil)
    }

    @Test func answerNowWhileTheModelDecidesRestartsWithoutTools() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: String(repeating: "Maybe I should search. ", count: 20),
                  toolCalls: [Self.searchCall], chunk: 4, delay: .milliseconds(10)),
            .init(content: "Answered from memory."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Question"
        chat.send()
        try await Self.eventually { !(chat.visibleStreaming?.reasoning ?? "").isEmpty }
        #expect(chat.answerProgress?.canAnswerNow == true)
        chat.stopToolsAndAnswer()
        #expect(chat.answerProgress?.canAnswerNow == false)
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        #expect(service.requests[1].options.tools.isEmpty)
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant])
        #expect(stored[1].content == "Answered from memory.")
        #expect(chat.errorMessage == nil)
    }

    @Test func answerNowIsOfferedOnlyWhileToolsAre() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "No tools here.", chunk: 1, delay: .milliseconds(5))])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Hello"
        chat.send()
        #expect(chat.answerProgress == nil)
        chat.stopToolsAndAnswer()
        await chat.waitUntilIdle()
        #expect(chat.messages.last?.content == "No tools here.")
    }

    @Test func theTimeBudgetEndsToolWorkAndTheModelAnswers() async throws {
        let started = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "Within budget."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: CancellableToolbox(started: started))
        // Long enough for the call to start on a loaded machine; the tool
        // itself would run 30 s.
        chat.toolTimeBudget = .seconds(2)
        chat.setWebEnabled(true)
        chat.draft = "Slow search"
        let clock = ContinuousClock()
        let sent = clock.now
        chat.send()
        try await started.wait()
        await chat.waitUntilIdle()
        #expect(clock.now - sent < .seconds(20))

        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored[2].content == "partial results")
        #expect(stored[3].content == "Within budget.")
        #expect(service.requests[1].options.tools.isEmpty)
        #expect(service.requests[1].turns.last?.content?.hasSuffix(ChatViewModel.toolsWithdrawnNote) == true)
        #expect(service.requests[1].turns.first == service.requests[0].turns.first)
        // Only the person's Answer now asks for a short, unthought answer.
        #expect(service.requests[1].options.thinking == nil)
        #expect(service.requests[1].turns.last?.content?.contains(ChatViewModel.shortAnswerNote) == false)
    }

    /// Round 2: after Answer now the reply is short and fast, so the model
    /// does not think first and is asked for a brief answer.
    @Test func answerNowAsksForAShortAnswerWithoutThinking() async throws {
        let started = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "Briefly, from what it found."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: CancellableToolbox(started: started))
        chat.setWebEnabled(true)
        chat.draft = "Search"
        chat.send()
        try await started.wait()
        chat.stopToolsAndAnswer()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        #expect(service.requests[0].model.supportsThinking)
        #expect(service.requests[0].options.thinking == nil)
        let final = service.requests[1]
        #expect(final.options.thinking == false)
        let last = try #require(final.turns.last?.content)
        #expect(last.contains(ChatViewModel.toolsWithdrawnNote))
        #expect(last.hasSuffix(ChatViewModel.shortAnswerNote))
        #expect(final.turns.first == service.requests[0].turns.first)
    }

    @Test func theBudgetCountsTimeAcrossRounds() async throws {
        let clock = ToolClock(Date(timeIntervalSince1970: 0))
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "Done."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(
            service, tools: SlowClockToolbox(clock: clock, advance: 61))
        chat.now = { clock.now }
        chat.setWebEnabled(true)
        chat.draft = "Search"
        chat.send()
        await chat.waitUntilIdle()

        // 61 s of tool work used the 60 s budget: the next round has no tools.
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored[3].content == "Done.")
        #expect(service.requests.count == 2)
        #expect(service.requests[1].options.tools.isEmpty)
    }

    @Test func aStopBeforeAnyTextOffersToAnswerFromWhatItRead() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "Late answer.", reasoning: "Thinking it over for a long while.", chunk: 2,
                  delay: .milliseconds(100)),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Is the Oakline Duo on sale?"
        chat.send()
        try await Self.eventually { service.requests.count == 2 }
        chat.stop()
        await chat.waitUntilIdle()

        let stopped = try #require(chat.messages.last)
        #expect(stopped.isStoppedBeforeAnswering)
        #expect(chat.canAnswerFromGathered)
        #expect(ChatStepsSummary.stoppedDetail(steps: stopped.steps)
                == "It searched once, then you stopped it. Nothing was written yet.")

        service.enqueue(.init(content: "Yes, it is $499 [1]."))
        chat.answerFromGathered()
        await chat.waitUntilIdle()

        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored[3].content == "Yes, it is $499 [1].")
        #expect(stored[3].citations.map(\.number) == [1])
        #expect(stored[3].steps.contains(.search("oakline duo sale", results: 3)))
        let final = try #require(service.requests.last)
        #expect(final.options.tools.isEmpty)
        #expect(final.turns.contains { $0.role == .tool })
        // Answer from what it read is quick too.
        #expect(final.options.thinking == false)
        #expect(final.turns.last?.content?.hasSuffix(ChatViewModel.shortAnswerNote) == true)
        #expect(!chat.canAnswerFromGathered)
        #expect(chat.messages.count == 2)
    }

    /// R9-1: Answer from what it read stays short and unthought when Web
    /// was turned off after the stop (no toolbox is built for the answer).
    @Test func answerFromWhatItReadIsShortWithWebTurnedOff() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "Late answer.", reasoning: "Thinking it over for a long while.", chunk: 2,
                  delay: .milliseconds(100)),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Is the Oakline Duo on sale?"
        chat.send()
        try await Self.eventually { service.requests.count == 2 }
        chat.stop()
        await chat.waitUntilIdle()
        #expect(chat.canAnswerFromGathered)

        chat.setWebEnabled(false)
        service.enqueue(.init(content: "From what it read."))
        chat.answerFromGathered()
        await chat.waitUntilIdle()

        let final = try #require(service.requests.last)
        #expect(final.options.tools.isEmpty)
        #expect(final.options.thinking == false)
        #expect(final.turns.last?.content?.hasSuffix(
            ChatViewModel.toolsWithdrawnNote + " " + ChatViewModel.shortAnswerNote) == true)
    }

    @Test func aStopWithTextIsNotAStoppedBeforeAnswering() {
        let item = ChatMessageItem(role: .assistant, content: "Partial", steps: [.search("q", results: 1)],
                                   finish: .cancelled)
        #expect(!item.isStoppedBeforeAnswering)
        let empty = ChatMessageItem(role: .assistant, content: "", steps: [.search("q", results: 1)], finish: .cancelled)
        #expect(empty.isStoppedBeforeAnswering)
        let noSteps = ChatMessageItem(role: .assistant, content: "", reasoning: "hm", finish: .cancelled)
        #expect(!noSteps.isStoppedBeforeAnswering)
    }

    @Test func toolAnswersRecordHowLongTheyTook() async throws {
        let clock = ToolClock(Date(timeIntervalSince1970: 0))
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "On sale [1]."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: SlowClockToolbox(clock: clock, advance: 72))
        chat.toolTimeBudget = .seconds(600)
        chat.now = { clock.now }
        chat.setWebEnabled(true)
        chat.draft = "Sale?"
        chat.send()
        await chat.waitUntilIdle()
        let answer = try #require(chat.messages.last)
        #expect(answer.steps.last == .elapsed(seconds: 72))
        #expect(answer.stepsTitle == "1 search · 1 min 12 s")
    }

    @Test func readPagesAreKeptAsSourcesEvenWhenUncited() async throws {
        let reading = FakeEngineLatch()
        let gate = FakeEngineLatch()
        gate.open()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "TAP is cheapest."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: ProgressToolbox(reading: reading, gate: gate))
        chat.setWebEnabled(true)
        chat.draft = "Flights?"
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.messages.last?.citations.map(\.number) == [1])
        #expect(chat.messages.last?.citations.first?.isRead == true)
    }

    @Test func summaryLineCountsSearchesPagesAndTime() {
        let page = { (host: String) in ChatStep.readPage(URL(string: "https://\(host)/")!, title: nil) }
        #expect(ChatStepsSummary.title(steps: [.search("a", results: 3), .search("b", results: 2),
                                               page("a.example"), page("b.example"), page("c.example"),
                                               .elapsed(seconds: 72)], hasReasoning: false)
                == "2 searches · read 3 pages · 1 min 12 s")
        #expect(ChatStepsSummary.title(steps: [.search("a", results: 3), page("a.example"), .elapsed(seconds: 38)],
                                       hasReasoning: false) == "1 search · read 1 page · 38 s")
        #expect(ChatStepsSummary.title(steps: [.search("a", results: 3), .elapsed(seconds: 0)], hasReasoning: false)
                == "1 search")
        #expect(ChatStepsSummary.title(steps: [.searchFiles("tax", results: 2), .elapsed(seconds: 5)],
                                       hasReasoning: false) == "Searched your files · 5 s")
        #expect(ChatStepsSummary.title(steps: [.search("a", results: 1), .searchFiles("tax", results: 2)],
                                       hasReasoning: false) == "1 search · your files")
        #expect(ChatStepsSummary.title(steps: [.elapsed(seconds: 3)], hasReasoning: true) == "Reasoning")

        #expect(ChatStepsSummary.stoppedDetail(steps: [.search("a", results: 1), .search("b", results: 1),
                                                       page("a.example"), page("b.example")])
                == "It searched twice and read 2 pages, then you stopped it. Nothing was written yet.")
        #expect(ChatStepsSummary.stoppedDetail(steps: [.search("a", results: 1), page("a.example")])
                == "It searched once and read 1 page, then you stopped it. Nothing was written yet.")
        #expect(ChatStepsSummary.stoppedDetail(steps: [.searchFiles("tax", results: 2)])
                == "It searched your files, then you stopped it. Nothing was written yet.")
        #expect(ChatStepsSummary.skimmedNote(steps: [.search("a", results: 8), page("a.example"), page("b.example")])
                == "6 more results were skimmed from their snippets only")
    }

    @Test func progressTextGroupsReadsAndExplainsAnswerNow() {
        let page = { (host: String) in ChatStep.readPage(URL(string: "https://\(host)/x")!, title: nil) }
        let text = AnswerProgressText(steps: [.search("cheapest flights", results: 8), page("kayak.example"),
                                              page("skyscanner.example"),
                                              ChatStep(kind: .failed, detail: "The page did not load.")],
                                      activity: .reading([URL(string: "https://tap.example/bags")!,
                                                          URL(string: "https://ryanair.example/")!]))
        #expect(text.done == ["Searched the web: “cheapest flights”", "Read kayak.example · skyscanner.example",
                              "The page did not load."])
        #expect(text.active == "Reading tap.example · ryanair.example")
        #expect(text.answerNowNote == "Answer now stops searching and writes from the 2 pages it has read.")

        let thinking = AnswerProgressText(steps: [], activity: nil)
        #expect(thinking.done.isEmpty)
        #expect(thinking.active == "Thinking…")
        #expect(thinking.answerNowNote == "Answer now skips the search and answers from what the model knows.")

        let searched = AnswerProgressText(steps: [.search("q", results: 3)], activity: .searching("next query"))
        #expect(searched.active == "Searching the web: “next query”")
        #expect(searched.answerNowNote == "Answer now stops searching and writes from what it has found.")
        #expect(AnswerProgressText(steps: [], activity: .searchingFiles("tax")).active == "Searching your files: “tax”")
    }
}

/// Pre-PR review round 1.
extension ChatProgressTests {
    /// R1-1: the budget is for tool work. A slow first round (prefill and
    /// reasoning) must not use it up before the first search runs.
    @Test func aSlowFirstRoundStillRunsTheSearch() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: String(repeating: "Mulling it over. ", count: 2), toolCalls: [Self.searchCall],
                  chunk: 2, delay: .milliseconds(100)),
            .init(content: "Found it [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        // The first round alone takes about 1.7 s.
        chat.toolTimeBudget = .seconds(1)
        chat.setWebEnabled(true)
        chat.draft = "Is the Oakline Duo on sale?"
        chat.send()
        await chat.waitUntilIdle()

        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored[2].content != ChatViewModel.notRunNote)
        #expect(stored[3].steps.contains(.search("oakline duo sale", results: 3)))
    }

    /// R1-1: Answer now before any tool ran does not tell the model to write
    /// "from the tool results above".
    @Test func answerNowBeforeAnyToolRunsSaysThereAreNoResults() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: String(repeating: "Mulling it over. ", count: 20), toolCalls: [Self.searchCall],
                  chunk: 2, delay: .milliseconds(50)),
            .init(content: "From what I know."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Is the Oakline Duo on sale?"
        chat.send()
        try await Self.eventually { chat.answerProgress != nil && service.requests.count == 1 }
        chat.stopToolsAndAnswer()
        await chat.waitUntilIdle()

        let last = try #require(service.requests.last?.turns.last?.content)
        #expect(service.requests.last?.options.tools.isEmpty == true)
        #expect(!last.contains(ChatViewModel.toolsWithdrawnNote))
        #expect(last.hasSuffix(ChatViewModel.noToolResultsNote + " " + ChatViewModel.shortAnswerNote))
        #expect(service.requests.last?.options.thinking == false)
        #expect(service.requests.last?.turns.first == service.requests[0].turns.first)
    }

    /// R1-6: a stop during the tool loop does not save the tool-call
    /// round's preamble again as the stopped answer.
    @Test func aStopDuringAToolKeepsNoStaleText() async throws {
        let reading = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "Let me look that up.", toolCalls: [Self.searchCall]),
            .init(content: "Never reached."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: ProgressToolbox(reading: reading, gate: gate))
        chat.setWebEnabled(true)
        chat.draft = "Cheapest flights to Lisbon?"
        chat.send()
        try await reading.wait()
        // R2-1: the preamble does not take Answer now away while tools run.
        try await Self.eventually { chat.answerProgress?.activity == .reading([ProgressToolbox.page]) }
        #expect(chat.answerProgress?.canAnswerNow == true)
        #expect(chat.answerProgress?.isWriting == false)
        #expect(chat.visibleAnswerProgress != nil)
        chat.stop()
        gate.open()
        await chat.waitUntilIdle()

        let stopped = try #require(chat.messages.last)
        #expect(stopped.content.isEmpty)
        #expect(stopped.isStoppedBeforeAnswering)
    }
}

/// A search whose result is read by a later call, as `WebToolbox` numbers
/// them: the same source number, first unread, then read.
struct SearchThenReadToolbox: ChatToolbox, ChatToolboxProvider {
    static let page = URL(string: "https://ref.example/bridge")!

    func systemPrompt(now: Date) -> String? { nil }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome {
        if call.name == "open_page" {
            return ToolOutcome(content: "Page [1]", steps: [.readPage(Self.page, title: "Bridge")],
                               citations: [ChatCitation(number: 1, url: Self.page, title: "Bridge", isRead: true)])
        }
        return ToolOutcome(content: "[1] Bridge", steps: [.search("bridge", results: 1)],
                           citations: [ChatCitation(number: 1, url: Self.page, title: "Bridge")])
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

extension ChatProgressTests {
    /// R3-1: a result read by a later call counts as read (its card shows,
    /// and it is kept as a source without being cited).
    @Test func aResultReadLaterIsMarkedRead() async throws {
        let open = ToolCall(id: "call-2", name: "open_page",
                            arguments: .object(["url": .string(SearchThenReadToolbox.page.absoluteString)]),
                            argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.searchCall]),
            .init(content: "", toolCalls: [open]),
            .init(content: "It opened in 1932."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: SearchThenReadToolbox())
        chat.setWebEnabled(true)
        chat.draft = "When did the bridge open?"
        chat.send()
        await chat.waitUntilIdle()
        let answer = try #require(chat.messages.last)
        #expect(answer.citations.map(\.number) == [1])
        #expect(answer.citations.first?.isRead == true)
    }
}

/// R4-1: the Files tool shows its step while it runs, and a search cut short
/// by Answer now or the budget is not a failure.
@Suite struct FilesToolProgressTests {
    final class Log: Sendable {
        let events = Mutex<[ToolProgress]>([])
        var all: [ToolProgress] { events.withLock { $0 } }
        var report: @Sendable (ToolProgress) -> Void { { event in self.events.withLock { $0.append(event) } } }
    }

    static func call(_ query: String) -> ToolCall {
        ToolCall(id: "f", name: "search_files", arguments: .object(["query": .string(query)]), argumentsJSON: "{}")
    }

    @Test func aFileSearchReportsItsStep() async {
        let toolbox = FilesToolbox { query in FindResults(query: query, results: [], wordsOnly: false, seconds: 0) }
        let log = Log()
        let outcome = await toolbox.run(Self.call("lease pets"), progress: log.report)
        #expect(log.all == [.started(.searchingFiles("lease pets")), .finished(.searchFiles("lease pets", results: 0))])
        #expect(outcome.steps == [.searchFiles("lease pets", results: 0)])
    }

    @Test func aFileSearchCutShortIsNotAFailure() async throws {
        let toolbox = FilesToolbox { _ in
            try await Task.sleep(for: .seconds(30))
            return .empty
        }
        let log = Log()
        let task = Task { await toolbox.run(Self.call("lease pets"), progress: log.report) }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let outcome = await task.value
        #expect(outcome.steps.isEmpty)
        #expect(outcome.content.contains("Stopped"))
        #expect(log.all == [.started(.searchingFiles("lease pets"))])
    }
}

/// A search that has not returned anything when it is stopped: no step.
struct UnfinishedSearchToolbox: ChatToolbox, ChatToolboxProvider {
    let started: FakeEngineLatch

    func systemPrompt(now: Date) -> String? { "Use the tools." }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome { await run(call, progress: { _ in }) }

    func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        progress(.started(.searching("oakline duo sale")))
        started.open()
        try? await Task.sleep(for: .seconds(30))
        return ToolOutcome(content: "Stopped before the search returned.")
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

extension ChatProgressTests {
    /// PR #301 review: Stop while the first search is still running, before
    /// any step or text, still leaves a stopped answer in the chat (not
    /// nothing) that can be answered from or started again.
    @Test func aStopDuringTheFirstSearchLeavesAStoppedAnswer() async throws {
        let started = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [.init(content: "", toolCalls: [Self.searchCall])])
        let (chat, container) = try ChatViewModelTests.viewModel(service,
                                                                 tools: UnfinishedSearchToolbox(started: started))
        chat.setWebEnabled(true)
        chat.draft = "Is the Oakline Duo on sale?"
        chat.send()
        try await started.wait()
        chat.stop()
        await chat.waitUntilIdle()

        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored.last?.finish == .cancelled)
        let stopped = try #require(chat.messages.last)
        #expect(stopped.role == .assistant)
        #expect(stopped.isStoppedBeforeAnswering)
        #expect(ChatStepsSummary.stoppedDetail(steps: stopped.steps)
                == "It started looking things up, then you stopped it. Nothing was written yet.")
        // Nothing was gathered: no "Answer from what it read" (Retry stays).
        #expect(!chat.canAnswerFromGathered)
        chat.answerFromGathered()
        #expect(!chat.isGenerating)
        #expect(service.requests.count == 1)
    }
}
