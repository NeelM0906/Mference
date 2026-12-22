import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

/// A toolbox whose every search finds a page of its own: each call brings
/// something new, with `size` characters of page text between web-content
/// markers.
struct GrowingToolbox: ChatToolbox, ChatToolboxProvider {
    var size = 200

    func systemPrompt(now: Date) -> String? { "Use the tools." }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome {
        var query = call.id
        if case .object(let object) = call.arguments, case .string(let text)? = object["query"] { query = text }
        let url = URL(string: "https://pages.example/\(query)")!
        let content = "<<<WEB CONTENT 0a1b2c3d>>>\n[1] \(query)\n" + String(repeating: "x", count: size)
            + "\n<<<END WEB CONTENT 0a1b2c3d>>>"
        return ToolOutcome(content: content, steps: [.search(query, results: 1)],
                           citations: [ChatCitation(number: 1, url: url, title: query)])
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

/// There is no fixed number of tool rounds: tool use ends when the model
/// answers, on Answer now or Stop, or when it stops making progress, and
/// every end of tool use ends in an answer (or the cut-off state with
/// Answer now), never an error.
@MainActor
@Suite struct ToolRoundTests {
    static func search(_ query: String) -> ToolCall {
        ToolCall(id: "call-\(query)", name: "web_search", arguments: .object(["query": .string(query)]),
                 argumentsJSON: "{\"query\":\"\(query)\"}")
    }

    /// The tool turns of this answer (after the last user turn).
    static func answerToolTurns(_ turns: [ChatTurn]) -> [ChatTurn] {
        let lastUser = turns.lastIndex { $0.role == .user } ?? -1
        return turns.enumerated().filter { $0.offset > lastUser && $0.element.role == .tool }.map(\.element)
    }

    static func start(_ chat: ChatViewModel, _ text: String) {
        chat.setWebEnabled(true)
        chat.draft = text
        chat.send()
    }

    @Test func aModelThatKeepsFindingNewThingsIsNotStoppedAtAFixedRoundCount() async throws {
        let rounds = 9
        let service = ScriptedEngineService(
            replies: (1...rounds).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) }
                + [.init(content: "All nine, from the pages [1].")])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "Find every one of them")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(service.requests.count == rounds + 1)
        #expect(service.requests.allSatisfy { !$0.options.tools.isEmpty })
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.filter { $0.role == .tool }.count == rounds)
        #expect(stored.filter { $0.role == .tool }.allSatisfy { !$0.content.hasPrefix("Not run") })
        #expect(chat.messages.last?.content == "All nine, from the pages [1].")
    }

    /// After tool use ended (here the backstop) the tools stay listed; a
    /// model that still calls one is answered "Not run" and then writes the
    /// answer.
    @Test func aToolCallAfterToolsEndedStillEndsInAnAnswer() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("q1")]),
            .init(content: "", toolCalls: [Self.search("q2")]),
            .init(content: "", toolCalls: [Self.search("q2")]),
            .init(content: "From what it found [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        chat.maxToolRounds = 1
        Self.start(chat, "Find it")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "From what it found [1].")
        try #require(service.requests.count == 4)
        #expect(service.requests.allSatisfy { $0.options.tools.map(\.name) == ["web_search"] })
        #expect(service.requests[3].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
        let tools = try ChatViewModelTests.storedMessages(container).filter { $0.role == .tool }
        #expect(tools.count == 3)
        #expect(tools.dropFirst().allSatisfy { $0.content == ChatViewModel.notRunNote })
    }

    /// A model that calls the same tool with the same arguments again and
    /// again is a runaway: tool use ends, and when it still will not write,
    /// the answer is left cut off with Answer now, never an error.
    @Test func aModelThatNeverStopsCallingEndsCutOffWithAnswerNow() async throws {
        let service = ScriptedEngineService(fallback: .init(content: "", toolCalls: [Self.search("loop")]))
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "Loop")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(!chat.canRetryAfterError)
        // Four rounds (the fourth repeats the call a third time), then three
        // in which it calls tools after tool use ended (answered "Not run");
        // past that guard the answer ends cut off.
        #expect(service.requests.count == 7)
        let last = try #require(chat.messages.last)
        #expect(last.endedWithoutAnswer)
        #expect(chat.canAnswerNow)
        #expect(last.citations.map(\.url) == [URL(string: "https://pages.example/loop")!])
        // Every call has its result, so the history stays well formed.
        let stored = try ChatViewModelTests.storedMessages(container)
        let calls = stored.flatMap(\.toolCalls).map(\.id)
        #expect(calls.count == stored.filter { $0.role == .tool }.count)
    }

    /// A model that keeps writing a line before a call after tool use ended:
    /// that line is not saved as the answer; it is left cut off with Answer now.
    @Test func aPreambleBeforeALateCallIsNotTheAnswer() async throws {
        let service = ScriptedEngineService(
            fallback: .init(content: "Let me check one more source.", toolCalls: [Self.search("loop")]))
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        chat.maxToolRounds = 1
        Self.start(chat, "Find it")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        let last = try #require(chat.messages.last)
        #expect(last.content.isEmpty)
        #expect(last.endedWithoutAnswer)
        #expect(chat.canAnswerNow)
    }

    /// A chat with no tools (web and files off): a stray tool call is an
    /// engine failure as before, with its error and Retry, not hidden.
    @Test func aToolCallInAChatWithoutToolsStillShowsTheError() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "Paris.", toolCalls: [Self.search("q1")]),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Capital of France?"
        chat.send()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 1)
        #expect(chat.errorMessage?.contains("unknownTool") == true)
        #expect(chat.canRetryAfterError)
        #expect(chat.messages.last?.content == "Paris.")
    }

    /// The answer sent back to search first is kept when the second try only
    /// calls a tool that does not exist.
    @Test func aFirstAnswerIsKeptWhenTheSecondTryOnlyCallsAnInventedTool() async throws {
        let invented = ToolCall(id: "call-x", name: "lookup", arguments: .object([:]), argumentsJSON: "{}")
        // Each try writes a line before its call: that line is no answer.
        let service = ScriptedEngineService(replies: [.init(content: "The most recent one is X [1].")],
                                            fallback: .init(content: "Let me look that up.", toolCalls: [invented]))
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "What is the most recent one?")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "The most recent one is X.")
    }

    /// Answer from what it read with the web turned off since (no toolbox,
    /// the results it gathered): a stray tool call there ends cut off with
    /// Answer now, not in an error.
    @Test func aToolCallInAnAnswerFromWhatItReadEndsCutOff() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("q1")]),
            // Stopped while it waits: its first update would come after 30 s.
            .init(content: "Late.", delay: .seconds(30)),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "Find it")
        try await ChatProgressTests.eventually { service.requests.count == 2 }
        chat.stop()
        await chat.waitUntilIdle()
        try #require(chat.canAnswerFromGathered)
        let stopped = try #require(chat.messages.last)
        try #require(stopped.citations.first?.title == "q1")

        chat.setWebEnabled(false)
        for _ in 0..<3 { service.enqueue(.init(content: "", toolCalls: [Self.search("q2")])) }
        chat.answerFromGathered()
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(service.requests.last?.options.tools.isEmpty == true)
        let rows = try ChatViewModelTests.storedMessages(container)
        #expect(rows.filter { $0.role == .tool }.count == 1)
        #expect(rows.last?.finish == .stop)
        #expect(rows.last?.id == chat.messages.last?.id)
        #expect(rows.last?.steps.filter { $0.kind != .elapsed } == stopped.steps.filter { $0.kind != .elapsed })
        #expect(rows.last?.citations == stopped.citations)
        #expect(!chat.canAnswerFromGathered)
        #expect(chat.messages.last?.endedWithoutAnswer == true)
        try #require(chat.canAnswerNow)

        // Answer now tells the model its tools are gone (in the turns before
        // the answer request's own note).
        service.enqueue(.init(content: "From what it read [1]."))
        chat.answerNow()
        await chat.waitUntilIdle()
        let final = try #require(service.requests.last)
        #expect(final.options.tools.isEmpty)
        #expect(final.turns.contains { $0.content?.contains(ChatViewModel.toolsWithdrawnNote) == true })
        #expect(chat.messages.last?.content == "From what it read [1].")
        #expect(chat.messages.last?.citations == stopped.citations)
        #expect(try ChatViewModelTests.storedMessages(container).filter { $0.role == .tool }.count == 1)
    }

    @Test(arguments: [false, true], [false, true])
    func answerNowAfterReopeningAStoppedSearchDoesNotRunAnotherSearch(
        toggleWeb: Bool, exhausted: Bool
    ) async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("first")]),
            .init(content: "Late.", delay: .seconds(30)),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "Find it")
        try await ChatProgressTests.eventually { service.requests.count == 2 }
        chat.stop()
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        try #require(chat.canAnswerFromGathered)
        if toggleWeb { chat.setWebEnabled(false) }
        if exhausted {
            let missing = ToolCall(id: "x", name: "lookup", arguments: .object([:]), argumentsJSON: "{}")
            let call = toggleWeb ? Self.search("unavailable") : missing
            for _ in 0..<3 { service.enqueue(.init(content: "", toolCalls: [call])) }
        } else {
            for _ in 0..<2 { service.enqueue(.init(content: "", reasoning: "Still thinking.")) }
        }
        chat.answerFromGathered()
        await chat.waitUntilIdle()
        try #require(chat.canAnswerNow)

        // A fresh controller has no in-memory record of the tool withdrawal.
        let reopened = ChatViewModel(service: service, store: ConversationStore(container: container),
                                     tools: GrowingToolbox())
        reopened.select(id)
        if toggleWeb { reopened.setWebEnabled(true) }
        try #require(reopened.webEnabled && reopened.canAnswerNow)
        service.enqueue(.init(content: "", toolCalls: [Self.search("unexpected")]))
        service.enqueue(.init(content: "The first result [1]."))
        reopened.answerNow()
        await reopened.waitUntilIdle()
        let results = try ChatViewModelTests.storedMessages(container).filter { $0.role == .tool }
        try #require(results.count == 2)
        #expect(results.first?.toolCallID == "call-first")
        #expect(results.last?.content == ChatViewModel.notRunNote)
        #expect(reopened.messages.last?.content == "The first result [1].")
        #expect(reopened.messages.last?.citations.map(\.title) == ["first"])
    }

    @Test(arguments: ["", " \n"])
    func twoEmptyGenerationsDoNotEraseASavedAnswer(_ text: String) async throws {
        let empty = ScriptedEngineService.Reply(content: text, reasoning: "Thinking briefly.")
        let service = ScriptedEngineService(replies: [.init(content: "Keep this."), empty, empty])
        let (chat, container) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Which option?"
        chat.send()
        await chat.waitUntilIdle()
        let original = try #require(chat.messages.last)
        try #require(original.content == "Keep this.")
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 3)
        let rows = try ChatViewModelTests.storedMessages(container)
        #expect(rows.last?.id == original.id)
        #expect(rows.last?.content == original.content)
        #expect(chat.messages.last?.id == original.id)
        #expect(chat.canRetryAfterError)
        #expect(!chat.canAnswerNow)
    }

    @Test func exhaustedCallsDuringRegenerationDoNotEraseAnExistingAnswer() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Keep this answer.")])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "Find it")
        await chat.waitUntilIdle()
        let original = try #require(chat.messages.last)
        let unknown = ToolCall(id: "call-x", name: "lookup", arguments: .object([:]), argumentsJSON: "{}")
        for _ in 0..<3 { service.enqueue(.init(content: "", toolCalls: [unknown])) }
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 4)
        #expect(chat.messages.last?.id == original.id)
        #expect(chat.messages.last?.content == "Keep this answer.")
        #expect(!chat.canAnswerNow)
        let rows = try ChatViewModelTests.storedMessages(container)
        #expect(rows.map(\.content) == ["Find it", "Keep this answer."])
        #expect(rows.last?.id == original.id)
    }

    /// Rounds that bring nothing new (the same source each time) end tool
    /// use after a few, and the model writes from what it has.
    @Test func roundsThatBringNothingNewEndToolUse() async throws {
        let service = ScriptedEngineService(
            replies: (1...6).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) }
                + [.init(content: "The Oakline Duo [1].")])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        Self.start(chat, "Best desk deal?")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        // One round that found the source, three that found nothing new.
        try #require(service.requests.count >= 5)
        #expect(service.requests[3].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) != true)
        #expect(service.requests[4].options.tools == service.requests[3].options.tools)
        #expect(service.requests[4].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
        #expect(chat.messages.last?.content == "The Oakline Duo [1].")
        // Not the person's Answer now: the model's own thinking, no short note.
        #expect(service.requests[4].options.thinking == nil)
        #expect(service.requests[4].turns.last?.content?.contains(ChatViewModel.shortAnswerNote) == false)
    }

    /// Many rounds of long results: every request fits Gemma's context
    /// (32,768 tokens at about 3.5 characters a token, with room for a
    /// 4,096-token answer). Each result is sent as its head and tail, and
    /// near the context's end the older rounds are summarized; the newest
    /// result stays, with its closing marker.
    @Test func aLongToolSessionKeepsEveryRequestWithinTheContext() async throws {
        let rounds = 8
        let service = ScriptedEngineService(
            replies: (1...rounds).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) }
                + [.init(content: "Here is all of it [1].")],
            chooser: ChatBudgetTests.summarizer)
        // Each result is longer than a quarter of the prompt (about 25,000 characters).
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox(size: 28_000))
        try #require(chat.model == .gemma4_12b)
        Self.start(chat, "Read them all")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "Here is all of it [1].")
        let answers = service.requests.filter { !ChatBudgetTests.isSummaryRequest($0.turns) }
        try #require(answers.count == rounds + 1)
        #expect(service.requests.count > answers.count)
        let limit = (32_768 - 4_096) * 7 / 2
        for request in service.requests {
            #expect(request.turns.reduce(0) { $0 + ($1.content?.count ?? 0) } <= limit)
        }
        let final = try #require(answers.last).turns
        #expect(final[1].content?.hasPrefix(ChatRequestBuilder.summaryHeading) == true)
        let results = final.filter { $0.role == .tool }
        #expect(!results.isEmpty && results.count < rounds)
        #expect(results.allSatisfy { $0.content?.contains("characters left out") == true })
        // The result ends with its web-content marker, then (after a batch's
        // last result) the answer-only note.
        let note = "\n\n" + ChatViewModel.answerOnlyNote
        #expect(results.allSatisfy { result in
            let content = result.content ?? ""
            let body = content.hasSuffix(note) ? String(content.dropLast(note.count)) : content
            return body.hasSuffix("<<<END WEB CONTENT 0a1b2c3d>>>")
        })
    }

    /// A request the model's context cannot hold, during a tool session:
    /// the results are shortened further and tool use ends, and the model
    /// answers from what it has instead of the chat showing "too long".
    @Test func aRequestTooLargeDuringToolsStillEndsInAnAnswer() async throws {
        // The model searches while it may, and answers once tools are withdrawn.
        let withdrawn = ChatViewModel.toolsWithdrawnNote
        let service = ScriptedEngineService(
            replies: (1...12).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) },
            contextCharacters: 45_000,
            chooser: { turns, _ in
                turns.last?.content?.contains(withdrawn) == true ? .init(content: "From the pages read [1].") : nil
            })
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox(size: 12_000))
        Self.start(chat, "Read them all")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "From the pages read [1].")
        let last = try #require(service.requests.last)
        // Once the context was full, tool use ended (the tools stay listed).
        #expect(last.options.tools == service.requests[0].options.tools)
        #expect(last.turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
        #expect(last.turns.reduce(0) { $0 + ($1.content?.count ?? 0) } <= 45_000)
        // Some request was too large: the session had outgrown the context.
        #expect(service.requests.contains { $0.turns.reduce(0) { $0 + ($1.content?.count ?? 0) } > 45_000 })
    }

    /// Answer now on an answer left cut off after tool use ended writes
    /// without tools, instead of starting the session again.
    @Test func answerNowAfterToolUseEndedWritesWithoutTools() async throws {
        let service = ScriptedEngineService(
            fallback: .init(content: "", toolCalls: [Self.search("loop")]),
            chooser: { _, options in options.thinking == false ? .init(content: "From what it found [1].") : nil })
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "Loop")
        await chat.waitUntilIdle()
        try #require(chat.canAnswerNow)
        let before = service.requests.count

        chat.answerNow()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == nil)
        #expect(service.requests.count == before + 1)
        // Without tools: the tools stay listed and the request says they
        // ended (on the turn before the cut-off thinking it continues).
        let last = try #require(service.requests.last)
        #expect(last.options.tools == service.requests[0].options.tools)
        #expect(last.turns.contains { $0.content?.contains(ChatViewModel.toolsWithdrawnNote) == true })
        #expect(chat.messages.last?.content == "From what it found [1].")
    }

    /// Only a call to a tool the request did not list is retried and kept
    /// from the chat: any other engine failure after tools ended shows.
    @Test func anEngineFailureAfterToolsEndedStillShows() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("q1")]),
            .init(content: "", error: EngineServiceError.generationFailed("The GPU stopped responding.")),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        chat.maxToolRounds = 1
        Self.start(chat, "Find it")
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        #expect(chat.errorMessage?.contains("The GPU stopped responding.") == true)
        #expect(chat.canRetryAfterError)
    }

    /// A call to a tool no toolbox has (small models invent names) is asked
    /// again with the same tools, and the model then answers.
    @Test func aCallToAnInventedToolIsAskedAgain() async throws {
        let invented = ToolCall(id: "call-x", name: "lookup", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [invented]),
            .init(content: "From what I know."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        Self.start(chat, "Find it")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "From what I know.")
        try #require(service.requests.count == 2)
        #expect(service.requests[1].options.tools == service.requests[0].options.tools)
    }
}

/// How a long tool session is made to fit the model's context.
@Suite struct ToolResultBudgetTests {
    static func caller(_ id: String, thinking: String? = nil) -> ChatTurn {
        ChatTurn(role: .assistant, content: "", reasoning: thinking,
                 toolCalls: [ToolCall(id: id, name: "web_search", arguments: .object([:]), argumentsJSON: "{}")])
    }

    static func result(_ id: String, _ text: String) -> ChatTurn {
        ChatTurn(role: .tool, content: text, toolCallID: id, toolName: "web_search")
    }

    static func total(_ turns: [ChatTurn]) -> Int { turns.reduce(0) { $0 + ToolResultBudget.size(of: $1) } }

    /// An ordinary long chat is not trimmed: on a 16,384-token model, 20,000
    /// characters of earlier chat and one 10,000-character result are about
    /// 8,000 tokens (English runs near 4 characters a token), and the result
    /// stays whole.
    @Test func anOrdinaryLongChatKeepsItsResult() {
        let turns = [ChatTurn(role: .system, content: String(repeating: "s", count: 5_000)),
                     ChatTurn(role: .user, content: String(repeating: "u", count: 8_500)),
                     ChatTurn(role: .assistant, content: String(repeating: "a", count: 8_500)),
                     ChatTurn(role: .user, content: "And today?"),
                     Self.caller("a"), Self.result("a", String(repeating: "r", count: 10_000))]
        let budget = ToolResultBudget.characters(for: .minicpm5_15b, listed: 16_384, maximumCompletionTokens: 4_096)
        #expect(ToolResultBudget.fit(turns, characters: budget).last?.content == turns.last?.content)
    }

    /// After a too-large request, only the tool session's share shrinks:
    /// a long chat around it does not cost the answer every result.
    @Test func aShrinkHalvesOnlyTheSessionsShare() {
        let turns = [ChatTurn(role: .system, content: String(repeating: "s", count: 4_000)),
                     ChatTurn(role: .user, content: String(repeating: "u", count: 20_000)),
                     Self.caller("a"), Self.result("a", String(repeating: "r", count: 6_000)),
                     Self.caller("b"), Self.result("b", String(repeating: "r", count: 6_000)),
                     Self.caller("c"), Self.result("c", String(repeating: "r", count: 6_000))]
        let fitted = ToolResultBudget.fit(turns, characters: 43_008, shrink: 2)
        // Session share (43,008 - 24,000) / 2 = 9,504: the earlier two are
        // cut, the newest stays whole.
        #expect(fitted.last?.content == turns.last?.content)
        #expect(fitted[3].content != ToolResultBudget.droppedNote)
        #expect(Self.total(fitted) <= 24_000 + 9_504)
    }

    /// Thinking counts: the chat templates send this answer's thinking
    /// back, so earlier rounds' thinking goes first.
    @Test func earlierThinkingIsLeftOutFirst() {
        let turns = [ChatTurn(role: .user, content: "q"),
                     Self.caller("a", thinking: String(repeating: "t", count: 10_000)), Self.result("a", "one"),
                     Self.caller("b", thinking: String(repeating: "u", count: 10_000)), Self.result("b", "two")]
        let fitted = ToolResultBudget.fit(turns, characters: 12_000)
        #expect(fitted[1].reasoning == nil)
        #expect(fitted[3].reasoning == turns[3].reasoning)
        #expect(fitted[2].content == "one" && fitted[4].content == "two")
        #expect(Self.total(fitted) <= 12_000)
    }

    /// Past the shortest cut, earlier results are left out; the newest
    /// round's result stays whole while that is enough.
    @Test func earlierResultsAreLeftOutBeforeTheNewest() {
        var turns = [ChatTurn(role: .user, content: "q")]
        for round in 0..<30 {
            turns += [Self.caller("c\(round)"), Self.result("c\(round)", String(repeating: "r", count: 5_000))]
        }
        let fitted = ToolResultBudget.fit(turns, characters: 10_000)
        #expect(Self.total(fitted) <= 10_000)
        #expect(fitted.last?.content == turns.last?.content)
        #expect(fitted[2].content == ToolResultBudget.droppedNote)
    }

    /// A web result holds several fenced blocks: a cut inside the first
    /// closes that block with its own code, not the last block's.
    @Test func aCutWebResultClosesTheBlockItCutInto() throws {
        let content = "<<<WEB CONTENT aaaa1111>>>\n" + String(repeating: "x", count: 2_000)
            + "\n<<<END WEB CONTENT aaaa1111>>>\n<<<WEB CONTENT dddd4444>>>\npage\n<<<END WEB CONTENT dddd4444>>>"
        let short = ToolResultBudget.shortened(content, to: 400)
        #expect(!short.contains("dddd4444"))
        // The app's note follows the closed block: it is not page data.
        let closed = try #require(short.range(of: "<<<END WEB CONTENT aaaa1111>>>"))
        #expect(short[closed.upperBound...].contains("[Shortened to fit"))
        #expect(!short[..<closed.lowerBound].contains("[Shortened to fit"))
    }

    @Test func aCutFileResultClosesItsBlock() {
        let content = "Files matching \u{201C}lease\u{201D}:\n<<<FILE CONTENT>>>\n" + String(repeating: "f", count: 2_000)
            + "\n<<<END FILE CONTENT>>>"
        let short = ToolResultBudget.shortened(content, to: 400)
        #expect(short.contains("<<<END FILE CONTENT>>>\n[Shortened to fit"))
    }

    /// A cut through a marker removes the piece of it.
    @Test func aCutThroughAMarkerRemovesIt() {
        let content = String(repeating: "x", count: 395) + "<<<WEB CONTENT abcd1234>>>\n" + String(repeating: "y", count: 2_000)
        let short = ToolResultBudget.shortened(content, to: 400)
        #expect(!short.contains("<<<"))
        #expect(short.hasPrefix(String(repeating: "x", count: 395)))
    }
}
