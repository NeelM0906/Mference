import Foundation
import MferenceAppCore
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
        chat.toolTimeBudget = .seconds(600)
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

    /// The engine cannot read a call to a tool the request does not list:
    /// after tool use ended (here the backstop), a model that still calls a
    /// tool is asked again with its tools listed, the call is answered "Not
    /// run", and it then writes the answer.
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
        #expect(service.requests[1].options.tools.isEmpty)
        // Asked again with the tools listed, so the call can be read.
        #expect(service.requests[2].options.tools.map(\.name) == ["web_search"])
        #expect(service.requests[3].options.tools.isEmpty)
        #expect(service.requests[3].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
        let tools = try ChatViewModelTests.storedMessages(container).filter { $0.role == .tool }
        #expect(tools.map(\.content.isEmpty) == [false, false])
        #expect(tools.last?.content == ChatViewModel.notRunNote)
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
        #expect(service.requests.count < 15)
        let last = try #require(chat.messages.last)
        #expect(last.endedWithoutAnswer)
        #expect(chat.canAnswerNow)
        #expect(last.citations.map(\.url) == [URL(string: "https://pages.example/loop")!])
        // Every call has its result, so the history stays well formed.
        let stored = try ChatViewModelTests.storedMessages(container)
        let calls = stored.flatMap(\.toolCalls).map(\.id)
        #expect(calls.count == stored.filter { $0.role == .tool }.count)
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
        #expect(service.requests[3].options.tools.isEmpty == false)
        #expect(service.requests[4].options.tools.isEmpty)
        #expect(service.requests[4].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
    }

    /// Many rounds of long results: the older ones are shortened so every
    /// request fits Quick's context (32,768 tokens at about 2.5 characters a
    /// token, with room for a 4,096-token answer); the newest result is
    /// whole, and a shortened web result keeps its closing marker.
    @Test func aLongToolSessionKeepsEveryRequestWithinTheContext() async throws {
        let rounds = 8
        let service = ScriptedEngineService(
            replies: (1...rounds).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) }
                + [.init(content: "Here is all of it [1].")])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox(size: 20_000))
        try #require(chat.model == .quick)
        Self.start(chat, "Read them all")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "Here is all of it [1].")
        try #require(service.requests.count == rounds + 1)
        let limit = (32_768 - 4_096) * 5 / 2
        for request in service.requests {
            #expect(request.turns.reduce(0) { $0 + ($1.content?.count ?? 0) } <= limit)
        }
        let final = Self.answerToolTurns(service.requests[rounds].turns)
        #expect(final.count == rounds)
        #expect((final.last?.content?.count ?? 0) > 20_000)
        #expect(final.first.map { ($0.content?.count ?? 0) < 20_000 } == true)
        #expect(final.allSatisfy { $0.content?.contains("<<<END WEB CONTENT 0a1b2c3d>>>") == true })
    }

    /// A request the model's context cannot hold, during a tool session:
    /// the results are shortened further and the model answers from what
    /// it has, instead of the chat showing "too long".
    @Test func aRequestTooLargeDuringToolsStillEndsInAnAnswer() async throws {
        let service = ScriptedEngineService(
            replies: (1...6).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) }
                + [.init(content: "From the pages read [1].")],
            contextCharacters: 45_000)
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox(size: 12_000))
        Self.start(chat, "Read them all")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "From the pages read [1].")
        let last = try #require(service.requests.last)
        #expect(last.turns.reduce(0) { $0 + ($1.content?.count ?? 0) } <= 45_000)
        // Once the context was full, tools were withdrawn.
        #expect(service.requests.contains {
            $0.options.tools.isEmpty && $0.turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true
        })
    }
}
