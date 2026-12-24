import Foundation
import MferenceAppCore
import MferenceEngine
import Testing

/// A tool that is not the web (a calendar change, a file search): it
/// reports `activity` if any, then waits at `gate`.
struct GatedToolbox: ChatToolbox, ChatToolboxProvider {
    let activity: ToolActivity?
    let started: FakeEngineLatch
    let gate: FakeEngineLatch

    func systemPrompt(now: Date) -> String? { "Use the tools." }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome { await run(call, progress: { _ in }) }

    func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        if let activity { progress(.started(activity)) }
        started.open()
        try? await gate.wait()
        return ToolOutcome(content: "Done.")
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

/// Answer now is for web answers only (owner decision): while an answer
/// works without searching the web or opening a page, its card, footer
/// line and composer button never show it, and asking for it does nothing.
/// Stop stays.
@MainActor
@Suite struct AnswerNowWebOnlyTests {
    @Test func theRuleFollowsWebActivityAndStaysOnceUsed() {
        var progress = AnswerProgress(startedAt: .now, canAnswerNow: true)
        #expect(!progress.usesWeb && !progress.offersAnswerNow)
        progress.activity = .searchingFiles("budget")
        #expect(!progress.offersAnswerNow)
        progress.activity = .readingMail(done: 1, of: 2)
        #expect(!progress.offersAnswerNow)
        progress.activity = .searching("cheapest flights")
        #expect(progress.offersAnswerNow)
        progress.activity = nil
        #expect(progress.offersAnswerNow, "a search earlier in the answer still counts")
        progress.canAnswerNow = false
        #expect(!progress.offersAnswerNow, "once the text starts, no Answer now")

        #expect(AnswerProgress(startedAt: .now, activity: .reading([ProgressToolbox.page]), canAnswerNow: true)
            .offersAnswerNow)
        #expect(AnswerProgress(startedAt: .now, canAnswerNow: true, usesWeb: true).offersAnswerNow)
    }

    @Test(arguments: [nil, ToolActivity.searchingFiles("receipts")])
    func aToolThatIsNotTheWebOffersNoAnswerNow(activity: ToolActivity?) async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatProgressTests.searchCall]),
            .init(content: "Deleted the event."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(
            service, tools: GatedToolbox(activity: activity, started: started, gate: gate))
        chat.setWebEnabled(true)
        chat.draft = "Delete my 3 pm"
        chat.send()
        try await started.wait()
        try await ChatProgressTests.eventually { chat.answerProgress?.activity == activity }

        let progress = try #require(chat.answerProgress)
        #expect(progress.canAnswerNow, "tools are still offered")
        #expect(!progress.offersAnswerNow)
        chat.stopToolsAndAnswer()
        gate.open()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        let last = try #require(service.requests.last?.turns.last?.content)
        #expect(!last.contains(ChatViewModel.toolsWithdrawnNote))
        #expect(!last.contains(ChatViewModel.shortAnswerNote))
        #expect(chat.messages.last?.content == "Deleted the event.")
    }

    @Test func answerNowIsNotOfferedWhileTheModelDecidesBeforeAnySearch() async throws {
        let reading = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: String(repeating: "Maybe I should search. ", count: 20),
                  toolCalls: [ChatProgressTests.searchCall], chunk: 4, delay: .milliseconds(10)),
            .init(content: "TAP is cheapest [1]."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: ProgressToolbox(reading: reading, gate: gate))
        chat.setWebEnabled(true)
        chat.draft = "Cheapest flights to Lisbon?"
        chat.send()
        try await ChatProgressTests.eventually { !(chat.visibleStreaming?.reasoning ?? "").isEmpty }
        #expect(chat.answerProgress?.canAnswerNow == true)
        #expect(chat.answerProgress?.offersAnswerNow == false)
        chat.stopToolsAndAnswer()

        // The search runs as asked; from then on Answer now is offered.
        try await reading.wait()
        try await ChatProgressTests.eventually { chat.answerProgress?.offersAnswerNow == true }
        gate.open()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 2)
        #expect(service.requests[1].options.thinking == nil)
        #expect(chat.messages.last?.content == "TAP is cheapest [1].")
    }

    /// After a search, Answer now while the model decides its next step
    /// drops that round and restarts with the same tools listed, saving no
    /// trace of the dropped round.
    @Test func answerNowAfterASearchWhileTheModelDecidesRestartsWithoutTools() async throws {
        let reading = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let second = ToolCall(id: "call-2", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatProgressTests.searchCall]),
            .init(content: "", reasoning: String(repeating: "Maybe I should search again. ", count: 20),
                  toolCalls: [second], chunk: 4, delay: .milliseconds(10)),
            .init(content: "TAP, from what it found [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: ProgressToolbox(reading: reading, gate: gate))
        chat.setWebEnabled(true)
        chat.draft = "Cheapest flights to Lisbon?"
        chat.send()
        try await reading.wait()
        gate.open()
        try await ChatProgressTests.eventually {
            service.requests.count == 2 && !(chat.visibleStreaming?.reasoning ?? "").isEmpty
        }
        #expect(chat.answerProgress?.offersAnswerNow == true)
        chat.stopToolsAndAnswer()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 3)
        #expect(service.requests[2].options.tools == service.requests[0].options.tools)
        #expect(service.requests[2].options.thinking == false)
        let last = try #require(service.requests[2].turns.last?.content)
        #expect(last.contains(ChatViewModel.toolsWithdrawnNote))
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored.last?.content == "TAP, from what it found [1].")
        #expect(chat.errorMessage == nil)
    }
}
