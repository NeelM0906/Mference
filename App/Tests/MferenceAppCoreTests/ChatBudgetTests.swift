import Foundation
@testable import MferenceAppCore
import SwiftData
import Synchronization
import Testing

/// P2 of the chat runtime (spec 3.1) on the fake engine: the context
/// budget, summaries of older messages, head-and-tail tool results, the
/// repeat guard, bad arguments and the busy chat (queue, Steer, Stop).
@MainActor
@Suite struct ChatBudgetTests {
    nonisolated static let summaryText = "## Requests\n- earlier questions\n## Answers and decisions\n- none\n"
        + "## Facts and numbers found\n- none\n## Files and pages used\n- none\n## Open questions\n- none"

    /// Answers every summary request with `summaryText`; nil otherwise.
    nonisolated static let summarizer: @Sendable ([ChatTurn], GenerationOptions) -> ScriptedEngineService.Reply? = { turns, _ in
        isSummaryRequest(turns) ? .init(content: summaryText) : nil
    }

    nonisolated static func isSummaryRequest(_ turns: [ChatTurn]) -> Bool {
        turns.last?.content?.hasPrefix("Before you go on, write a summary") == true
    }

    nonisolated static func search(_ id: String, query: String? = nil) -> ToolCall {
        let query = query ?? id
        return ToolCall(id: id, name: "web_search", arguments: .object(["query": .string(query)]),
                        argumentsJSON: "{\"query\":\"\(query)\"}")
    }

    /// A chat whose model list says Gemma runs with `context` tokens.
    static func chat(_ service: ScriptedEngineService, tools: (any ChatToolboxProvider)? = nil)
        async throws -> (ChatViewModel, ModelContainer) {
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: tools)
        chat.refreshModels()
        for _ in 0..<500 where chat.option(for: .gemma4_12b)?.availability != .ready {
            try await Task.sleep(for: .milliseconds(2))
        }
        return (chat, container)
    }

    static func service(context: Int, replies: [ScriptedEngineService.Reply] = [],
                        fallback: ScriptedEngineService.Reply = .init(content: "Sure."),
                        contextCharacters: Int? = nil) -> ScriptedEngineService {
        ScriptedEngineService(options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: context)],
                              replies: replies, fallback: fallback, contextCharacters: contextCharacters,
                              chooser: summarizer)
    }

    static func ask(_ chat: ChatViewModel, _ text: String) async {
        chat.draft = text
        chat.send()
        await chat.waitUntilIdle()
    }

    static func record(_ chat: ChatViewModel) throws -> ChatRecord {
        let id = try #require(chat.selectedID)
        return try #require(chat.chatRecords[id])
    }

    /// Every tool result in a request follows the call it answers.
    static func callsStayWithTheirResults(_ turns: [ChatTurn]) -> Bool {
        var open: Set<String> = []
        for turn in turns {
            switch turn.role {
            case .assistant: open.formUnion(turn.toolCalls.map(\.id))
            case .tool: guard let id = turn.toolCallID, open.contains(id) else { return false }
            default: break
            }
        }
        return true
    }

    // MARK: The budget

    @Test func theBudgetFollowsTheWindow() {
        let gemma = ContextBudget(model: .gemma4_12b, listed: 0)
        #expect(gemma.window == 32_768)
        #expect(gemma.output == 4_096)
        #expect(gemma.headroom == 2_048)
        // floor(min(W x 0.8, W - O - headroom))
        #expect(gemma.trigger == 26_214)
        #expect(gemma.verbatimTail == (32_768 - 4_096) * 16 / 100)
        let small = ContextBudget(model: .gemma4_12b, listed: 8_192)
        #expect(small.window == 8_192)
        #expect(small.output == 2_048)
        #expect(small.trigger == 8_192 - 2_048 - 512)
        #expect(ContextBudget.tokens(characters: 3_500) == 1_000)
    }

    @Test func immediateStopDoesNotSubmitTheCancelledPrompt() async throws {
        let service = Self.service(context: 8_192)
        let (chat, _) = try await Self.chat(service)
        chat.draft = "Never submit"
        chat.send()
        chat.stop()
        await chat.waitUntilIdle()
        #expect(service.requests.isEmpty)
        #expect(chat.errorMessage == nil)
    }

    @Test func preparedPromptCountOverridesEstimatesAndIncludesReasoning() async throws {
        let service = Self.service(context: 8_192, replies: [.init(content: "Done", promptTokens: 3_141)])
        let (chat, _) = try await Self.chat(service)
        await Self.ask(chat, "こんにちは")
        let usage = try #require(chat.contextUsage)
        #expect(usage.total == 3_141)
        #expect(!usage.isEstimate)
        #expect(usage.share == 3_141.0 / 8_192.0)
        #expect(service.requests.first?.options.reservedAnswerTokens == 2_048)
        let turn = ChatTurn(role: .assistant, content: "abc", reasoning: "defg")
        #expect(ContextBudget.characters([turn]) == 7)
    }

    @Test func manualSummaryExcludesTheRetainedExchangeAndTracksCorrections() async throws {
        let service = Self.service(context: 8_192, replies: [.init(content: "Recorded"),
            .init(content: "Updated"), .init(content: "Keep this answer verbatim")])
        let (chat, _) = try await Self.chat(service)
        await Self.ask(chat, "Use Tuesday")
        await Self.ask(chat, "Correction, use Friday")
        await Self.ask(chat, "Newest question")
        chat.summarizeNow()
        await chat.waitUntilIdle()
        let request = try #require(service.requests.last?.turns)
        let through = try #require(try Self.record(chat).summary?.through)
        #expect(request.count == through + 3)
        #expect(request.last?.content?.contains("later corrections") == true)
        #expect(!request.contains { $0.content == "Newest question" || $0.content == "Keep this answer verbatim" })
        await Self.ask(chat, "Follow-up")
        let kept = try #require(service.requests.last?.turns)
        #expect(kept.contains { $0.content == "Newest question" })
        #expect(kept.contains { $0.content == "Keep this answer verbatim" })
        #expect(kept.contains { $0.content == "Correction, use Friday" }
                || request.contains { $0.content == "Correction, use Friday" })
    }

    @Test func failedOrIneligibleSummaryKeepsTheOriginalAndOffersNoAnswerRetry() async throws {
        let service = ScriptedEngineService(fallback: .init(content: "Unstructured response"))
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        await Self.ask(chat, "One")
        chat.summarizeNow()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage?.contains("no older messages") == true)
        #expect(service.requests.count == 1)
        await Self.ask(chat, "Two")
        let before = chat.messages.map(\.content)
        chat.summarizeNow()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == ChatRunner.summaryFailure)
        #expect(!chat.canRetryAfterError)
        #expect(try Self.record(chat).summary == nil)
        #expect(chat.messages.map(\.content) == before)
        #expect(!ChatRunner.validSummary("## Requests\n- abbreviated"))
        #expect(ChatRunner.validSummary(Self.summaryText))
        #expect(!ChatRunner.validSummary(Self.summaryText.replacingOccurrences(of: "earlier questions", with: "none")))
    }

    @Test func aTruncatedReplacementDoesNotOverwriteTheLastGoodSummary() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "First"), .init(content: "Second"), .init(content: Self.summaryText),
            .init(content: "Third"), .init(content: Self.summaryText, finish: .length)
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        await Self.ask(chat, "One")
        await Self.ask(chat, "Two")
        chat.summarizeNow()
        await chat.waitUntilIdle()
        let good = try #require(try Self.record(chat).summary)
        await Self.ask(chat, "Three")
        chat.summarizeNow()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == ChatRunner.summaryFailure)
        #expect(try Self.record(chat).summary == good)
        #expect(chat.messages.last?.content == "Third")
    }

    // MARK: Summaries

    @Test func aLongChatIsSummarizedAndKeepsItsNewestMessages() async throws {
        let answer = String(repeating: "a", count: 4_000)
        let service = Self.service(context: 8_192, fallback: .init(content: answer))
        let (chat, _) = try await Self.chat(service)
        for number in 1...6 { await Self.ask(chat, "Question \(number)") }

        #expect(chat.errorMessage == nil)
        let record = try Self.record(chat)
        let summary = try #require(record.summary)
        #expect(summary.text == Self.summaryText)
        #expect(record.events.contains { if case .summary = $0 { true } else { false } })
        // The summary receives only the messages it will replace.
        let index = try #require(service.requests.firstIndex { Self.isSummaryRequest($0.turns) })
        let asked = service.requests[index]
        #expect(asked.options.tools == service.requests[index - 1].options.tools)
        #expect(!asked.turns.contains { $0.content?.hasPrefix("Question 6") == true })
        #expect(asked.turns.count == summary.through + 3)
        // Later requests show the summary in place of older messages; the
        // newest stay word for word (at least the previous answer).
        let after = service.requests[index + 1].turns
        #expect(after[1].content?.hasPrefix(ChatRequestBuilder.summaryHeading) == true)
        #expect(after.contains { $0.role == .assistant && $0.content == answer })
        #expect(after.count < asked.turns.count)
        // The chat itself keeps every message.
        #expect(chat.messages.count == 12)
        ChatRecordTests.expectEachRequestExtendsTheLast(service, record)
        #expect(!record.rewrites.contains(ChatRecord.unexplained))
    }

    /// The C2 script's shape on the fake engine: 30 turns on an 8K context,
    /// every third one searching. Summaries keep every request within the
    /// window, never split a call from its result, and each request extends
    /// the one before unless a summary (or note) was logged.
    @Test func aThirtyTurnChatStaysWithinItsContext() async throws {
        let budget = ContextBudget(model: .gemma4_12b, listed: 8_192)
        let service = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 8_192)],
            chooser: { turns, _ in
                if Self.isSummaryRequest(turns) { return .init(content: Self.summaryText) }
                // Every third question searches once, then answers.
                let question = turns.last { $0.role == .user }?.content ?? ""
                let number = question.firstMatch(of: /Question (\d+)/).flatMap { Int($0.1) } ?? 0
                if number % 3 == 0, turns.last?.role == .user {
                    return .init(content: "", toolCalls: [Self.search("s\(number)", query: "topic \(number)")])
                }
                return .init(content: "Answer \(number): " + String(repeating: "w", count: 900) + " [1].")
            })
        let (chat, _) = try await Self.chat(service, tools: GrowingToolbox(size: 1_200))
        chat.setWebEnabled(true)
        for number in 1...30 { await Self.ask(chat, "Question \(number)") }

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.filter { $0.role == .user }.count == 30)
        let record = try Self.record(chat)
        let summaries = record.events.filter { if case .summary = $0 { true } else { false } }
        #expect(summaries.count >= 2)
        for request in service.requests {
            #expect(ContextBudget.tokens(request.turns, tools: request.options.tools) <= budget.window - budget.output)
            #expect(Self.callsStayWithTheirResults(request.turns))
        }
        #expect(ChatRecordTests.expectEachRequestExtendsTheLast(service, record) > 20)
        #expect(!record.rewrites.contains(ChatRecord.unexplained))
    }

    @Test func aSummaryNeverSplitsACallFromItsResult() async throws {
        let rounds = 6
        let service = Self.service(
            context: 8_192,
            replies: (1...rounds).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) }
                + [.init(content: "From the pages [1].")])
        let (chat, _) = try await Self.chat(service, tools: GrowingToolbox(size: 3_500))
        chat.setWebEnabled(true)
        await Self.ask(chat, "Read them all")

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "From the pages [1].")
        let record = try Self.record(chat)
        #expect(record.summary != nil)
        for request in service.requests {
            #expect(Self.callsStayWithTheirResults(request.turns))
        }
        ChatRecordTests.expectEachRequestExtendsTheLast(service, record)
    }

    @Test func aRequestTheEngineRefusesIsSummarizedOnceAndTriedAgain() async throws {
        let answer = String(repeating: "b", count: 4_000)
        // Two answers fit; the third question's request does not.
        let limit = ChatSystemPrompt.base(model: .gemma4_12b).count + 7_000
        // The refused request takes its scripted reply with it: the retry
        // gets the fallback.
        let service = Self.service(context: 0, replies: [.init(content: answer), .init(content: answer)],
                                   fallback: .init(content: "Third."), contextCharacters: limit)
        let (chat, _) = try await Self.chat(service)
        for number in 1...3 { await Self.ask(chat, "Question \(number)") }

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "Third.")
        let record = try Self.record(chat)
        let summary = try #require(record.summary)
        // Keep both answers intact, one in the summary input and one in the retry.
        let question = try #require(chat.messages.last { $0.role == .user })
        #expect(question.content == "Question 3")
        #expect(summary.through == 1)
        let attempt = try #require(service.requests.last { Self.isSummaryRequest($0.turns) })
        #expect(attempt.turns[2].content == answer)
        let last = try #require(service.requests.last)
        try #require(last.turns.count == 5)
        #expect(last.turns[3].content == answer)
        #expect(last.turns[4].content?.hasPrefix("Question 3") == true)
    }

    /// The summary at the trigger is refused, then the step's own request:
    /// the chat is still summarized from half the request, the step is tried
    /// again, and the answer is written (no context overflow).
    @Test func aRefusedTriggerSummaryStillRecoversThroughTheRetry() async throws {
        let answer = String(repeating: "d", count: 4_000)
        let refusals = Refusals()
        let tooLarge = ScriptedEngineService.Reply(content: "", error: .requestTooLarge("Too long for the model."))
        let service = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 8_192)],
            fallback: .init(content: answer),
            chooser: { turns, _ in
                if Self.isSummaryRequest(turns) {
                    return refusals.first(\.summary) ? tooLarge : .init(content: Self.summaryText)
                }
                return refusals.summaryRefused && refusals.first(\.main) ? tooLarge : nil
            })
        let (chat, _) = try await Self.chat(service)
        for number in 1...6 { await Self.ask(chat, "Question \(number)") }

        #expect(refusals.summaryRefused && refusals.mainRefused, "both refusals happened")
        #expect(chat.errorMessage == nil)
        #expect(chat.messages.count == 12)
        #expect(chat.messages.last?.content == answer)
        let summaries = service.requests.filter { Self.isSummaryRequest($0.turns) }
        #expect(summaries.count == 2, "the refused one, then the one from half the request")
        #expect(try Self.record(chat).summary?.text == Self.summaryText)
        let last = try #require(service.requests.last)
        #expect(last.turns[1].content?.hasPrefix(ChatRequestBuilder.summaryHeading) == true)
    }

    /// Which scripted refusals have happened (the chooser runs off the main actor).
    final class Refusals: Sendable {
        struct State { var summary = false; var main = false }
        private let state = Mutex(State())
        var summaryRefused: Bool { state.withLock { $0.summary } }
        var mainRefused: Bool { state.withLock { $0.main } }
        /// True the first time, and marks it done.
        func first(_ flag: WritableKeyPath<State, Bool>) -> Bool {
            state.withLock { state in
                defer { state[keyPath: flag] = true }
                return !state[keyPath: flag]
            }
        }
    }

    @Test func summarizeNowSummarizesWithoutAnAnswer() async throws {
        let answer = String(repeating: "c", count: 2_000)
        let service = Self.service(context: 0, fallback: .init(content: answer))
        let (chat, _) = try await Self.chat(service)
        for number in 1...3 { await Self.ask(chat, "Question \(number)") }
        let answers = chat.chatStats?.answers.count
        #expect(chat.canSummarizeNow)

        chat.summarizeNow()
        #expect(chat.isSummarizing)
        #expect(!chat.canSend)
        await chat.waitUntilIdle()

        #expect(!chat.isSummarizing)
        #expect(try Self.record(chat).summary != nil)
        #expect(chat.messages.count == 6)
        #expect(chat.chatStats?.answers.count == answers)
        await Self.ask(chat, "Question 4")
        let last = try #require(service.requests.last)
        #expect(last.turns[1].content?.hasPrefix(ChatRequestBuilder.summaryHeading) == true)
        #expect(chat.contextUsage?.summary ?? 0 > 0)
    }

    /// Deleting the chat while Summarize now runs stops the summary and
    /// waits for it, so nothing writes to the deleted chat.
    @Test func deletingAChatStopsItsSummarizeNowFirst() async throws {
        let answer = String(repeating: "e", count: 2_000)
        let service = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 0)],
            fallback: .init(content: answer),
            chooser: { turns, _ in
                Self.isSummaryRequest(turns) ? .init(content: Self.summaryText, delay: .seconds(5)) : nil
            })
        let (chat, container) = try await Self.chat(service)
        for number in 1...3 { await Self.ask(chat, "Question \(number)") }
        let id = try #require(chat.selectedID)
        #expect(chat.canSummarizeNow)

        chat.summarizeNow()
        try await ChatPipelineTests.waitUntil { service.requests.contains { Self.isSummaryRequest($0.turns) } }
        #expect(chat.isSummarizing)
        await chat.delete(id)

        #expect(!chat.isSummarizing, "delete waited for the summary to stop")
        #expect(chat.chatRecords[id] == nil)
        #expect(try ConversationStore(container: container).conversation(id: id) == nil)
        await chat.waitUntilIdle()
        #expect(chat.chatRecords[id] == nil, "the stopped summary wrote nothing back")
    }

    @Test func aChatFromBeforeARelaunchIsARewriteWithItsReason() async throws {
        let service = ScriptedEngineService(fallback: .init(content: "Hi."))
        let (first, container) = try ChatViewModelTests.viewModel(service)
        await Self.ask(first, "Hello")
        let id = try #require(first.selectedID)

        let relaunched = ChatViewModel(service: service, store: ConversationStore(container: container))
        relaunched.select(id)
        await Self.ask(relaunched, "Again")
        let record = try #require(relaunched.chatRecords[id])
        #expect(record.rewrites == [ChatRecord.restored])
    }

    /// The record is saved with the chat: after a relaunch the summary is
    /// still used, and the restart is logged as a rewrite.
    @Test func aSummaryIsKeptAcrossARelaunch() async throws {
        let answer = String(repeating: "d", count: 2_000)
        let service = Self.service(context: 0, fallback: .init(content: answer))
        let (first, container) = try await Self.chat(service)
        for number in 1...3 { await Self.ask(first, "Question \(number)") }
        first.summarizeNow()
        await first.waitUntilIdle()
        let id = try #require(first.selectedID)
        let summary = try #require(try Self.record(first).summary)
        let stored = try #require(try ConversationStore(container: container).conversation(id: id))
        #expect(stored.recordJSON != nil)

        let relaunched = ChatViewModel(service: service, store: ConversationStore(container: container))
        relaunched.refreshModels()
        relaunched.select(id)
        await Self.ask(relaunched, "Question 4")
        let record = try #require(relaunched.chatRecords[id])
        #expect(record.summary == summary)
        #expect(record.rewrites.last == ChatRecord.restored)
        let last = try #require(service.requests.last)
        #expect(last.turns[1].content == ChatRequestBuilder.summaryHeading + "\n\n" + summary.text)
    }

    @Test func legacySummaryWithUnreliableBoundaryIsRebuiltFromHistory() throws {
        var record = ChatRecord()
        record.summarize("Old answer from the retained tail", through: 1)
        let data = try #require(record.saved)
        var json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        json["summary"] = ["text": "Old answer from the retained tail", "through": 1]
        let legacy = try JSONSerialization.data(withJSONObject: json)
        let migrated = try #require(try ChatRecord.migrated(legacy, currentMemory: nil))
        let reopened = try #require(ChatRecord.restored(from: migrated, lastIndex: 3))
        #expect(reopened.summary == nil)
        #expect(!String(decoding: migrated, as: UTF8.self).contains("Old answer"))
    }

    @Test func aSavedRecordReadsBackAndDropsWhatIsPastTheChat() throws {
        var record = ChatRecord()
        record.prepare(base: "Base", tools: "Tools", memory: "Likes tea", context: [], date: "(Today.)", anchor: 0)
        record.add("(A note.)", after: 4)
        record.summarize("Summary", through: 2)
        let data = try #require(record.saved)

        let kept = try #require(ChatRecord.restored(from: data, lastIndex: 6))
        #expect(kept.sections == record.sections.filter { $0.kind != .memory })
        #expect(kept.summary == record.summary)
        #expect(kept.notes == record.notes)
        #expect(kept.rewrites == [ChatRecord.restored])
        let cut = try #require(ChatRecord.restored(from: data, lastIndex: 1))
        #expect(cut.summary == nil && cut.notes[4] == nil)
        #expect(ChatRecord.restored(from: Data("{".utf8), lastIndex: 6) == nil)
        #expect(ChatRecord.restored(from: nil, lastIndex: 6) == nil)
    }

    /// Sources keep their numbers across a summary: the "Files and pages
    /// used" section lists each by its number, title and link, whatever the
    /// model wrote there, and later requests show it.
    @Test func sourceNumbersSurviveASummary() async throws {
        // Each long answer outweighs the verbatim tail, so the first answer is summarized.
        let long = String(repeating: "e", count: 12_000)
        let service = Self.service(context: 0, replies: [
            .init(content: "", toolCalls: [Self.search("q1")]),
            .init(content: "The Duo is $499 [1]."),
        ], fallback: .init(content: long))
        let (chat, _) = try await Self.chat(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "Desk deals?")
        for number in 2...3 { await Self.ask(chat, "Question \(number)") }
        chat.summarizeNow()
        await chat.waitUntilIdle()

        let summary = try #require(try Self.record(chat).summary)
        let line = "- [1] Oakline Duo sale — https://oakline.example/sale"
        #expect(summary.text.contains(ChatRunner.sourcesHeading + "\n" + line + "\n## Open questions"))
        #expect(!summary.text.contains("used\n- none"))
        await Self.ask(chat, "Is it still on sale? Cite it.")
        let lead = try #require(service.requests.last?.turns[1].content)
        #expect(lead.hasPrefix(ChatRequestBuilder.summaryHeading) && lead.contains(line))
    }

    @Test func theSourcesSectionIsFilledFromTheCitations() {
        let page = ChatCitation(number: 3, url: URL(string: "https://a.example/x")!, title: "Page A")
        let file = ChatCitation(number: 4, url: URL(fileURLWithPath: "/tmp/notes.txt"), title: "")
        let written = "## Requests\n- r\n## Files and pages used\n- [9] made up\n- the attached budget\n"
            + "## Open questions\n- none"
        #expect(ChatRunner.summary(written, listing: [page, file, page]) == "## Requests\n- r\n"
                    + "## Files and pages used\n- [3] Page A — https://a.example/x\n- [4] /tmp/notes.txt\n"
                    + "- the attached budget\n## Open questions\n- none")
        // No such heading: added before the open questions.
        #expect(ChatRunner.summary("## Requests\n- r\n## Open questions\n- none", listing: [page])
                    == "## Requests\n- r\n## Files and pages used\n- [3] Page A — https://a.example/x\n"
                    + "## Open questions\n- none")
        // No sources: the text as written.
        #expect(ChatRunner.summary(written, listing: []) == written)
    }

    // MARK: Tool results

    @Test func aLongToolResultIsSentAsItsHeadAndTail() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("q1")]),
            .init(content: "Read it [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox(size: 40_000))
        chat.setWebEnabled(true)
        await Self.ask(chat, "Read it")

        let sent = try #require(service.requests.last?.turns.last { $0.role == .tool }?.content)
        // The answer-only note follows the batch's last result; the result is what comes before it.
        let note = "\n\n" + ChatViewModel.answerOnlyNote
        #expect(sent.hasSuffix(note))
        let result = String(sent.dropLast(note.count))
        let limit = ContextBudget.characters(tokens: ContextBudget(model: .gemma4_12b, listed: 0).toolResultTokens)
        #expect(result.count < limit + 100)
        #expect(result.contains("characters left out"))
        #expect(result.hasSuffix("<<<END WEB CONTENT 0a1b2c3d>>>"))
        // The chat keeps the whole result.
        let stored = try ChatViewModelTests.storedMessages(container).first { $0.role == .tool }
        #expect((stored?.content.count ?? 0) > 40_000)
    }

    /// A head-and-tail cut never splits a marker. When the head would cut
    /// the opener, the retained tail still has to be fenced as page data.
    @Test func aHeadAndTailCutKeepsMarkersWhole() {
        let content = String(repeating: "x", count: 64) + "<<<WEB CONTENT ab12>>>" + String(repeating: "y", count: 500)
            + "<<<END WEB CONTENT ab12>>>"
        let cut = ChatRequestBuilder.headAndTail(content, limit: 105)
        #expect(cut.hasPrefix(String(repeating: "x", count: 64) + "\n\u{2026}"))
        #expect(cut.hasSuffix("<<<END WEB CONTENT ab12>>>"))
        #expect(cut.contains("<<<WEB CONTENT ab12>>>"))
        #expect(cut.contains("characters left out"))
        #expect(ChatRequestBuilder.headAndTail("short", limit: 105) == "short")
    }

    // MARK: The repeat guard

    @Test func identicalCallsGetRemindersAt3_5And8AndAreNeverRefused() async throws {
        let same = { (id: String) in Self.search(id, query: "same") }
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [same("a1"), same("a2"), same("a3")]),
            .init(content: "", toolCalls: [same("b1"), same("b2"), same("b3")]),
            .init(content: "", toolCalls: [same("c1"), same("c2"), same("c3")]),
            .init(content: "From the page [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "Look it up")

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "From the page [1].")
        let results = try ChatViewModelTests.storedMessages(container).filter { $0.role == .tool }
        #expect(results.count == 9)
        #expect(results.allSatisfy { !$0.content.hasPrefix("Not run") })
        try #require(service.requests.count == 4)
        func reminders(_ request: Int) -> [Int] {
            let text = service.requests[request].turns.compactMap(\.content).joined()
            return ToolRoundGuard.reminderCounts.filter {
                text.contains(ToolRoundGuard.reminder(tool: "web_search", count: $0))
            }
        }
        #expect(reminders(1) == [3])
        #expect(reminders(2) == [3, 5])
        #expect(reminders(3) == [3, 5, 8])
        // Past the last reminder the session is a runaway: the model answers.
        #expect(service.requests[3].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
        let record = try Self.record(chat)
        ChatRecordTests.expectEachRequestExtendsTheLast(service, record)
        // Each reminder follows its round's last result, with its count (for
        // the chat's rows, which never read the note's text).
        #expect(results.map { record.reminderCount(after: $0.index) }
                == [nil, nil, 3, nil, nil, 5, nil, nil, 8])
    }

    /// The context usage lists the stored results the request sent shorter
    /// (here cut to head and tail), so a row can say so.
    @Test func theContextUsageListsResultsSentShorter() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("long")]),
            .init(content: "", toolCalls: [Self.search("short")]),
            .init(content: "Done [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: LongThenShortToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "Look it up")

        let results = try ChatViewModelTests.storedMessages(container).filter { $0.role == .tool }
        try #require(results.count == 2)
        #expect(service.requests[2].turns.contains { $0.content?.contains("characters left out") == true })
        #expect(chat.contextUsage?.shortenedResults == [results[0].index])
    }

    @Test func theRepeatChainCountsIdenticalCallsInARow() {
        var guardrail = ToolRoundGuard()
        let a = Self.search("1", query: "a")
        let b = Self.search("2", query: "b")
        #expect(guardrail.record(a) == nil)
        #expect(guardrail.record(a) == nil)
        #expect(guardrail.record(a) == 3)
        #expect(guardrail.record(b) == nil)
        #expect(guardrail.repeatChain == 1)
        // Argument order does not matter.
        let one = ToolCall(id: "x", name: "t", arguments: .object(["p": .integer(1), "q": .integer(2)]),
                           argumentsJSON: "{\"p\":1,\"q\":2}")
        let other = ToolCall(id: "y", name: "t", arguments: .object(["q": .integer(2), "p": .integer(1)]),
                             argumentsJSON: "{\"q\":2,\"p\":1}")
        _ = guardrail.record(one)
        _ = guardrail.record(other)
        #expect(guardrail.repeatChain == 2)
        guardrail.resetRepeats()
        #expect(guardrail.repeatChain == 0)
    }

    /// A change tool that returns something new is progress; the same result
    /// again, a failure, or another tool's plain refusal is not.
    @Test func aNewPlainResultIsProgress() {
        var guardrail = ToolRoundGuard()
        for week in 1...(ToolRoundGuard.maxIdleRounds + 2) {
            guardrail.record(ToolOutcome(content: "Added \u{201C}Standup \(week)\u{201D} to Calendar."), tool: "create_event")
            guardrail.endRound()
        }
        #expect(!guardrail.shouldEndToolUse)
        #expect(guardrail.idleRounds == 0)
        for round in 1...ToolRoundGuard.maxIdleRounds {
            guardrail.record(ToolOutcome(content: "Added \u{201C}Standup 1\u{201D} to Calendar."), tool: "create_event")
            guardrail.record(ToolOutcome(content: "Calendar is not allowed.",
                                         steps: [ChatStep(kind: .failed, detail: "Calendar is not allowed.")]),
                             tool: "create_event")
            // A web refusal with new text is not progress.
            guardrail.record(ToolOutcome(content: "You already searched for \u{201C}query \(round)\u{201D}."),
                             tool: "web_search")
            guardrail.endRound()
        }
        #expect(guardrail.shouldEndToolUse)
    }

    /// A calendar lookup is progress for an event it had not listed; a new
    /// range that finds the same events, or nothing, is not.
    @Test func aCalendarLookupIsProgressOnlyForNewEvents() {
        var guardrail = ToolRoundGuard()
        guardrail.record(ToolOutcome(content: "Events on Monday:\n- \u{201C}Standup\u{201D}: 9:00 (id: e1)"),
                         tool: "find_events")
        guardrail.endRound()
        #expect(guardrail.idleRounds == 0)
        for day in 1...ToolRoundGuard.maxIdleRounds {
            guardrail.record(ToolOutcome(content: "Events from Monday to day \(day):\n- \u{201C}Standup\u{201D}: 9:00 (id: e1)"),
                             tool: "find_events")
            guardrail.record(ToolOutcome(content: "No events on day \(day)."), tool: "find_events")
            guardrail.endRound()
        }
        #expect(guardrail.shouldEndToolUse)
    }

    // MARK: Bad arguments

    @Test func badArgumentsComeBackAsAResultTheModelCanFix() async throws {
        let bad = ToolCall(id: "bad", name: "web_search", arguments: .object(["query": .integer(5)]),
                           argumentsJSON: "{\"query\":5}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [bad]),
            .init(content: "", toolCalls: [Self.search("good")]),
            .init(content: "Found it [1]."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: ArgumentToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "Find it")

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "Found it [1].")
        let result = try #require(service.requests[1].turns.last?.content)
        // The pipeline's argument check (`ToolArguments`), before the tool runs.
        #expect(result.hasPrefix("web_search was not run: \"query\" must be a string."))
        #expect(chat.chatStats?.last?.toolCalls == 1)
    }

    // MARK: Busy chat

    @Test func aMessageSentWhileAnsweringWaitsAndIsSentNext() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "First."), .init(content: "Second.")])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "One"
        chat.send()
        #expect(chat.isGenerating)
        chat.draft = "Two"
        #expect(chat.canQueue)
        chat.send()
        #expect(chat.queuedMessages.map(\.text) == ["Two"])
        #expect(chat.draft.isEmpty)
        await chat.waitUntilIdle()

        #expect(chat.queuedMessages.isEmpty)
        #expect(chat.messages.map(\.content) == ["One", "First.", "Two", "Second."])
        #expect(service.requests.count == 2)
    }

    @Test func steerGoesIntoTheRunningAnswerAtItsNextStep() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("q1")]),
            .init(content: "Under $500: the Duo [1]."),
        ])
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        chat.draft = "Under $500 please"
        chat.send()
        let queued = try #require(chat.queuedMessages.first)
        chat.steer(queued.id)
        #expect(chat.queuedMessages.isEmpty)
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        #expect(service.requests[1].turns.last?.role == .user)
        #expect(service.requests[1].turns.last?.content == "Under $500 please")
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .user, .assistant])
        #expect(stored.map(\.isSteered) == [false, false, false, true, false])
        #expect(chat.messages.map(\.content).suffix(2) == ["Under $500 please", "Under $500: the Duo [1]."])
        ChatRecordTests.expectEachRequestExtendsTheLast(service, try Self.record(chat))
    }

    @Test func steerAfterTheLastStepIsSentNext() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "First."), .init(content: "Second.")])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "One"
        chat.send()
        chat.draft = "Two"
        chat.send()
        chat.steer(try #require(chat.queuedMessages.first).id)
        await chat.waitUntilIdle()

        #expect(chat.messages.map(\.content) == ["One", "First.", "Two", "Second."])
    }

    /// After Stop the person decides about the queue: the chat's next answer,
    /// ending by itself, never sends what was kept. The message the person
    /// sends goes first, one queued during that answer is still sent next,
    /// and the kept one waits for Edit, Steer now or Remove.
    @Test func aQueueKeptAfterStopIsNotSentByTheNextAnswer() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "A long answer", delay: .milliseconds(50)),
            .init(content: "Second.", delay: .milliseconds(100)),
            .init(content: "Third."),
            .init(content: "Fourth."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "One"
        chat.send()
        chat.draft = "Kept"
        chat.send()
        try await ChatPipelineTests.waitUntil { !service.requests.isEmpty }
        chat.stop()
        await chat.waitUntilIdle()
        #expect(chat.queuedMessages.map(\.text) == ["Kept"])

        chat.draft = "Two"
        chat.send()
        #expect(chat.isGenerating, "the person's new message goes first")
        chat.draft = "Queued"
        #expect(chat.canQueue)
        chat.send()
        await chat.waitUntilIdle()

        try #require(service.requests.count == 3)
        #expect(service.requests[1].turns.last?.content == "Two")
        #expect(service.requests[2].turns.last?.content == "Queued")
        #expect(!service.requests.flatMap(\.turns).contains { $0.content == "Kept" })
        #expect(chat.queuedMessages.map(\.text) == ["Kept"])
        // Steer now sends it.
        chat.steer(try #require(chat.queuedMessages.first).id)
        await chat.waitUntilIdle()
        try #require(service.requests.count == 4)
        #expect(service.requests[3].turns.last?.content == "Kept")
        #expect(chat.queuedMessages.isEmpty)
    }

    @Test func stopKeepsTheQueueWaiting() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "A long answer", delay: .milliseconds(50))])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "One"
        chat.send()
        chat.draft = "Two"
        chat.send()
        try await ChatPipelineTests.waitUntil { !service.requests.isEmpty }
        chat.stop()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 1)
        #expect(chat.queuedMessages.map(\.text) == ["Two"])
        // Sent when the person asks.
        chat.steer(try #require(chat.queuedMessages.first).id)
        await chat.waitUntilIdle()
        #expect(service.requests.count == 2)
        #expect(chat.queuedMessages.isEmpty)
    }

    /// A stopped chat's queue stays with that chat: queuing in another chat
    /// never sends it there, and it is back when its chat is opened again.
    @Test func aStoppedQueueNeverMovesIntoAnotherChat() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "A long answer", delay: .milliseconds(50)),
            .init(content: "B answer."),
            .init(content: "B again."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "In A"
        chat.send()
        let chatA = try #require(chat.selectedID)
        chat.draft = "Left in A"
        chat.send()
        try await ChatPipelineTests.waitUntil { !service.requests.isEmpty }
        chat.stop()
        await chat.waitUntilIdle()
        #expect(chat.queuedMessages.map(\.text) == ["Left in A"])

        chat.newChat()
        chat.draft = "In B"
        chat.send()
        let chatB = try #require(chat.selectedID)
        #expect(chatB != chatA)
        chat.draft = "Queued in B"
        #expect(chat.canQueue)
        chat.send()
        #expect(chat.queuedMessages.map(\.text) == ["Queued in B"])
        #expect(chat.queueConversationID == chatB)
        await chat.waitUntilIdle()

        #expect(service.requests.count == 3)
        #expect(chat.messages.map(\.content) == ["In B", "B answer.", "Queued in B", "B again."])
        #expect(!service.requests.flatMap(\.turns).contains { $0.content == "Left in A" })
        chat.select(chatA)
        #expect(chat.queuedMessages.map(\.text) == ["Left in A"])
        #expect(chat.queueConversationID == chatA)
    }

    /// A message steered into chat B's answer stays B's when the person
    /// opens chat A meanwhile: it is sent in B, and A's stopped queue is
    /// back once B's answer is done.
    @Test func aSteeredMessageStaysWithItsChatWhenAnotherOpens() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "A long answer", delay: .milliseconds(50)),
            .init(content: "B answer.", delay: .milliseconds(200)),
            .init(content: "B again."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "In A"
        chat.send()
        let chatA = try #require(chat.selectedID)
        chat.draft = "Left in A"
        chat.send()
        try await ChatPipelineTests.waitUntil { !service.requests.isEmpty }
        chat.stop()
        await chat.waitUntilIdle()

        chat.newChat()
        chat.draft = "In B"
        chat.send()
        let chatB = try #require(chat.selectedID)
        chat.draft = "Steer in B"
        chat.send()
        chat.steer(try #require(chat.queuedMessages.first).id)
        chat.select(chatA)
        #expect(chat.queuedMessages.isEmpty, "B's answer still owns the queue")
        await chat.waitUntilIdle()

        try #require(service.requests.count == 3)
        let sentInB = service.requests[2].turns.compactMap(\.content)
        #expect(sentInB.contains("Steer in B"))
        #expect(!service.requests.flatMap(\.turns).contains { $0.content == "Left in A" })
        #expect(chat.selectedID == chatA)
        #expect(chat.queuedMessages.map(\.text) == ["Left in A"])
        #expect(chat.queueConversationID == chatA)
        #expect(chatB != chatA)
    }

    /// Removing the last queued message keeps the chat's steered one its own:
    /// it is still sent in that chat when the answer ends.
    @Test func removingTheLastQueuedMessageKeepsASteeredOne() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "First.", delay: .milliseconds(200)),
            .init(content: "Second."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "One"
        chat.send()
        let chatID = try #require(chat.selectedID)
        chat.draft = "Two"
        chat.send()
        chat.steer(try #require(chat.queuedMessages.first).id)
        chat.draft = "Three"
        chat.send()
        chat.removeQueued(try #require(chat.queuedMessages.first).id)
        #expect(chat.queuedMessages.isEmpty)
        #expect(chat.queueConversationID == chatID, "the steered message still belongs here")
        await chat.waitUntilIdle()

        try #require(service.requests.count == 2)
        #expect(service.requests[1].turns.last?.content == "Two")
        #expect(chat.messages.map(\.content) == ["One", "First.", "Two", "Second."])
        #expect(chat.queuedMessages.isEmpty)
    }
}

/// `web_search` with a schema: `query` is a required string.
/// "long" gives a result over a quarter of Gemma's prompt (cut to head and
/// tail in requests); anything else a short one.
struct LongThenShortToolbox: ChatToolbox, ChatToolboxProvider {
    func systemPrompt(now: Date) -> String? { nil }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome {
        let long = call.arguments[string: "query"] == "long"
        return ToolOutcome(content: long ? String(repeating: "word ", count: 6_000) : "[1] A short page",
                           steps: [.search(call.arguments[string: "query"] ?? "", results: 1)],
                           citations: [ChatCitation(number: 1, url: URL(string: "https://short.example")!,
                                                    title: "A short page")])
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

struct ArgumentToolbox: ChatToolbox, ChatToolboxProvider {
    func systemPrompt(now: Date) -> String? { "Use the tools." }

    var definitions: [ToolDefinition] {
        [ToolDefinition(name: "web_search", description: "Search", parameters: .object([
            "type": .string("object"),
            "properties": .object(["query": .object(["type": .string("string")])]),
            "required": .array([.string("query")]),
        ]))]
    }

    func run(_ call: ToolCall) async -> ToolOutcome { await StubToolbox().run(call) }
    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}
