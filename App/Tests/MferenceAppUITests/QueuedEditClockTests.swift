#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import class MferenceEngine.FakeEngineLatch
import Observation
import Testing

@MainActor
@Suite struct QueuedEditClockTests {
    nonisolated static let summary = "## Requests\n- sort the folders\n## Answers and decisions\n- none\n"
        + "## Facts and numbers found\n- none\n## Files and pages used\n- none\n## Open questions\n- none"

    // Hold the scripted second answer until Stop. The unconsumed suffix must never enter history.
    private struct Paused: EngineServicing {
        let base: ScriptedEngineService
        let latch = FakeEngineLatch()
        var status: EngineServiceStatus { base.status }
        func statusUpdates() -> AsyncStream<EngineServiceStatus> { base.statusUpdates() }
        func models() async -> [ModelOption] { await base.models() }
        func refreshCatalog() async { await base.refreshCatalog() }
        func load(_ model: AppModel) async throws { try await base.load(model) }
        func unload() async throws { try await base.unload() }
        func cancelActiveGeneration() async { await base.cancelActiveGeneration() }
        func shutdown() async { await base.shutdown() }

        func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
            let stream = base.generate(model: model, turns: turns, options: options)
            return GenerationStream { out in
                Task {
                    do {
                        for try await update in stream {
                            try Task.checkCancellation()
                            out.yield(update)
                            if case .content("Partial.") = update { try await latch.wait() }
                        }
                        out.finish()
                    } catch { out.finish(throwing: error) }
                }
            }
        }
    }

    @Test(.timeLimit(.minutes(1)), arguments: AppModel.engineModels)
    func stoppedAnswerThenEditedQueueRetainsOneClock(_ model: AppModel) async throws {
        let sent = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let later = try #require(AppleChangeTools.dateTime("2031-04-19T00:05"))
        let clock = ChatSystemPrompt.dateNote(now: sent)
        let tomorrow = ChatSystemPrompt.dateNote(now: later)
        try #require(clock != tomorrow)
        if let zone = ProcessInfo.processInfo.environment["CLOCK63_ZONE"] {
            let expected = try #require(TimeZone(identifier: zone))
            try #require(AppleChangeTools.dateTime("2031-04-18T23:55", timeZone: expected) == sent)
            try #require(AppleChangeTools.dateTime("2031-04-19T00:05", timeZone: expected) == later)
            let utc = try #require(TimeZone(secondsFromGMT: 0))
            try #require(AppleChangeTools.dateTime("2031-04-18T23:55", timeZone: utc) != sent)
        }
        let engine = ScriptedEngineService(replies: [
            .init(content: "Ready."), .init(content: "Partial.UNCONSUMED", chunk: 8),
            .init(content: Self.summary), .init(content: "Answer."), .init(content: "Replacement."),
            .init(content: "Next.")
        ])
        let service = Paused(base: engine)
        defer { service.latch.open() }
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: service, store: store, defaultModel: { model })
        let live = LiveChatHarness(chat: chat)
        chat.now = { sent }
        chat.newChat(isPrivate: true)
        chat.draft = "Sort the folders."
        chat.send()
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        chat.draft = "Continue."
        chat.send()
        chat.draft = "UNSENT"
        try #require(live.enqueue(chat.draft))
        let queued = try #require(live.queued.first)
        let progress = Observations { @MainActor in chat.streaming?.content == "Partial." || !chat.isGenerating }
        for await ready in progress where ready { break }
        try #require(chat.streaming?.content == "Partial." && chat.isGenerating)
        chat.stop()
        await chat.waitUntilIdle()
        try #require(chat.messages.last?.finish == .cancelled && chat.messages.last?.content == "Partial.")
        try #require(engine.requests.count == 2 && live.queued.map(\.id) == [queued.id])
        try #require(engine.requests[1].turns.last?.content == "Continue.")
        chat.summarizeNow()
        await chat.waitUntilIdle()
        try #require(chat.errorMessage == nil && engine.requests.count == 3)
        try #require(chat.chatRecords[id]?.summary?.through == 1)
        #expect(engine.requests[2].turns.dropFirst().dropLast().compactMap(\.content)
                == ["Sort the folders.\n\n" + clock, "Ready."])
        let returned = try #require(live.edit(queued.id))
        try #require(returned == "UNSENT" && live.queued.isEmpty)
        let edited = "What date is tomorrow?"
        chat.draft = QueuedChatMessage.draftAfterEditing(returned, current: chat.draft)
            .replacingOccurrences(of: returned, with: edited)
        chat.send()
        await chat.waitUntilIdle()

        try #require(chat.errorMessage == nil && engine.requests.count == 4)
        let request = engine.requests[3]
        try #require(request.model == model && request.options.tools.isEmpty)
        try #require(request.turns.map(\.role) == [.system, .user, .user, .assistant, .user])
        #expect(request.turns[1].content == ChatRequestBuilder.summaryTurn(Self.summary))
        #expect(request.turns.suffix(3).compactMap(\.content) == ["Continue.", "Partial.", edited + "\n\n" + clock])
        #expect(chat.chatRecords[id]?.notes[4] == [clock])
        #expect(chat.messages.map(\.content) == ["Sort the folders.", "Ready.", "Continue.", "Partial.", edited, "Answer."])

        chat.now = { later }
        chat.regenerate()
        await chat.waitUntilIdle()
        try #require(engine.requests.count == 5 && chat.messages.last?.content == "Replacement.")
        let retry = engine.requests[4].turns
        #expect(retry == request.turns)
        chat.draft = "What day is it now?"
        chat.send()
        await chat.waitUntilIdle()
        try #require(engine.requests.count == 6 && chat.errorMessage == nil)
        let next = engine.requests[5].turns
        #expect(Array(next.prefix(retry.count)) == retry)
        #expect(next.suffix(2).compactMap(\.content) == ["Replacement.", "What day is it now?\n\n" + tomorrow])
        #expect(ChatRecord.extends(next, retry))
        #expect(chat.chatRecords[id]?.rewrites.contains(ChatRecord.unexplained) == false)
        for call in engine.requests {
            #expect(!call.turns.contains { $0.content?.contains("UNSENT") == true || $0.content?.contains("UNCONSUMED") == true })
        }
    }

    @Test func automaticOverflowRetryRecoversTheCurrentQuestionClock() async throws {
        let day = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let clock = ChatSystemPrompt.dateNote(now: day)
        let engine = ScriptedEngineService(replies: [
            .init(content: String(repeating: "a", count: 1_500)),
            .init(content: String(repeating: "b", count: 1_500)),
            .init(content: "", error: .requestTooLarge("Synthetic overflow")),
            .init(content: Self.summary), .init(content: "Complete.")
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store)
        chat.now = { day }
        chat.newChat(isPrivate: true)
        for question in ["Sort the folders.", "Continue.", "What date is tomorrow?"] {
            chat.draft = question
            chat.send()
            await chat.waitUntilIdle()
        }
        let id = try #require(chat.selectedID)
        try #require(engine.requests.count == 5 && chat.messages.last?.content == "Complete.")
        let before = engine.requests[2].turns
        let after = engine.requests[4].turns
        try #require(chat.chatRecords[id]?.summary?.through == 1 && after.count == 5)
        #expect(before.last?.content == "What date is tomorrow?")
        #expect(after[2].content == "Continue.")
        #expect(after.last?.content == "What date is tomorrow?\n\n" + clock)
        #expect(chat.chatRecords[id]?.notes[4] == [clock])
    }

    @Test(arguments: [false, true])
    func restoredSummaryIgnoresLiteralClocksAndIndexesOnlyPlainFileTurns(_ dated: Bool) throws {
        let day = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let clock = ChatSystemPrompt.dateNote(now: day)
        let model = AppModel.gemma4_12b
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = try store.createConversation(model: model, now: day)
        let first = try store.append(to: chat, role: .user, content: "Start.", now: day)
        try store.append(to: chat, role: .assistant, content: "Ready.", now: day)
        let base = ChatSystemPrompt.base(model: model)
        var original = ChatRecord()
        original.prepare(base: base, tools: nil, memory: nil, context: [], date: clock, anchor: first.index)
        original.summarize(Self.summary, through: 1)
        var record = try #require(ChatRecord.restored(from: original.saved, lastIndex: 1))
        try #require(record.summary?.through == 1 && record.knownDate == clock && record.notes.isEmpty)
        let text = clock + "\n(Today is Saturday, April 19, 2031.)\n2031-04-18T23:55-07:00\n"
            + String(repeating: "Cafe\u{301} & schedule\n", count: 600)
        let question = dated ? "Has the deadline passed as of today?" : "Read the schedule."
        let file = try store.append(to: chat, role: .user, content: question, now: day) {
            $0.attachments = [.init(filename: "schedule.txt", kind: .document, byteCount: Int64(text.utf8.count), text: text)]
        }
        let bytes = try #require(file.attachmentsJSON)
        let anchor = ChatSystemPrompt.dateAnchor(for: file)
        try #require((anchor != nil) == dated)
        record.prepare(base: base, tools: nil, memory: nil, context: [], date: clock, anchor: anchor)
        let budget = ContextBudget(model: model, listed: 32_768)
        func build() -> ChatRequestBuilder.Request {
            ChatRequestBuilder.request(messages: chat.orderedMessages, record: record, model: model,
                                       seesImages: false, budget: budget, characters: budget.characters)
        }
        let request = build()
        let expected = ChatAttachment.modelContent(message: question, attachments: file.attachments, budget: 32_000)
            + (dated ? "\n\n" + clock : "")
        let rendered = try #require(request.turns.last?.content)
        #expect(rendered.utf8.elementsEqual(expected.utf8))
        let truncated = request.turns.contains(where: \.hasPartialFileText)
        #expect(!truncated)
        if dated {
            #expect(request.document == nil)
            #expect(record.notes[file.index] == [clock])
        } else {
            #expect(request.document?.message == file.id && request.document?.position == 2)
            #expect(record.notes[file.index] == nil)
        }
        record.sent(turns: request.turns, tools: [], document: request.document)
        try store.append(to: chat, role: .assistant, content: "Done.", now: day)
        let pasted = "Read this.\n\n> Friday, April 18, 2031\n> " + clock
        let quoted = try store.append(to: chat, role: .user, content: pasted, now: day)
        try #require(ChatSystemPrompt.dateAnchor(for: quoted) == nil)
        record.prepare(base: base, tools: nil, memory: nil, context: [], date: clock,
                       anchor: ChatSystemPrompt.dateAnchor(for: quoted))
        try store.append(to: chat, role: .assistant, content: "Read.", now: day)
        let next = try store.append(to: chat, role: .user, content: "What date is tomorrow?", now: day)
        record.prepare(base: base, tools: nil, memory: nil, context: [], date: clock,
                       anchor: ChatSystemPrompt.dateAnchor(for: next))
        let again = ChatRequestBuilder.$didRenderAttachment.withValue({
            if !dated { Issue.record("The unchanged unannotated document should hit its index.") }
        }) { build() }
        try #require(again.turns.count == 7)
        #expect(again.turns[2].content.map { $0.utf8.elementsEqual(rendered.utf8) } == true)
        #expect(again.turns[4].content == pasted && record.notes[quoted.index] == nil)
        #expect(again.turns[6].content == next.content + (dated ? "" : "\n\n" + clock))
        #expect(again.document == request.document)
        #expect(ChatRecord.extends(again.turns, request.turns))
        #expect(file.content == question && file.attachmentsJSON == bytes)
    }
}
#endif
