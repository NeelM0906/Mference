import Foundation
import Mference
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Synchronization
import Testing

private final class PressureFixture: Sendable {
    private struct State {
        var level: MemoryPressureLevel = .normal
        var callback: (@Sendable (MemoryPressureLevel) -> Void)?
    }
    private let state = Mutex(State())
    var handler: (@Sendable (MemoryPressureLevel) -> Void)? { state.withLock { $0.callback } }

    func send(_ level: MemoryPressureLevel) {
        let current = state.withLock { s in s.level = level; return s.callback }
        current?(level)
    }

    func service(_ script: FakeEngineScript, journal: FakeEngineJournal) -> EngineService {
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal, defaultScript: script)
        return EngineService(discover: { AppServices.fakeCatalog([.gemma4_12b]) },
                             makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: 16 << 30, watchPressure: { [self] handler in
            let level = state.withLock { s in s.callback = handler; return s.level }
            handler(level)
            return { [self] in state.withLock { $0.callback = nil } }
        })
    }
}

@Suite @MainActor struct GenerationPressureTests {
    enum FileOverlap: Sendable, Equatable { case normal, duringTranscription, waitingForChat }

    @Test(arguments: [FileOverlap.normal, .duringTranscription, .waitingForChat])
    func gemmaAndFileTranscriptShareOneHost(_ overlap: FileOverlap) async throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let probe = PressureFixture() // 16 GiB, Gemma only
        let journal = FakeEngineJournal()
        let gate = FakeEngineLatch(), reached = FakeEngineLatch()
        defer { gate.open() }
        let partial = "{\"summary\":[\"Bring"
        let tail = " the slides.\"],\"todos\":[]}"
        let service = probe.service(.init(events: [.content(partial), .content(tail)],
                                          holdAfterEvents: 1, holdReached: reached, holdGate: gate),
                                    journal: journal)
        let (chat, container) = try ChatPipelineTests.viewModel(service)
        let speech = FakeSpeechService(recordingsRoot: root, stepped: true)
        let notes = NoteStore(container: container, attachments: .temporary(), speech: speech)
        let files = FileTranscriptionQueue(speech: speech, writer: notes)
        let summaries = MeetingSummaries(engine: service, summarizer: MeetingSummarizer(
            engine: service, prompt: try MeetingSummaryPrompt.load()), assistant: nil, writer: notes, todos: nil)
        files.afterTranscript = { summaries.summarize($0) }
        let text = "Bring the slides."
        let segment = TranscriptSegment(track: .file, start: 0, end: 4, speakerID: SpeakerInfo.othersID,
                                        text: text, isFinal: true)
        speech.setFileResult(.success(TranscriptResult(segments: [segment], speakers: [.others], duration: 4)),
                             forFileNamed: "slides.m4a")
        let ids = await files.add([root.appending(path: "slides.m4a")],
                                  options: FileImportOptions(keepAudio: false, summarize: true))
        let id = try #require(ids.first)
        let model = AppModel.gemma4_12b.modelID
        func starts() -> Int { journal.entries.filter { $0 == .generationStarted(model) }.count }
        try #require(speech.advance()) // queued
        try #require(speech.advance()) // started
        try await ChatPipelineTests.waitUntil { files.rows.first?.phase == .running }
        chat.draft = "Return a JSON summary with a todos array for this reminder. Bring the slides."
        chat.send()
        try await ChatPipelineTests.waitUntil { reached.isOpen && chat.streaming?.content == partial }
        chat.draft = "Keep this unsent"
        try #require(speech.advance()) // progress
        try await ChatPipelineTests.waitUntil { files.rows.first?.fraction == 0.5 }
        #expect(service.status.isGenerating && files.isBusy)
        if overlap == .duringTranscription {
            probe.send(.warning)
            try await ChatPipelineTests.waitUntil { !chat.isGenerating }
            #expect(files.isBusy)
        }
        try #require(speech.advance()) // finished, now allowed to enqueue a summary
        try await ChatPipelineTests.waitUntil { files.rows.first?.phase == .done }
        let recording = try #require(try notes.note(id: id)?.recording)
        #expect(recording.transcriptionState == .done)
        #expect(recording.segments.map(\.text) == [text])
        if overlap != .duringTranscription {
            try await ChatPipelineTests.waitUntil { summaries.status(for: id) == .waitingForChat }
            #expect(service.status.queuedRequests == 0)
            #expect(starts() == 1)
            if overlap == .waitingForChat { probe.send(.warning) }
        }
        gate.open()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating }
        await chat.waitUntilIdle()
        await files.waitUntilIdle()
        if overlap == .normal {
            #expect(chat.errorMessage == nil)
            #expect(chat.messages.last?.content == partial + tail)
        } else {
            try await ChatPipelineTests.waitUntil { recording.summaryState == .failed }
            await summaries.waitUntilIdle()
            #expect(starts() == 1)
            #expect(journal.entries.contains(.generationCancelled(model)))
            #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
            #expect(chat.canRetryAfterError)
            let last = try #require(try ChatViewModelTests.storedMessages(container).last)
            #expect(last.content == partial && last.finish == .failed)
            #expect(recording.segments.map(\.text) == [text])
            #expect(recording.summaryDigestRawValue == nil)
            probe.send(.normal)
            #expect(summaries.resumePending().isEmpty)
            summaries.retry(id)
        }
        try await ChatPipelineTests.waitUntil { recording.summaryState == .written }
        await summaries.waitUntilIdle()
        #expect(summaries.status(for: id) == .written)
        #expect(try notes.notes(in: .all).map(\.id) == [id])
        #expect(recording.segments.map(\.text) == [text])
        #expect(recording.summaryDigestRawValue != nil)
        #expect(notes.summaryText(in: id)?.contains("Bring the slides") == true)
        let imports = speech.calls.filter {
            if case .transcribeFile = $0 { return true }
            return false
        }
        #expect(imports.count == 1)
        #expect(chat.draft == "Keep this unsent")
        #expect(starts() == 2)
        #expect(journal.entries.filter { $0 == .loadStarted(model) }.count == 1)
        #expect(journal.maxConcurrentGenerations == 1)
        #expect(journal.maxLiveModels == 1)
        #expect(probe.handler == nil)
        await service.shutdown()
    }

    @Test(arguments: [0, 1], [MemoryPressureLevel.warning, .critical])
    func interruptionBeforeOrDuringText(_ count: Int, _ level: MemoryPressureLevel) async throws {
        let probe = PressureFixture()
        let journal = FakeEngineJournal()
        let gate = FakeEngineLatch()
        let reached = FakeEngineLatch()
        let script = FakeEngineScript(events: [.content("Partial"), .content(" answer")],
                                      holdAfterEvents: count, holdReached: reached, holdGate: gate)
        let service = probe.service(script, journal: journal)
        let (chat, container) = try ChatPipelineTests.viewModel(service)
        chat.draft = "Describe the result"
        chat.send()
        try await reached.wait()
        if count > 0 { try await ChatPipelineTests.waitUntil { chat.streaming?.content == "Partial" } }
        let oldHandler = probe.handler
        chat.draft = "Keep this unsent"
        probe.send(level)
        probe.send(.normal)
        gate.open()
        await chat.waitUntilIdle()
        let rows = try ChatViewModelTests.storedMessages(container)
        #expect(rows.first?.content == "Describe the result")
        if count > 0 {
            #expect(rows.last?.content == "Partial")
            #expect(rows.last?.finish == ChatFinish.failed)
        } else {
            #expect(rows.allSatisfy { $0.content != "Partial answer" })
        }
        #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        #expect(chat.canRetryAfterError)
        #expect(chat.draft == "Keep this unsent")
        #expect(journal.entries.contains(.generationCancelled(AppModel.gemma4_12b.modelID)))
        #expect(journal.entries.filter { $0 == .generationStarted(AppModel.gemma4_12b.modelID) }.count == 1)
        #expect(probe.handler == nil)
        oldHandler?(.critical)
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "Partial answer")
        #expect(journal.maxConcurrentGenerations == 1)
        #expect(journal.entries.filter { $0 == .generationStarted(AppModel.gemma4_12b.modelID) }.count == 2)
        await service.shutdown()
    }

    @Test func existingWarningHoldsTheQueue() async throws {
        let probe = PressureFixture()
        let journal = FakeEngineJournal()
        probe.send(.warning)
        let service = probe.service(FakeEngineScript(), journal: journal)
        let (chat, _) = try ChatPipelineTests.viewModel(service)
        chat.draft = "First request"
        chat.send()
        chat.draft = "Leave queued"
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        #expect(!journal.entries.contains(.generationStarted(AppModel.gemma4_12b.modelID)))
        #expect(chat.queuedMessages.count == 1)
        await service.shutdown()
    }

    @Test func explicitStopDoesNotBecomeAWarning() async throws {
        let probe = PressureFixture()
        let journal = FakeEngineJournal()
        let gate = FakeEngineLatch()
        let reached = FakeEngineLatch()
        let service = probe.service(.init(events: [.content("First"), .content(" second")],
                                          holdAfterEvents: 1, holdReached: reached, holdGate: gate),
                                    journal: journal)
        let (chat, container) = try ChatPipelineTests.viewModel(service)
        chat.draft = "Begin"
        chat.send()
        try await reached.wait()
        try await ChatPipelineTests.waitUntil { chat.streaming?.content == "First" }
        chat.stop()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == nil)
        #expect(try ChatViewModelTests.storedMessages(container).last?.finish == ChatFinish.cancelled)
        // Chat cancellation may return before the host finishes draining.
        // Check cleanup before shutdown, which itself cancels active work.
        try await ChatPipelineTests.waitUntil { probe.handler == nil }
        #expect(journal.entries.contains(.generationCancelled(AppModel.gemma4_12b.modelID)))
        await service.shutdown()
    }

    @Test func pressureInAutomaticSummaryDoesNotLaunchTheAnswer() async throws {
        let service = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 8_192)],
            fallback: .init(content: String(repeating: "a", count: 4_000)),
            chooser: { turns, _ in
                ChatBudgetTests.isSummaryRequest(turns) ? .init(content: "", error: .pressureInterruption) : nil
            })
        let (chat, _) = try await ChatBudgetTests.chat(service)
        for i in 1...6 {
            await ChatBudgetTests.ask(chat, "Question \(i)")
            if service.requests.contains(where: { ChatBudgetTests.isSummaryRequest($0.turns) }) { break }
        }
        let last = try #require(service.requests.last)
        #expect(ChatBudgetTests.isSummaryRequest(last.turns))
        #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        #expect(chat.canRetryAfterError)
        #expect(try ChatBudgetTests.record(chat).summary == nil)
    }

    @Test func explicitRetryAfterPressureNeverRepeatsASettledWrite() async throws {
        let notes = NoteStore(container: try AppModelContainer.inMemory(), attachments: .temporary(),
                              speech: UnavailableSpeechService())
        func create(_ id: String) -> ToolCall {
            ToolCall(id: id, name: "create_note",
                     arguments: .object(["title": .string("Groceries"), "text": .string("Eggs")]),
                     argumentsJSON: #"{"title":"Groceries","text":"Eggs"}"#)
        }
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [create("n1")]),
            .init(content: "Wrong status", error: .pressureInterruption),
            .init(content: "", toolCalls: [create("n2")]),
            .init(content: "Rewritten.")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(service, plugins: [NoteChangePlugin(notes: notes)])
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Create a note titled Groceries with text Eggs"
        chat.send()
        func drain() async throws {
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            if !chat.toolApprovals.pending.isEmpty {
                chat.stop()
                Issue.record("Unexpected approval during note creation or retry")
            }
            await chat.waitUntilIdle()
        }
        try await drain()
        let rows = try ChatViewModelTests.storedMessages(container)
        let result = try #require(rows.first { $0.role == .tool && $0.toolCallID == "n1" })
        let receipt = "Created the note “Groceries” in Notes."
        #expect(result.finishRawValue == ChatAction.settled.rawValue)
        #expect(result.content == receipt)
        let saved = try notes.notes(in: .all)
        #expect(saved.map(\.title) == ["Groceries"])
        let note = try #require(saved.first)
        #expect(notes.document(of: note).plainText == "Groceries\nEggs")
        let revision = notes.revision
        #expect(service.requests.count == 2)
        #expect(chat.messages.last?.content == receipt)
        #expect(rows.last?.finish == ChatFinish.failed)
        #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        #expect(chat.canRetryAfterError)
        chat.regenerate()
        try await drain()
        // Definitions stay in the prefix. A second call must actually be refused.
        let after = try ChatViewModelTests.storedMessages(container)
        let tools = after.filter { $0.role == .tool }
        #expect(tools.count == 2)
        #expect(tools.first?.id == result.id)
        #expect(tools.first?.finishRawValue == ChatAction.settled.rawValue)
        #expect(tools.first?.content == receipt)
        #expect(tools.last?.toolCallID == "n2")
        #expect(tools.last?.content == ChatViewModel.notRunNote)
        #expect(notes.revision == revision)
        #expect(try notes.notes(in: .all).map(\.title) == ["Groceries"])
        #expect(service.requests.count == 4)
        #expect(chat.messages.last?.content == "Rewritten.")
        #expect(chat.errorMessage == nil)
    }
}
