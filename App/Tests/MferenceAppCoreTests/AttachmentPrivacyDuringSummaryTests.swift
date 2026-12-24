#if DEBUG
import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Synchronization
import Testing

@MainActor
@Suite struct AttachmentPrivacyDuringSummaryTests {
    enum Change: CaseIterable, Sendable { case unchanged, enterPrivate, returnToRegular }

    /// Pause the automatic summary only, after the full answer request was
    /// built. A refused summary resumes the ordinary fallback path.
    private struct RefusedSummary: EngineServicing {
        let base = ScriptedEngineService(
            options: [.init(model: .gemma4_12b, availability: .ready, contextLength: 8_192)],
            replies: [.init(content: String(repeating: "Row. ", count: 850), chunk: 5_000),
                      .init(content: "Replacement.")])
        let armed = FakeEngineLatch()
        let started = FakeEngineLatch()
        let release = FakeEngineLatch()
        var status: EngineServiceStatus { base.status }
        func statusUpdates() -> AsyncStream<EngineServiceStatus> { base.statusUpdates() }
        func models() async -> [ModelOption] { await base.models() }
        func refreshCatalog() async { await base.refreshCatalog() }
        func load(_ model: AppModel) async throws { try await base.load(model) }
        func unload() async throws { try await base.unload() }
        func cancelActiveGeneration() async { await base.cancelActiveGeneration() }
        func shutdown() async { await base.shutdown() }

        func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
            guard armed.isOpen, ChatBudgetTests.isSummaryRequest(turns) else {
                return base.generate(model: model, turns: turns, options: options)
            }
            return GenerationStream { output in
                Task {
                    started.open()
                    do {
                        try await release.wait()
                        output.finish(throwing: EngineServiceError.requestTooLarge("Synthetic refusal."))
                    } catch { output.finish(throwing: error) }
                }
            }
        }
    }

    private final class Renders: Sendable {
        let total = Mutex(0)
        func tick() { total.withLock { $0 += 1 } }
        var count: Int { total.withLock { $0 } }
    }

    @Test(arguments: Change.allCases, [false, true])
    func revokedRenderCannotReturnWithTheFallback(_ change: Change, _ replacing: Bool) async throws {
        let defaults = UserDefaults.standard
        let isolated = !defaults.bool(forKey: DocumentCache.preference)
            && defaults.object(forKey: "documentCache.epoch") == nil
        try #require(isolated, "Use an isolated test profile without a saved document slot.")
        let service = RefusedSummary()
        defer { service.release.open() }
        let (chat, _) = try ChatPipelineTests.viewModel(service)
        chat.now = { ChatRecordTests.day1 }
        chat.refreshModels()
        try await ChatPipelineTests.waitUntil { chat.option(for: .gemma4_12b)?.contextLength == 8_192 }
        let thread = try chat.store.createConversation(model: .gemma4_12b)
        let text = String(repeating: "Packet row.\n", count: 1_280) + "folio-tail"
        let file = try chat.store.append(to: thread, role: .user, content: "Read this.") {
            $0.attachments = [.init(filename: "Packet.txt", kind: .document,
                                    byteCount: Int64(text.utf8.count), text: text)]
        }
        try chat.store.append(to: thread, role: .assistant, content: "Ready.")
        chat.select(thread.id)
        await ChatPipelineTests.ask(chat, "Describe the contents.")
        let initial = try #require(chat.chatRecords[thread.id]?.lastRequest?.document)
        try #require(!service.started.isOpen && service.base.requests.count == 1)
        let question = "What is the last line?"
        if replacing {
            try chat.store.append(to: thread, role: .user, content: question)
            try chat.store.append(to: thread, role: .assistant, content: "Old answer.")
        }
        let renders = Renders()
        service.armed.open()
        try await ChatRequestBuilder.$didRenderAttachment.withValue({ renders.tick() }) {
            if replacing {
                chat.regenerate()
            } else {
                chat.draft = question
                chat.send()
            }
            try await ChatPipelineTests.waitUntil { service.started.isOpen || !chat.isGenerating }
            try #require(service.started.isOpen && chat.isSummarizing)
            try #require(chat.store.isRetrying(thread.id) == replacing)
            try #require(chat.chatRecords[thread.id]?.lastRequest?.document == initial)
            if change != .unchanged {
                chat.setPrivate(true)
                try #require(thread.isPrivate && chat.chatRecords[thread.id]?.lastRequest?.document == nil)
                if change == .returnToRegular { chat.setPrivate(false) }
            }
            let before = renders.count
            service.release.open()
            await chat.waitUntilIdle()
            #expect(renders.count - before == (change == .unchanged ? 0 : 1))
        }
        let sent = service.base.requests
        try #require(sent.count == 2)
        let original = try #require(sent[0].turns.first { $0.role == .user }?.content)
        let actual = try #require(sent[1].turns.first { $0.role == .user }?.content)
        #expect(actual.utf8.elementsEqual(original.utf8) && actual.contains("folio-tail"))
        #expect(file.attachments.first?.text == text)
        #expect(sent[1].options.documentTicket == nil && sent[1].options.qwenPagingScope == nil)
        let record = try #require(chat.chatRecords[thread.id])
        #expect(record.summary == nil && !chat.store.isRetrying(thread.id))
        #expect(thread.isPrivate == (change == .enterPrivate))
        #expect(record.lastRequest?.document == (thread.isPrivate ? nil : initial))
        #expect(chat.messages.last?.content == "Replacement.")
        #expect(!thread.orderedMessages.contains { $0.content == "Old answer." })
    }
}
#endif
