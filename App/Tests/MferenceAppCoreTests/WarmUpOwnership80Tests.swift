#if DEBUG
import Foundation
import MferenceEngine
import Synchronization
import Testing
@testable import MferenceAppCore

@Suite struct WarmUpOwnership80Tests {
    // Opening the load gate alone does not prove the MainActor has caught the
    // error. The exception's last release signals that its consumer finished.
    private final class Completion: Sendable {
        let finished: FakeEngineLatch
        init(_ finished: FakeEngineLatch) { self.finished = finished }
        deinit { finished.open() }
    }
    private struct LateFailure: LocalizedError {
        let completion: Completion
        var errorDescription: String? { "Synthetic first load failed." }
    }

    private final class Service: EngineServicing {
        let base = ScriptedEngineService()
        let first = Mutex(true)
        let loading = FakeEngineLatch()
        let release = FakeEngineLatch()
        let caught = FakeEngineLatch()
        let answering = FakeEngineLatch()
        let answer = FakeEngineLatch()
        var status: EngineServiceStatus { base.status }
        func statusUpdates() -> AsyncStream<EngineServiceStatus> { base.statusUpdates() }
        func models() async -> [ModelOption] { await base.models() }
        func refreshCatalog() async {}
        func unload() async throws {}
        func shutdown() async {}
        func cancelActiveGeneration() async {}
        func load(_ model: AppModel) async throws {
            let shouldFail = first.withLock { value in
                defer { value = false }
                return value
            }
            guard shouldFail else { return }
            loading.open()
            try await release.wait()
            throw LateFailure(completion: Completion(caught))
        }
        func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
            GenerationStream { [self] channel in
                Task { [self] in
                    do {
                        answering.open()
                        try await answer.wait()
                        try Task.checkCancellation()
                        for try await event in base.generate(model: model, turns: turns, options: options) {
                            channel.yield(event)
                        }
                        channel.finish()
                    } catch { channel.finish(throwing: error) }
                }
            }
        }
    }

    @MainActor @Test(arguments: ["current", "chat", "return", "switch", "busy", "queue", "stop"])
    func onlyTheCurrentWarmUpOwnsItsFailure(_ path: String) async throws {
        let engine = Service()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let a = try store.createConversation(model: .gemma4_12b)
        let b = try store.createConversation(model: .gemma4_12b)
        let chat = ChatViewModel(service: engine, store: store)
        chat.start()
        defer { engine.release.open(); engine.answer.open(); chat.stopObserving() }
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        chat.select(a.id)
        try await ChatPipelineTests.waitUntil { engine.loading.isOpen }
        if path == "chat" || path == "return" {
            chat.select(b.id)
            if path == "return" { chat.select(a.id) }
        } else if path == "switch" || path == "queue" || path == "stop" {
            chat.selectModel(.minicpm5_15b)
            try #require(chat.model == .minicpm5_15b)
        }
        var queued: UUID?
        if path == "busy" {
            engine.base.enqueue(.init(content: "", error: .busy))
            engine.answer.open()
            await ChatPipelineTests.ask(chat, "Check this first.")
            try #require(chat.errorMessage == EngineServiceError.busy.userMessage && chat.canRetryAfterError)
        } else if path == "queue" || path == "stop" {
            chat.draft = "First question"
            chat.send()
            try await ChatPipelineTests.waitUntil { engine.answering.isOpen }
            chat.draft = "Second question"
            chat.send()
            queued = try #require(chat.queuedMessages.first?.id)
            if path == "stop" { chat.stop(); await chat.waitUntilIdle() }
        }
        chat.draft = "Keep this unsent."
        engine.release.open()
        try await ChatPipelineTests.waitUntil { engine.caught.isOpen }
        if path == "current" {
            #expect(chat.errorMessage?.contains("Synthetic first load failed.") == true)
            #expect(!chat.canRetryAfterError)
        } else if path == "busy" {
            #expect(chat.errorMessage == EngineServiceError.busy.userMessage && chat.canRetryAfterError)
        } else {
            #expect(chat.errorMessage == nil && !chat.canRetryAfterError)
        }
        engine.answer.open()
        if path == "stop" {
            try #require(chat.draft == "Keep this unsent.")
            chat.draft = "Independent question"
            chat.send()
        }
        await chat.waitUntilIdle()
        if path == "queue" || path == "stop" {
            let users = a.orderedMessages.filter { $0.role == .user }.map(\.content)
            #expect(users == ["First question", path == "stop" ? "Independent question" : "Second question"])
            let id = try #require(queued)
            #expect(chat.queuedMessages.map(\.id) == (path == "stop" ? [id] : []))
            #expect(engine.base.requests.allSatisfy { $0.model == .minicpm5_15b })
        }
        if path != "stop" { #expect(chat.draft == "Keep this unsent.") }
    }
}
#endif
