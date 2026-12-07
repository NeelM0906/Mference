#if DEBUG
import Foundation
import Synchronization

/// An `EngineServicing` that plays back scripted answers, for previews,
/// snapshots and view-model tests that need several different rounds (a tool
/// call, then an answer). It loads no model and touches no network. Tests of
/// the real service path use `EngineService` over `FakeEngineBackend`.
/// Debug builds only: it never ships in the release app.
public final class ScriptedEngineService: EngineServicing {
    /// One scripted generation.
    public struct Reply: Sendable {
        public var updates: [GenerationUpdate]
        /// Thrown after `updates` instead of completing.
        public var error: EngineServiceError?
        /// Pause before each update (simulated decode speed).
        public var delay: Duration

        public init(content: String, reasoning: String? = nil, toolCalls: [ToolCall] = [],
                    chunk: Int = 6, delay: Duration = .zero, error: EngineServiceError? = nil) {
            var updates: [GenerationUpdate] = [.prepared(promptTokens: 1)]
            if let reasoning { updates += Self.chunks(reasoning, size: chunk).map(GenerationUpdate.reasoning) }
            updates += Self.chunks(content, size: chunk).map(GenerationUpdate.content)
            updates += toolCalls.map(GenerationUpdate.toolCall)
            if error == nil {
                updates.append(.completed(GenerationSummary(
                    content: content, reasoning: reasoning, toolCalls: toolCalls,
                    finish: toolCalls.isEmpty ? .stop : .toolCalls,
                    promptTokens: 1, completionTokens: updates.count)))
            }
            self.updates = updates
            self.error = error
            self.delay = delay
        }

        static func chunks(_ text: String, size: Int) -> [String] {
            guard size > 0, !text.isEmpty else { return text.isEmpty ? [] : [text] }
            var result: [String] = []
            var index = text.startIndex
            while index < text.endIndex {
                let end = text.index(index, offsetBy: size, limitedBy: text.endIndex) ?? text.endIndex
                result.append(String(text[index..<end]))
                index = end
            }
            return result
        }
    }

    private struct State {
        var options: [ModelOption]
        var status: EngineServiceStatus
        var replies: [Reply]
        var fallback: Reply
        /// Models whose load fails with this message (`.loadFailed`).
        var loadFailures: [AppModel: String]
        /// How long a generation spends loading a model that is not resident,
        /// with the status `.loading` meanwhile, like the real engine.
        var loadDelays: [AppModel: Duration] = [:]
        var requests: [(model: AppModel, turns: [ChatTurn], options: GenerationOptions)] = []
        var subscribers: [UUID: AsyncStream<EngineServiceStatus>.Continuation] = [:]
    }

    private let state: Mutex<State>
    /// Picks the reply from the request (history and options) before the
    /// queue is used (the UI harness matches on the last user message); nil
    /// falls through.
    private let chooser: (@Sendable ([ChatTurn], GenerationOptions) -> Reply?)?
    private let recordsRequests: Bool

    /// `options` defaults to every model ready; `replies` play in order, then
    /// `fallback` repeats. `chooser`, when given, answers first.
    /// `loadFailures` makes those models' loads, and their generations, fail
    /// with the message. `loadDelays` makes a generation on a model that is
    /// not resident load it first, for that long. `recordsRequests: false`
    /// keeps no history of requests (a long-running UI harness session).
    public init(options: [ModelOption]? = nil, status: EngineServiceStatus = .empty,
                replies: [Reply] = [], fallback: Reply = Reply(content: "Hello from a scripted model."),
                loadFailures: [AppModel: String] = [:], loadDelays: [AppModel: Duration] = [:],
                recordsRequests: Bool = true,
                chooser: (@Sendable ([ChatTurn], GenerationOptions) -> Reply?)? = nil) {
        let rows = options ?? AppModel.engineModels.map { ModelOption(model: $0, availability: .ready) }
        state = Mutex(State(options: rows, status: status, replies: replies, fallback: fallback,
                            loadFailures: loadFailures, loadDelays: loadDelays))
        self.chooser = chooser
        self.recordsRequests = recordsRequests
    }

    /// Requests seen so far (tests).
    public var requests: [(model: AppModel, turns: [ChatTurn], options: GenerationOptions)] {
        state.withLock { $0.requests }
    }

    public func enqueue(_ reply: Reply) {
        state.withLock { $0.replies.append(reply) }
    }

    public func setStatus(_ status: EngineServiceStatus) {
        state.withLock { Self.publish(status, in: &$0) }
    }

    private static func publish(_ status: EngineServiceStatus, in s: inout State) {
        s.status = status
        for continuation in s.subscribers.values { continuation.yield(status) }
    }

    public func models() async -> [ModelOption] {
        state.withLock { s in
            s.options.map { option in
                var option = option
                guard case .notInstalled = option.availability else {
                    if s.status.residentModel == option.model, s.status.phase == .ready { option.availability = .loaded }
                    else if s.status.targetModel == option.model, s.status.phase == .loading { option.availability = .loading }
                    else { option.availability = .ready }
                    return option
                }
                return option
            }
        }
    }

    public func refreshCatalog() async {}

    public var status: EngineServiceStatus { state.withLock { $0.status } }

    public func statusUpdates() -> AsyncStream<EngineServiceStatus> {
        let (stream, continuation) = AsyncStream<EngineServiceStatus>.makeStream(bufferingPolicy: .bufferingNewest(1))
        let id = UUID()
        state.withLock { s in
            s.subscribers[id] = continuation
            continuation.yield(s.status)
        }
        continuation.onTermination = { [weak self] _ in
            self?.state.withLock { _ = $0.subscribers.removeValue(forKey: id) }
        }
        return stream
    }

    public func load(_ model: AppModel) async throws {
        let installed = state.withLock { s in
            s.options.first { $0.model == model }.map { option -> Bool in
                if case .notInstalled = option.availability { return false }
                return true
            } ?? false
        }
        guard installed else { throw EngineServiceError.notInstalled(model: model.name, reason: "Not installed.") }
        if let failure = state.withLock({ $0.loadFailures[model] }) {
            setStatus(EngineServiceStatus(lastLoadFailure: EngineServiceError.loadFailed(failure).userMessage,
                                          lastLoadFailureModel: model))
            throw EngineServiceError.loadFailed(failure)
        }
        try await loadIfSlow(model)
        setStatus(EngineServiceStatus(phase: .ready, residentModel: model))
    }

    /// A model with a load time that is not resident: `.loading` for that
    /// long, then `.ready`. A load of it already running is waited for.
    /// Like the real engine's, a load once started finishes even when the
    /// request that started it is cancelled; only the wait stops.
    private func loadIfSlow(_ model: AppModel) async throws {
        let delay = state.withLock { s -> Duration? in
            let loading = s.status.phase == .loading && s.status.targetModel == model
            let resident = s.status.phase == .ready && s.status.residentModel == model
            guard !loading, !resident, let delay = s.loadDelays[model] else { return nil }
            Self.publish(EngineServiceStatus(phase: .loading, targetModel: model), in: &s)
            return delay
        }
        if let delay {
            Task { [self] in
                try? await Task.sleep(for: delay)
                setStatus(EngineServiceStatus(phase: .ready, residentModel: model))
            }
        }
        while state.withLock({ $0.status.phase == .loading && $0.status.targetModel == model }) {
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    public func unload() async throws {
        setStatus(.empty)
    }

    public func generate(model: AppModel, turns: [ChatTurn],
                         options: GenerationOptions) -> GenerationStream {
        GenerationStream { [self] continuation in
            let chosen = self.chooser?(turns, options)
            let (reply, loadFailure) = self.state.withLock { s -> (Reply, String?) in
                if self.recordsRequests { s.requests.append((model, turns, options)) }
                if let failure = s.loadFailures[model] { return (s.fallback, failure) }
                if let chosen { return (chosen, nil) }
                return (s.replies.isEmpty ? s.fallback : s.replies.removeFirst(), nil)
            }
            return Task {
                do {
                    if let loadFailure { throw EngineServiceError.loadFailed(loadFailure) }
                    try await self.loadIfSlow(model)
                    for update in reply.updates {
                        if reply.delay > .zero { try await Task.sleep(for: reply.delay) }
                        try Task.checkCancellation()
                        continuation.yield(update)
                        await Task.yield()
                    }
                    if let error = reply.error { throw error }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    public func cancelActiveGeneration() async {}

    public func shutdown() async {
        let subscribers = state.withLock { s in
            defer { s.subscribers.removeAll() }
            return Array(s.subscribers.values)
        }
        for continuation in subscribers { continuation.finish() }
    }
}
#endif
