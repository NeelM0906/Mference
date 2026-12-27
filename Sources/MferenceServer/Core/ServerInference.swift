import Foundation
import Mference

public enum ServerInferenceEvent: Equatable, Sendable {
    case content(String)
    case reasoning(String)
    case toolCall(ParsedToolCall)
}

public struct ServerCompletion: Equatable, Sendable {
    public var reasoningContent: String? = nil
    /// Wall-clock phases, sent to clients as llama.cpp-style `timings`.
    public var prefillSeconds: Double? = nil
    public var decodeSeconds: Double? = nil
    public let content: String
    public let toolCalls: [ParsedToolCall]
    public let finishReason: String
    public let usage: OpenAIUsage

    public init(content: String,
                toolCalls: [ParsedToolCall],
                finishReason: String,
                usage: OpenAIUsage) {
        self.content = content
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
    }
}

/// A request that has been rendered and measured against the context window.
public struct PreparedGeneration: Sendable {
    public let request: ValidatedChatRequest
    public let promptIDs: [Int32]
    public let needsToolTemplate: Bool

    public init(request: ValidatedChatRequest,
                promptIDs: [Int32] = [],
                needsToolTemplate: Bool = false) {
        self.request = request
        self.promptIDs = promptIDs
        self.needsToolTemplate = needsToolTemplate
    }
}

public protocol ServerInferenceBackend: Sendable {
    var generationDefaults: GenerationConfig { get }
    var acceptsReasoningEffort: Bool { get }
    var supportsQwenReasoningEffort: Bool { get }
    /// Everything that can reject a request must happen here, because the
    /// caller commits the response status once `generate` starts: a streaming
    /// request has `200` and the SSE head on the wire by then, and no status
    /// left to send.
    func prepare(_ request: ValidatedChatRequest) async throws -> PreparedGeneration

    func generate(_ prepared: PreparedGeneration,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion
}

extension ServerInferenceBackend {
    public var generationDefaults: GenerationConfig { .defaults }
    public var acceptsReasoningEffort: Bool { supportsQwenReasoningEffort }
    public var supportsQwenReasoningEffort: Bool { false }
    /// Backends that do not tokenize inherit a pass-through. A backend that
    /// renders a prompt must override this, or `generate` receives no tokens.
    public func prepare(_ request: ValidatedChatRequest) async throws -> PreparedGeneration {
        PreparedGeneration(request: request)
    }
}

public actor ServerCoordinator {
    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Error>
    }

    private let queueLimit: Int
    private var active = false
    private var waiters: [Waiter] = []
    private var claims = 0
    private var shuttingDown = false

    public init(queueLimit: Int) {
        self.queueLimit = queueLimit
    }

    /// Claims a place, renders, then waits its turn. Rendering stays outside
    /// the gate so it never stalls the request that is generating, but the
    /// place is claimed before it starts: a request the queue has no room for
    /// is turned away without having paid for tokenization first.
    public func run<Rendered: Sendable, T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        render: @escaping @Sendable () async throws -> Rendered,
        _ operation: @escaping @Sendable (Rendered) async throws -> T
    ) async throws -> T {
        try claim()
        let rendered: Rendered
        do {
            rendered = try await render()
        } catch {
            claims -= 1
            throw error
        }
        try await acquire(onQueued: onQueued)
        defer { release() }
        return try await operation(rendered)
    }

    public func run<T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        try await run(onQueued: onQueued, render: {}) { _ in try await operation() }
    }

    /// Occupancy is the one generating request plus the queue behind it.
    /// Outstanding claims count towards it from the moment they are taken, so
    /// two requests rendering at once cannot both take the same free place.
    private func claim() throws {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        let occupancy = (active ? 1 : 0) + waiters.count + claims
        guard occupancy < queueLimit + 1 else { throw ServerRequestError.queueFull }
        claims += 1
    }

    private func acquire(onQueued: @escaping @Sendable () -> Void) async throws {
        // The claim becomes the active slot or a place in the queue.
        claims -= 1
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        if !active {
            active = true
            return
        }
        onQueued()
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                waiters.append(Waiter(id: id, continuation: continuation))
            }
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
        if Task.isCancelled {
            release()
            throw CancellationError()
        }
    }

    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())
    }

    private func release() {
        if waiters.isEmpty {
            active = false
        } else {
            waiters.removeFirst().continuation.resume()
        }
    }

    public func shutdown() {
        shuttingDown = true
        let queued = waiters
        waiters.removeAll()
        for waiter in queued {
            waiter.continuation.resume(throwing: CancellationError())
        }
    }

    public var queuedCount: Int { waiters.count }
    public var isActive: Bool { active }
}
