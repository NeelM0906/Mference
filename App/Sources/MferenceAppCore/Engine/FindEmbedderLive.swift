import Foundation
import MferenceEngine
import Synchronization

/// Find's live embedder: EmbeddingGemma 2 through the engine's
/// `LlamaEmbedder`: the text model, and with `mediaModelPath` its image and
/// audio encoders. Only `Engine/` and the `AppServices` composition root
/// import the engine, so Find reaches the model through this type.
///
/// The model loads on first use and `unload()` frees it (Find calls it when
/// idle); the media encoders load only when a photo, frame or sound is
/// learned. It is a second, small llama.cpp model beside the one resident
/// chat model (App/CONTRACTS.md): about 310 MB of mapped weights, 865 MB with
/// the media encoders, never an `EngineHost` model, so it never evicts the
/// chat model. Work runs on one serial queue at utility priority.
public final class FindEmbedderLive: FindTextEmbedding {
    public let modelPath: URL
    public let mediaModelPath: URL?
    public var fingerprint: String { "embeddinggemma-2-q8_0@\(FindModel.revision.prefix(12))/\(FindVectors.dimensions)" }
    public var supportsMedia: Bool { mediaModelPath != nil }
    public var mediaFingerprint: String {
        guard mediaModelPath != nil else { return "none" }
        return "mmproj-q8_0@\(FindModel.revision.prefix(12))/" + FindMedia.fingerprint
    }

    private let queue = DispatchQueue(label: "ai.mference.find.embedder", qos: .utility)
    private let slot = ModelSlot<LlamaEmbedder>()
    /// User-initiated while Find works through a large backlog.
    private let hurry = Atomic<Bool>(false)

    public func setHurry(_ hurry: Bool) async {
        self.hurry.store(hurry, ordering: .relaxed)
    }

    public init(modelPath: URL, mediaModelPath: URL? = nil) {
        self.modelPath = modelPath
        self.mediaModelPath = mediaModelPath
    }

    public func embed(media: [FindMediaData]) async throws -> [[Float]?] {
        guard mediaModelPath != nil else { return media.map { _ in nil } }
        let inputs = media.map { input -> LlamaMediaInput in
            switch input {
            case .image(let width, let height, let rgb): .image(width: width, height: height, rgb: rgb)
            case .audio(let samples): .audio(samples: samples)
            }
        }
        // Same-size pictures share the encoder pass; all share the text pass.
        return try await withModel { try $0.embed(media: inputs) }
    }

    public func embed(documents: [FindEmbeddingInput]) async throws -> [[Float]] {
        try await run(documents.map(FindEmbeddingPrompts.document))
    }

    public func embed(query: String) async throws -> [Float] {
        try await run([query]).first ?? []
    }

    public func unload() async {
        let loaded = slot.model.withLock { embedder -> LlamaEmbedder? in
            defer { embedder = nil }
            return embedder
        }
        guard let loaded else { return }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            queue.async {
                loaded.unload()
                continuation.resume()
            }
        }
    }

    private func run(_ texts: [String]) async throws -> [[Float]] {
        try await withModel { try $0.embed(texts) }
    }

    /// Runs `body` on the serial queue with the model, loading it first.
    private func withModel<T: Sendable>(_ body: @escaping @Sendable (LlamaEmbedder) throws -> T) async throws -> T {
        let path = modelPath
        let mediaPath = mediaModelPath
        let qos: DispatchQoS = hurry.load(ordering: .relaxed) ? .userInitiated : .utility
        return try await Self.withLoaded(slot, on: queue, qos: qos, load: {
            try LlamaEmbedder(modelPath: path, mediaModelPath: mediaPath)
        }, body)
    }

    /// Runs `body` on `queue` with the model in `slot`, loading it first when
    /// the slot is empty. A load that a cancelled caller left running still
    /// fills the slot, so the next call uses it without loading again.
    static func withLoaded<Model: Sendable, T: Sendable>(_ slot: ModelSlot<Model>, on queue: DispatchQueue, qos: DispatchQoS,
                                               load: @escaping @Sendable () throws -> Model,
                                               _ body: @escaping @Sendable (Model) throws -> T) async throws -> T {
        try await queueWork(on: queue, qos: qos) { try body(slot.loaded(load)) }
    }

    /// Runs `body` on `queue` and returns its result. A cancelled caller
    /// (Answer now or Stop during a Files search) stops waiting at once with
    /// `CancellationError`: work that has not started is skipped, and work
    /// already running finishes on the queue with its result dropped.
    static func queueWork<T: Sendable>(on queue: DispatchQueue, qos: DispatchQoS,
                                       _ body: @escaping @Sendable () throws -> T) async throws -> T {
        let waiter = QueueWaiter<T>()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                guard waiter.install(continuation) else { return }
                queue.async(qos: qos, flags: .enforceQoS) {
                    guard !waiter.isCancelled else { return }
                    waiter.resume(with: Result { try body() })
                }
            }
        } onCancel: {
            waiter.cancel()
        }
    }
}

/// A lazily loaded model shared by the work on one queue (a class so
/// closures can share the lock).
final class ModelSlot<Model: Sendable>: Sendable {
    let model = Mutex<Model?>(nil)

    /// The model, loaded with `load` first when the slot is empty.
    func loaded(_ load: () throws -> Model) throws -> Model {
        try model.withLock { model -> Model in
            if let model { return model }
            let loaded = try load()
            model = loaded
            return loaded
        }
    }
}

/// The one continuation a `queueWork` caller waits on, resumed once: by the
/// work's result or by the caller's cancellation, whichever comes first.
final class QueueWaiter<T: Sendable>: Sendable {
    private struct State {
        var continuation: CheckedContinuation<T, any Error>?
        var cancelled = false
    }

    private let state = Mutex(State())

    /// Keeps `continuation`, or resumes it at once when already cancelled.
    func install(_ continuation: CheckedContinuation<T, any Error>) -> Bool {
        let cancelled = state.withLock { state -> Bool in
            if state.cancelled { return true }
            state.continuation = continuation
            return false
        }
        if cancelled { continuation.resume(throwing: CancellationError()) }
        return !cancelled
    }

    var isCancelled: Bool { state.withLock { $0.cancelled } }

    func cancel() {
        let continuation = state.withLock { state -> CheckedContinuation<T, any Error>? in
            state.cancelled = true
            defer { state.continuation = nil }
            return state.continuation
        }
        continuation?.resume(throwing: CancellationError())
    }

    func resume(with result: Result<T, any Error>) {
        let continuation = state.withLock { state -> CheckedContinuation<T, any Error>? in
            defer { state.continuation = nil }
            return state.continuation
        }
        continuation?.resume(with: result)
    }
}
