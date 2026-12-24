import Foundation
import MferenceAppCore
import Synchronization

/// Passes everything to `engine` and keeps what the model wrote, before the
/// chat accepts, refuses or replaces it.
final class RecordingEngine: EngineServicing {
    struct Log: Sendable {
        var calls: [ToolCall] = []
        var text = ""
        var firstText: ContinuousClock.Instant?
        var promptTokens = 0
        var completionTokens = 0
    }

    private let engine: any EngineServicing
    private let log = Mutex(Log())

    init(_ engine: any EngineServicing) { self.engine = engine }

    /// What was written since the last call.
    func takeLog() -> Log {
        log.withLock { log in
            defer { log = Log() }
            return log
        }
    }

    private func record(_ update: GenerationUpdate) {
        log.withLock { log in
            switch update {
            case .prepared: log.text = ""
            case .content(let text):
                log.text += text
                if log.firstText == nil, !text.isEmpty { log.firstText = .now }
            case .toolCall(let call): log.calls.append(call)
            case .completed(let summary):
                log.promptTokens += summary.promptTokens
                log.completionTokens += summary.completionTokens
            case .reasoning: break
            }
        }
    }

    func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
        let source = engine.generate(model: model, turns: turns, options: options)
        return GenerationStream { [self] continuation in
            Task {
                do {
                    for try await update in source {
                        record(update)
                        continuation.yield(update)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    func models() async -> [ModelOption] { await engine.models() }
    func refreshCatalog() async { await engine.refreshCatalog() }
    var status: EngineServiceStatus { engine.status }
    func statusUpdates() -> AsyncStream<EngineServiceStatus> { engine.statusUpdates() }
    func load(_ model: AppModel) async throws { try await engine.load(model) }
    func unload() async throws { try await engine.unload() }
    func cancelActiveGeneration() async { await engine.cancelActiveGeneration() }
    func shutdown() async { await engine.shutdown() }
}
