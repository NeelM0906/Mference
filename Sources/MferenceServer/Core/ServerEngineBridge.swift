import Foundation
import Mference
import MferenceEngine

// The server runs on `EngineHost`. The HTTP layer speaks the server's own
// request types (`ValidatedChatRequest`, `PreparedGeneration`,
// `ServerCompletion`); this file maps them onto the engine's.

// MARK: - Request and result mapping

extension EngineRequest {
    init(_ request: ValidatedChatRequest) {
        self.init(messages: request.messages,
                  tools: request.tools,
                  generationConfig: request.generationConfig,
                  maximumCompletionTokens: request.maximumCompletionTokens,
                  reasoningEffort: request.reasoningEffort,
                  preserveThinking: request.preserveThinking,
                  effortFromThinkingSwitch: request.effortFromThinkingSwitch)
    }
}

extension ServerInferenceEvent {
    init(_ event: EngineEvent) {
        switch event {
        case .content(let text): self = .content(text)
        case .reasoning(let text): self = .reasoning(text)
        case .toolCall(let call): self = .toolCall(call)
        }
    }
}

extension ServerCompletion {
    init(_ completion: EngineCompletion) {
        let usage = completion.usage
        // The details object exists only where the backend counts reasoning
        // tokens: inventing a zero would claim a count nobody made.
        let details = usage.reasoningTokens.map {
            OpenAIUsage.CompletionTokensDetails(reasoningTokens: $0,
                                                visibleTokens: usage.visibleTokens)
        }
        self.init(content: completion.content,
                  toolCalls: completion.toolCalls,
                  finishReason: completion.finishReason.rawValue,
                  usage: OpenAIUsage(promptTokens: usage.promptTokens,
                                     completionTokens: usage.completionTokens,
                                     totalTokens: usage.totalTokens,
                                     cachedTokens: usage.cachedPromptTokens ?? 0,
                                     completionTokensDetails: details))
        reasoningContent = completion.reasoningContent
        prefillSeconds = completion.timings.prefillSeconds
        decodeSeconds = completion.timings.decodeSeconds
    }
}

extension ServerRequestError {
    /// The server's error for an engine error that has one; nil leaves the
    /// error as it is (a backend failure is a 500, as before).
    init?(_ error: EngineError) {
        switch error {
        case .unknownModel:
            self = .unknownModel
        case .modelNotRunnable(_, let reason):
            self = .invalid(message: reason, param: "model", code: "model_not_runnable")
        case .backendUnavailable(let engine):
            self = .invalid(message: "no \(engine.rawValue) backend in this build",
                            param: "model", code: "model_not_runnable")
        case .invalidRequest(let message, let param, let code):
            self = .invalid(message: message, param: param, code: code)
        case .queueFull:
            self = .queueFull
        case .shuttingDown, .modelUnloaded:
            return nil
        }
    }
}

/// Engine errors become the server's own request errors, and a host that is
/// shutting down becomes cancellation, which is how the server has always
/// ended work at shutdown.
func serverError(_ error: any Error) -> any Error {
    if let backend = error as? LlamaBackendError, backend == .memoryUnavailable {
        return ServerRequestError.insufficientMemory
    }
    guard let engineError = error as? EngineError else { return error }
    if engineError == .shuttingDown { return CancellationError() }
    return ServerRequestError(engineError).map { $0 as any Error } ?? error
}

// MARK: - An engine model behind the server

/// Any `EngineModel` presented to the HTTP path as a `ServerLoadedModel`.
struct EngineModelAdapter: ServerLoadedModel {
    let model: any EngineModel

    var chatDialect: ChatDialect { model.traits.chatDialect }
    var generationDefaults: GenerationConfig { model.traits.generationDefaults }
    var acceptsReasoningEffort: Bool { model.traits.acceptsReasoningEffort }
    var supportsQwenReasoningEffort: Bool { model.traits.supportsQwenReasoningEffort }

    func prepare(_ request: ValidatedChatRequest) async throws -> PreparedGeneration {
        let prepared: EnginePreparedPrompt
        do {
            prepared = try await model.prepare(EngineRequest(request))
        } catch {
            throw serverError(error)
        }
        return PreparedGeneration(request: request,
                                  promptIDs: prepared.promptTokens,
                                  needsToolTemplate: prepared.needsToolTemplate)
    }

    func generate(_ prepared: PreparedGeneration,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion {
        let engineRequest = EngineRequest(prepared.request)
        let prompt = EnginePreparedPrompt(request: engineRequest,
                                          promptTokens: prepared.promptIDs,
                                          needsToolTemplate: prepared.needsToolTemplate)
        do {
            let completion = try await model.generate(prompt) { onEvent(ServerInferenceEvent($0)) }
            return ServerCompletion(completion)
        } catch {
            throw serverError(error)
        }
    }
}
