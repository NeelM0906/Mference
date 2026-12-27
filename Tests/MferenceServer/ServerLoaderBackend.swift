import Foundation
import Synchronization
import Mference
import MferenceEngine
@testable import MferenceServerCore

// Puts a scripted `ServerLoadedModel` behind the engine protocols, so the
// library tests drive the real `EngineHost` with server-level fakes.

extension ValidatedChatRequest {
    /// A request built from an engine request, for the bridged model. The
    /// streaming flags only shape the HTTP response, which the engine does
    /// not write, so they carry their non-streaming values.
    init(_ request: EngineRequest) {
        self.init(reasoningEffort: request.reasoningEffort,
                  preserveThinking: request.preserveThinking,
                  effortFromThinkingSwitch: request.effortFromThinkingSwitch,
                  messages: request.messages,
                  tools: request.tools,
                  stream: false,
                  includeUsage: false,
                  generationConfig: request.generationConfig,
                  maximumCompletionTokens: request.maximumCompletionTokens)
    }
}

extension EngineEvent {
    init(_ event: ServerInferenceEvent) {
        switch event {
        case .content(let text): self = .content(text)
        case .reasoning(let text): self = .reasoning(text)
        case .toolCall(let call): self = .toolCall(call)
        }
    }
}

extension EngineCompletion {
    init(_ completion: ServerCompletion) {
        let usage = completion.usage
        self.init(content: completion.content,
                  reasoningContent: completion.reasoningContent,
                  toolCalls: completion.toolCalls,
                  finishReason: EngineFinishReason(rawValue: completion.finishReason) ?? .stop,
                  usage: EngineUsage(promptTokens: usage.promptTokens,
                                     completionTokens: usage.completionTokens,
                                     cachedPromptTokens: usage.promptTokensDetails.cachedTokens,
                                     reasoningTokens: usage.completionTokensDetails?.reasoningTokens,
                                     visibleTokens: usage.completionTokensDetails?.visibleTokens),
                  timings: EngineTimings(prefillSeconds: completion.prefillSeconds,
                                         decodeSeconds: completion.decodeSeconds))
    }
}

/// A model the server loaded itself, owned by the engine host.
///
/// `unload()` drops the only strong reference the host chain holds.
final class ServerSessionEngineModel: EngineModel {
    let descriptor: EngineModelDescriptor
    let traits: EngineModelTraits
    private let model: Mutex<(any ServerLoadedModel)?>

    init(descriptor: EngineModelDescriptor,
                model: any ServerLoadedModel,
                maxContext: Int) {
        self.descriptor = descriptor
        self.traits = EngineModelTraits(
            chatDialect: model.chatDialect,
            generationDefaults: model.generationDefaults,
            maxContext: maxContext,
            acceptsReasoningEffort: model.acceptsReasoningEffort,
            supportsQwenReasoningEffort: model.supportsQwenReasoningEffort)
        self.model = Mutex(model)
    }

    /// The bridged model, for the HTTP path; nil once unloaded.
    var serverModel: (any ServerLoadedModel)? {
        model.withLock { $0 }
    }

    private func loaded() throws -> any ServerLoadedModel {
        guard let model = serverModel else { throw EngineError.modelUnloaded(descriptor.id) }
        return model
    }

    func prepare(_ request: EngineRequest) async throws -> EnginePreparedPrompt {
        try request.validateMedia(supportsVision: false)
        let prepared: PreparedGeneration
        do {
            prepared = try await loaded().prepare(ValidatedChatRequest(request))
        } catch let error as ServerRequestError {
            if case .invalid(let message, let param, let code) = error {
                throw EngineError.invalidRequest(message: message, param: param, code: code)
            }
            throw error
        }
        return EnginePreparedPrompt(request: request,
                                    promptTokens: prepared.promptIDs,
                                    needsToolTemplate: prepared.needsToolTemplate)
    }

    func generate(_ prepared: EnginePreparedPrompt,
                         onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineCompletion {
        let generation = PreparedGeneration(request: ValidatedChatRequest(prepared.request),
                                            promptIDs: prepared.promptTokens,
                                            needsToolTemplate: prepared.needsToolTemplate)
        let completion = try await loaded().generate(generation) { onEvent(EngineEvent($0)) }
        return EngineCompletion(completion)
    }

    func unload() async {
        model.withLock { $0 = nil }
    }
}

/// Descriptors for models that exist only by name, in the order given.
func namedCatalog(_ ids: [String], contextLength: Int = 32_768) -> EngineCatalog {
    EngineCatalog(models: ids.map { FakeEngineBackend.descriptor(id: $0, contextLength: contextLength) })
}

extension ServerModelLibrary {
    /// A library over `ids` whose models come from `loader`, given the model ID.
    convenience init(ids: [String], maxContext: Int? = nil,
                     loader: @escaping @Sendable (String) async throws -> any ServerLoadedModel) {
        self.init(catalog: namedCatalog(ids),
                  backends: [ServerLoaderBackend { try await loader($0.lastPathComponent) }],
                  loadOptions: EngineLoadOptions(ggufMaxContext: maxContext))
    }
}

/// Loads models with an injected loader.
struct ServerLoaderBackend: EngineBackend {
    typealias Loader = @Sendable (URL) async throws -> any ServerLoadedModel

    let engine = EngineKind.llamaCpp
    private let loader: Loader

    init(loader: @escaping Loader) {
        self.loader = loader
    }

    func load(_ descriptor: EngineModelDescriptor,
                     options: EngineLoadOptions) async throws -> any EngineModel {
        let model = try await loader(descriptor.location)
        return ServerSessionEngineModel(descriptor: descriptor, model: model,
                                        maxContext: descriptor.resolvedContext(options: options))
    }
}
