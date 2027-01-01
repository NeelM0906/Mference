import Foundation
import Mference

// The value types every engine backend and every engine client share. They are
// deliberately built from the runtime's own chat, sampling, and tool-call types
// (`MFTokenizer.Message`, `GenerationConfig`, `ParsedToolCall`, ...) so a client
// that already speaks those, such as `MferenceServer`, maps onto the engine
// without a translation layer. See docs/ENGINE.md.

// MARK: - Identity

/// The inference engine underneath a model. Shown to people only in the model
/// picker, and exposed by the API as a plain field (spec D5).
public enum EngineKind: String, Sendable, Hashable, Codable, CaseIterable {
    /// llama.cpp linked in-process, reading a `.gguf` file.
    case llamaCpp = "llama.cpp"
}

/// The supported models. The raw value is a short internal name; `modelID` is
/// the stable identifier clients send.
public enum EngineProductSlot: String, Sendable, Hashable, Codable, CaseIterable {
    /// Gemma 4 12B Mference R4 Q4_K_M, the default, with its image encoder.
    case gemma4_12b
    /// MiniCPM5 15B-A2.5B: `bartowski/MiniCPM5-15B-A2.5B-GGUF`,
    /// `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (OpenBMB's sparse MoE, 2.5B active,
    /// llama.cpp's `minicpm5_moe` architecture). Text only, no MTP head.
    case minicpm5_15b
    /// Swift-Qwen4 35B-A3B IQ2_S with its companion n-gram table: the split
    /// GGUF's own IQ4_NL part, or the compact Q1_0 file. Offered on Macs with
    /// 32 GB or more.
    case swiftQwen4
    /// K2-Horizon-3.7B-Pareto Q5_K_M: 8 GiB Mac Pareto-frontier model.
    case k2Horizon_3_7b
    /// Muse Glimmer 1.5 30B Exact-QAD 2.5 bpw: 52 dense layers, 39 of them
    /// with a 2,048-token attention window. Text only, no MTP head. Offered on
    /// Macs with 32 GB or more.
    case museGlimmer30B

    /// In first-install order.
    public static let shipping: [Self] = [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b,
                                          .museGlimmer30B]

    var weights: (architecture: String, files: [ProductWeights.File]) {
        switch self {
        case .gemma4_12b: ("gemma4", [ProductWeights.gemmaR4])
        case .minicpm5_15b: ("minicpm5_moe", [ProductWeights.miniCPM15])
        case .swiftQwen4: ("qwen4exp", [ProductWeights.swiftQwen4, ProductWeights.swiftQwen4Table])
        case .k2Horizon_3_7b: ("k2-horizon", [ProductWeights.k2HorizonPareto])
        case .museGlimmer30B: ("muse-glimmer", [ProductWeights.museGlimmerExactQAD])
        }
    }

    public var modelID: String {
        switch self {
        case .gemma4_12b: "gemma4-12b-mference-v2-r4-q4_k_m"
        case .swiftQwen4: "swift-qwen4-35b-a3b-iq2_s"
        case .minicpm5_15b: "minicpm5-15b-a2.5b-q4_k_m"
        case .k2Horizon_3_7b: "k2-horizon-3.7b-pareto-q5_k_m"
        case .museGlimmer30B: "muse-glimmer-1.5-30b-exact-qad-2.5bpw"
        }
    }

    public var displayName: String {
        switch self {
        case .gemma4_12b: "Mezzo 12B"
        case .swiftQwen4: "Swift-Qwen4 35B-A3B"
        case .minicpm5_15b: "MiniCPM5 15B-A2.5B"
        case .k2Horizon_3_7b: "Pico 3.7B"
        case .museGlimmer30B: "Alto 30B"
        }
    }

    public var engine: EngineKind { .llamaCpp }

    /// The least physical memory a Mac needs for the product to offer this
    /// model, or nil for no floor of the engine's own. Discovery skips the
    /// slot's install below it, with `memoryFloorReason`.
    public var minimumPhysicalMemory: UInt64? {
        switch self {
        case .k2Horizon_3_7b: 8 << 30
        case .gemma4_12b, .minicpm5_15b: 16 << 30
        case .swiftQwen4, .museGlimmer30B: 32 << 30
        }
    }

    /// The context the product's memory estimates assume (32K tokens).
    public static let estimateContextTokens = 32_768

    /// The bytes this model keeps resident with `installBytes` on disk at
    /// `contextTokens`; nil when the size is not the pinned files'.
    public func estimatedResidentBytes(installBytes: UInt64,
                                       contextTokens: Int = EngineProductSlot.estimateContextTokens) -> UInt64? {
        ggufResidentBytes(installBytes: installBytes, contextTokens: contextTokens)
    }

    /// Why this model is not offered on a Mac with `physicalMemory` bytes, or
    /// nil when it is.
    public func memoryFloorReason(physicalMemory: UInt64) -> String? {
        guard let floor = minimumPhysicalMemory, physicalMemory < floor else { return nil }
        return "Needs a Mac with \(floor >> 30) GB of memory or more."
    }

    public init?(modelID: String) {
        guard let slot = Self.allCases.first(where: { $0.modelID == modelID }) else { return nil }
        self = slot
    }
}

/// Header-only facts about a `.gguf` file, read without touching tensor data.
public struct EngineGGUFMetadata: Sendable, Hashable {
    /// `general.architecture`, for example `gemma4`.
    public let architecture: String
    /// `general.name`, when present.
    public let name: String?
    /// `<architecture>.context_length`, when present.
    public let contextLength: Int?
    public let tensorCount: Int
    /// Tensors of the next-token-prediction (MTP / nextn) head. Non-zero means
    /// the file can drive llama.cpp's MTP speculative decoding.
    public let nextNTensorCount: Int
    /// `<architecture>.embedding_length`, when present: the width a vision
    /// projector must project to.
    public let embeddingLength: Int?
    /// Set when the file is a multimodal projector (`general.type` `mmproj`,
    /// architecture `clip`) rather than a model.
    public let projector: EngineGGUFProjector?

    public var hasMTP: Bool { nextNTensorCount > 0 }

    public init(architecture: String,
                name: String? = nil,
                contextLength: Int?,
                tensorCount: Int,
                nextNTensorCount: Int,
                embeddingLength: Int? = nil,
                projector: EngineGGUFProjector? = nil) {
        self.architecture = architecture
        self.name = name
        self.contextLength = contextLength
        self.tensorCount = tensorCount
        self.nextNTensorCount = nextNTensorCount
        self.embeddingLength = embeddingLength
        self.projector = projector
    }
}

/// The header facts of a multimodal projector (`mmproj`) GGUF, which
/// llama.cpp's `mtmd` loads beside a model to give it vision.
public struct EngineGGUFProjector: Sendable, Hashable {
    /// `clip.projector_type`, for example `qwen3vl_merger`.
    public let projectorType: String?
    /// `clip.has_vision_encoder`.
    public let hasVisionEncoder: Bool
    /// `clip.vision.projection_dim`: the model embedding width it feeds.
    public let projectionDimension: Int?

    public init(projectorType: String?, hasVisionEncoder: Bool, projectionDimension: Int?) {
        self.projectorType = projectorType
        self.hasVisionEncoder = hasVisionEncoder
        self.projectionDimension = projectionDimension
    }
}

/// A vision projector paired with a GGUF model: the `mmproj` file next to it.
public struct EngineVisionProjector: Sendable, Hashable {
    public let location: URL
    public let sizeBytes: UInt64

    public init(location: URL, sizeBytes: UInt64) {
        self.location = location
        self.sizeBytes = sizeBytes
    }
}

/// What is on disk behind a descriptor.
public enum EngineModelFormat: Sendable, Hashable {
    /// A single `.gguf` file.
    case gguf(EngineGGUFMetadata)
}

/// Everything known about a model before it is loaded: enough to list it,
/// show it in a picker, and choose the backend that runs it.
public struct EngineModelDescriptor: Sendable, Hashable, Identifiable {
    /// Stable identifier clients send (`model` in the OpenAI API).
    public let id: String
    public let displayName: String
    public let engine: EngineKind
    public let format: EngineModelFormat
    /// The `.gguf` file, the first part of a split one.
    public let location: URL
    /// Bytes on disk, all parts of a split file included. For Swift-Qwen4 the
    /// sum also tells which n-gram table was chosen (`SwiftCompactTable`).
    public let sizeBytes: UInt64
    /// The model's native maximum context. The context a loaded model actually
    /// runs with is `EngineModelTraits.maxContext`.
    public let contextLength: Int
    /// The product slot this model fills. Discovery always sets it.
    public let product: EngineProductSlot?
    /// The vision projector discovery paired with a GGUF model, or nil. With
    /// one, the loaded model accepts images (`EngineModelTraits.supportsVision`).
    public let visionProjector: EngineVisionProjector?

    /// The context a GGUF model runs with when none is requested (spec
    /// section 3); a backend may still lower it where memory requires.
    public static let defaultGGUFContext = 32_768

    /// The context this model runs with for a requested context, as listed in
    /// `/v1/models` before anything is loaded: `defaultGGUFContext` for nil,
    /// and never past the model's native context.
    public func resolvedContext(requested: Int?) -> Int {
        min(requested ?? Self.defaultGGUFContext, contextLength)
    }

    /// The context this model runs with under `options`.
    public func resolvedContext(options: EngineLoadOptions) -> Int {
        resolvedContext(requested: options.ggufMaxContext)
    }

    public init(id: String,
                displayName: String,
                engine: EngineKind,
                format: EngineModelFormat,
                location: URL,
                sizeBytes: UInt64,
                contextLength: Int,
                product: EngineProductSlot?,
                visionProjector: EngineVisionProjector? = nil) {
        self.id = id
        self.displayName = displayName
        self.engine = engine
        self.format = format
        self.location = location
        self.sizeBytes = sizeBytes
        self.contextLength = contextLength
        self.product = product
        self.visionProjector = visionProjector
    }

    /// The same model with `projector` paired, or unpaired with nil.
    public func pairing(_ projector: EngineVisionProjector?) -> EngineModelDescriptor {
        EngineModelDescriptor(id: id, displayName: displayName, engine: engine, format: format,
                              location: location, sizeBytes: sizeBytes, contextLength: contextLength,
                              product: product, visionProjector: projector)
    }
}

// MARK: - Loading

/// How a model reuses prompt prefixes across requests. Same cases and
/// spellings as the server's `--prompt-cache`.
public enum EnginePromptCacheMode: String, Sendable, Hashable {
    case off
    case singlePrefix = "single-prefix"
    case multiPrefix = "multi-prefix"
}

/// The ceiling on retained prompt-prefix state, as `--prompt-cache-bytes`.
public enum EnginePromptCacheBytes: Sendable, Hashable {
    case auto
    case bytes(Int)

    /// `auto` is min(4 GiB, physical / 8) on hosts with at least 24 GiB,
    /// 1 GiB on 16 to under 24 GiB, and 0 below.
    func resolved(physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory) -> Int {
        let gibibyte: UInt64 = 1 << 30
        switch self {
        case .bytes(let bytes): return bytes
        case .auto:
            guard physicalMemoryBytes >= 24 * gibibyte else {
                return physicalMemoryBytes >= 16 * gibibyte ? Int(gibibyte) : 0
            }
            return Int(min(4 * gibibyte, physicalMemoryBytes / 8))
        }
    }
}

/// Whether a backend may use draft (speculative) decoding, such as an MTP
/// head. A backend uses it only where it is greedy-exact.
public enum EngineDraftDecoding: String, Sendable, Hashable {
    /// The backend's default for the model.
    case automatic
    case off
}

/// Options applied when a model is loaded. One value serves every backend; a
/// backend ignores the fields that do not apply to it.
public struct EngineLoadOptions: Sendable, Equatable {
    /// Mference uses a single text budget for discovery and live loads.
    /// Library and server clients keep their existing defaults.
    public static let standardApp: Self = {
        let window = 65_536
        var options = Self(growTextContext: true, kvCacheType: .q8_0)
        options.preferredTextWindow = window
        return options
    }()
    private(set) var preferredTextWindow: Int?
    /// Context for GGUF models; nil is `defaultGGUFContext` (32,768), capped
    /// at the file's native context. A backend may run with less where memory
    /// requires it, and reports what it chose in
    /// `EngineModelTraits.maxContext`.
    public var ggufMaxContext: Int?
    /// Start at the default size. Allow admitted product GGUFs to expand
    /// between text requests. An explicit ggufMaxContext always wins.
    public var growTextContext: Bool
    /// Applies equally to K and V, on the target and any draft.
    public var kvCacheType: EngineKVCacheType
    public var draftDecoding: EngineDraftDecoding
    // GGUF retains at most one prefix, including with draft decoding.
    public var promptCacheMode: EnginePromptCacheMode
    public var promptCacheBytes: EnginePromptCacheBytes

    public init(ggufMaxContext: Int? = nil,
                growTextContext: Bool = false,
                kvCacheType: EngineKVCacheType = .f16,
                draftDecoding: EngineDraftDecoding = .automatic,
                promptCacheMode: EnginePromptCacheMode = .multiPrefix,
                promptCacheBytes: EnginePromptCacheBytes = .auto) {
        self.ggufMaxContext = ggufMaxContext
        self.growTextContext = growTextContext
        self.kvCacheType = kvCacheType
        self.draftDecoding = draftDecoding
        self.promptCacheMode = promptCacheMode
        self.promptCacheBytes = promptCacheBytes
    }
}

/// What a loaded model supports, known only once it is loaded (the chat
/// dialect, for example, comes from the loaded tokenizer).
/// Request validation reads these before anything is rendered.
public struct EngineModelTraits: Sendable {
    public var chatDialect: ChatDialect
    /// Sampling defaults for fields a request omits.
    public var generationDefaults: GenerationConfig
    /// The context the model runs with.
    public var maxContext: Int
    public var acceptsReasoningEffort: Bool
    public var supportsQwenReasoningEffort: Bool
    /// Whether a later request that extends an earlier one reuses its KV.
    public var reusesPromptPrefixes: Bool
    /// Whether generation uses draft decoding (MTP) right now.
    public var usesDraftDecoding: Bool
    /// Whether requests may carry images (`EngineRequest.media`): a GGUF
    /// model loaded with a vision projector.
    public var supportsVision: Bool

    public init(chatDialect: ChatDialect,
                generationDefaults: GenerationConfig = .defaults,
                maxContext: Int,
                acceptsReasoningEffort: Bool = false,
                supportsQwenReasoningEffort: Bool = false,
                reusesPromptPrefixes: Bool = false,
                usesDraftDecoding: Bool = false,
                supportsVision: Bool = false) {
        self.chatDialect = chatDialect
        self.generationDefaults = generationDefaults
        self.maxContext = maxContext
        self.acceptsReasoningEffort = acceptsReasoningEffort
        self.supportsQwenReasoningEffort = supportsQwenReasoningEffort
        self.reusesPromptPrefixes = reusesPromptPrefixes
        self.usesDraftDecoding = usesDraftDecoding
        self.supportsVision = supportsVision
    }
}

extension ChatDialect {
    /// Whether the model's template can honour a requested effort. Muse
    /// Glimmer always reasons: its template has no off level, and an
    /// unnamed one would silently run at its default, `xhigh`. Only Muse
    /// takes `high` as a level apart from `xhigh`.
    package func supports(_ effort: QwenReasoningEffort) -> Bool {
        switch effort {
        case .high: self == .museGlimmer
        case .off: self != .museGlimmer
        case .xhigh, .medium, .low: true
        }
    }

    /// What a refused effort is told: the levels `supports` accepts.
    package var supportedEffortsMessage: String {
        self == .museGlimmer
            ? "reasoning_effort must be xhigh, high, medium, or low; this model always reasons"
            : "reasoning_effort must be xhigh, medium, low, or none"
    }

    /// If `name` collides with a reserved destination of this dialect, returns
    /// the refusal message shared by the engine and OpenAI server; else nil.
    package func reservedToolNameMessage(for name: String) -> String? {
        guard self == .museGlimmer,
              let reserved = MuseToolCallParser.reservedToolName(for: name) else { return nil }
        return "tool name '\(reserved)' is reserved for this model's assistant destinations (self, user, commentary)"
    }
}

// MARK: - Requests and results

/// One chat request, already validated by the client (the server validates the
/// OpenAI body against `EngineModelTraits` before building this).
public struct EngineRequest: Sendable {
    /// Partition live GGUF prefix reuse for one private conversation. Nil
    /// retains ordinary sharing. This identifier is never part of the prompt.
    public var privatePrefixScope: UUID?
    /// Opt into ephemeral encrypted Qwen 4 paging for one ordinary text chat.
    /// Keep nil for private chats, media, and unrelated workloads.
    public var qwenPagingScope: UUID?
    var forceQwenPaging = false
    /// Optional encrypted first-document prefix for ordinary Gemma and MiniCPM5 15B.
    public var prefixFile: EnginePrefixFile? = nil
    public var messages: [MFTokenizer.Message]
    public var tools: [MFTokenizer.FunctionDefinition]
    /// Sampling and stop strings. `maxNewTokens` is ignored; the cap is
    /// `maximumCompletionTokens`, further limited by the context left.
    public var generationConfig: GenerationConfig
    public var maximumCompletionTokens: Int
    public var reasoningEffort: QwenReasoningEffort?
    public var preserveThinking: Bool
    /// `reasoningEffort` stands for a bare "thinking on" (the server's
    /// `enable_thinking: true` with no effort named), not a chosen level. A
    /// GGUF template is then rendered as llama-server renders it: with
    /// `enable_thinking` only, so the template applies its own default
    /// effort (Qwen4's `high`).
    public var effortFromThinkingSwitch: Bool
    /// Images by the index in `messages` of the user message they belong to,
    /// in order; they come before that message's text in the prompt, as
    /// llama.cpp's server places an `image_url` part ahead of the text.
    /// Only a model with `traits.supportsVision` accepts any.
    public var media: [Int: [EngineMedia]]

    public init(messages: [MFTokenizer.Message],
                tools: [MFTokenizer.FunctionDefinition] = [],
                generationConfig: GenerationConfig = .defaults,
                maximumCompletionTokens: Int,
                reasoningEffort: QwenReasoningEffort? = nil,
                preserveThinking: Bool = false,
                effortFromThinkingSwitch: Bool = false,
                media: [Int: [EngineMedia]] = [:]) {
        self.messages = messages
        self.tools = tools
        self.generationConfig = generationConfig
        self.maximumCompletionTokens = maximumCompletionTokens
        self.reasoningEffort = reasoningEffort
        self.preserveThinking = preserveThinking
        self.effortFromThinkingSwitch = effortFromThinkingSwitch
        self.media = media
    }

    /// Whether the prompt needs the tool-aware template and decoder: tools are
    /// offered, or the history carries developer, tool, or tool-call turns.
    public var needsToolTemplate: Bool {
        !tools.isEmpty || messages.contains {
            $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
        }
    }

    /// The request's effort checked against the model, before anything is
    /// rendered. Thrown errors are `EngineError.invalidRequest` with the
    /// server's codes.
    func validateReasoning(_ traits: EngineModelTraits) throws {
        guard let reasoningEffort else { return }
        guard traits.acceptsReasoningEffort else {
            throw EngineError.invalidRequest(message: "reasoning_effort is not supported by this model",
                                             param: "reasoning_effort", code: "unsupported_value")
        }
        guard traits.chatDialect.supports(reasoningEffort) else {
            throw EngineError.invalidRequest(message: traits.chatDialect.supportedEffortsMessage,
                                             param: "reasoning_effort", code: "unsupported_value")
        }
    }

    /// Offered tools and historical assistant calls checked against the
    /// dialect's reserved destinations before anything is rendered.
    func validateTools(_ traits: EngineModelTraits) throws {
        try Self.validateTools(messages: messages, tools: tools, dialect: traits.chatDialect)
    }

    static func validateTools(messages: [MFTokenizer.Message],
                              tools: [MFTokenizer.FunctionDefinition],
                              dialect: ChatDialect) throws {
        for tool in tools {
            if let message = dialect.reservedToolNameMessage(for: tool.name) {
                throw EngineError.invalidRequest(message: message,
                                                 param: "tools", code: "invalid_tool_name")
            }
        }
        for message in messages where message.role == .assistant {
            for call in message.toolCalls {
                if let error = dialect.reservedToolNameMessage(for: call.name) {
                    throw EngineError.invalidRequest(message: error,
                                                     param: "messages", code: "invalid_tool_call")
                }
            }
        }
    }
}

/// A request rendered by the model that will run it and measured against its
/// context. Produced by `EngineModel.prepare`, consumed by
/// `EngineModel.generate` on the same model.
public struct EnginePreparedPrompt: Sendable {
    /// Actual answer capacity after admission, including after a declined growth.
    public var contextLimit: Int? = nil
    public let request: EngineRequest
    /// The rendered prompt in the model's own token ids; each vision token of
    /// an image is `EngineMedia.placeholderToken`.
    public let promptTokens: [Int32]
    public let needsToolTemplate: Bool

    public init(request: EngineRequest, promptTokens: [Int32], needsToolTemplate: Bool) {
        self.request = request
        self.promptTokens = promptTokens
        self.needsToolTemplate = needsToolTemplate
    }
}

/// One streamed piece of a completion, in generation order.
public enum EngineEvent: Equatable, Sendable {
    /// Visible answer text, after stop strings are applied.
    case content(String)
    /// Thinking text, sent apart from the answer.
    case reasoning(String)
    case toolCall(ParsedToolCall)
}

/// Why generation ended. The raw values are the OpenAI `finish_reason`s.
public enum EngineFinishReason: String, Sendable, Hashable {
    case stop
    case length
    case toolCalls = "tool_calls"
}

public struct EngineUsage: Sendable, Hashable {
    public var promptTokens: Int
    public var completionTokens: Int
    /// Prompt tokens served from reused prefix state, when the backend knows.
    public var cachedPromptTokens: Int?
    /// Completion tokens spent thinking, when the backend counts them.
    public var reasoningTokens: Int?
    /// Completion tokens that reached the answer, when the backend counts
    /// them and no stop string cut the answer short.
    public var visibleTokens: Int?

    public var totalTokens: Int { promptTokens + completionTokens }

    public init(promptTokens: Int,
                completionTokens: Int,
                cachedPromptTokens: Int? = nil,
                reasoningTokens: Int? = nil,
                visibleTokens: Int? = nil) {
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.cachedPromptTokens = cachedPromptTokens
        self.reasoningTokens = reasoningTokens
        self.visibleTokens = visibleTokens
    }
}

/// Wall-clock phases of one completion, and draft-decoding counts where used.
public struct EngineTimings: Sendable, Hashable {
    public var prefillSeconds: Double?
    public var decodeSeconds: Double?
    public var draftTokensProposed: Int?
    public var draftTokensAccepted: Int?

    public init(prefillSeconds: Double? = nil,
                decodeSeconds: Double? = nil,
                draftTokensProposed: Int? = nil,
                draftTokensAccepted: Int? = nil) {
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
        self.draftTokensProposed = draftTokensProposed
        self.draftTokensAccepted = draftTokensAccepted
    }
}

/// The finished result. `content`, `reasoningContent`, and `toolCalls` equal
/// the concatenation of the events streamed for it.
public struct EngineCompletion: Sendable {
    public var content: String
    public var reasoningContent: String?
    public var toolCalls: [ParsedToolCall]
    public var finishReason: EngineFinishReason
    public var usage: EngineUsage
    public var timings: EngineTimings

    public init(content: String,
                reasoningContent: String? = nil,
                toolCalls: [ParsedToolCall] = [],
                finishReason: EngineFinishReason,
                usage: EngineUsage,
                timings: EngineTimings = EngineTimings()) {
        self.content = content
        self.reasoningContent = reasoningContent
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
        self.timings = timings
    }
}

// MARK: - Errors

/// Errors the engine itself raises. A backend's own load or runtime failure
/// propagates unchanged; cancellation is always `CancellationError`.
public enum EngineError: Error, Equatable, Sendable, CustomStringConvertible {
    /// No model with this identifier is in the catalog.
    case unknownModel(String)
    /// The catalog found the model but declined it, with the reason.
    case modelNotRunnable(id: String, reason: String)
    /// No backend for this engine is linked into this build.
    case backendUnavailable(EngineKind)
    /// The request cannot run on this model. Raised by `prepare` only, before
    /// anything is streamed, so a client can still answer with a 400. `code`
    /// uses the server's spellings (`context_length_exceeded`,
    /// `invalid_chat_template`, ...).
    case invalidRequest(message: String, param: String?, code: String)
    /// The host's waiting line is full.
    case queueFull
    /// The host is shutting down and takes no more work.
    case shuttingDown
    /// The model was unloaded; it cannot prepare or generate any more.
    case modelUnloaded(String)

    public var description: String {
        switch self {
        case .unknownModel(let id): "unknown model \(id)"
        case .modelNotRunnable(let id, let reason): "model \(id) is not runnable: \(reason)"
        case .backendUnavailable(let engine): "no \(engine.rawValue) backend in this build"
        case .invalidRequest(let message, _, _): message
        case .queueFull: "generation queue is full"
        case .shuttingDown: "engine is shutting down"
        case .modelUnloaded(let id): "model \(id) was unloaded"
        }
    }
}
