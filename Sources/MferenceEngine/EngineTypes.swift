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
    /// Mference's own Swift/Metal runtime, reading a `.gturbo` install.
    case mference
    /// llama.cpp linked in-process, reading a `.gguf` file.
    case llamaCpp = "llama.cpp"
}

/// Known identifiers. Only `shipping` entries are discoverable in the
/// product scope. The remaining identities support explicit developer use.
///
/// The raw value is a short internal name; `modelID` is the stable identifier
/// clients send. The native identifiers are the ones `MferenceServer` already
/// used for these families, so existing clients keep working.
public enum EngineProductSlot: String, Sendable, Hashable, Codable, CaseIterable {
    case gemma4_12b
    case swiftQwen4

    /// In first-install order. Never use allCases for a product picker.
    public static let shipping: [Self] = [.gemma4_12b, .minicpm5_15b, .swiftQwen4]

    var weights: (architecture: String, files: [ProductWeights.File])? {
        switch self {
        case .gemma4_12b: ("gemma4", [ProductWeights.gemmaR4])
        case .minicpm5_15b: ("minicpm5_moe", [ProductWeights.miniCPM15])
        case .swiftQwen4: ("qwen4exp", [ProductWeights.swiftQwen4, ProductWeights.swiftQwen4Table])
        default: nil
        }
    }

    /// Quick: `unsloth/Qwen3.5-4B-GGUF`, `Qwen3.5-4B-UD-Q4_K_XL.gguf`.
    case quick
    /// Deep: `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`,
    /// `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, decoded with MTP.
    case deep
    /// Ternary Bonsai 2.5 27B: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`,
    /// `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` (ternary Qwen3.8-27B in
    /// llama.cpp's stock `Q2_0`, Hadamard-rotated), decoded with MTP.
    case bonsai27b
    /// MiniCPM5 15B-A2.5B: `bartowski/MiniCPM5-15B-A2.5B-GGUF`,
    /// `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (OpenBMB's sparse MoE, 2.5B active,
    /// llama.cpp's `minicpm5_moe` architecture). Text only, no MTP head.
    case minicpm5_15b
    /// Native Qwen 3.6 35B-A3B install.
    case qwen36
    /// Native MiniCPM5-2B install.
    case minicpm5
    /// Native MiniCPM5-1B install: `openbmb/MiniCPM5-1B-MLX`, the vendor's
    /// MLX INT4 conversion, copied unchanged by `MferenceRepack --model
    /// minicpm5-1b`.
    case minicpm5_1b
    /// Native Maple Preview install.
    case maple
    /// Native Inkling 2 Mini install: `unsloth/Inkling-2-Mini-GGUF`,
    /// `Inkling-2-Mini-UD-Q4_K_XL`, copied byte for byte by `MferenceRepack
    /// --model inkling2mini`. Offered on Macs with 32 GB or more.
    case inkling2Mini
    /// Qwen4 35B-A3B: `unsloth/Qwen4-35B-A3B-GGUF` at revision `baa46a43`,
    /// `UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-0000{1,2}-of-00002.gguf`. A split
    /// GGUF: the first file is the model (with its MTP head), the second
    /// holds only the n-gram table (`per_layer_token_embd`, IQ4_NL), which
    /// llama.cpp reads lazily. Offered on Macs with 32 GB or more.
    case qwen4

    public var modelID: String {
        switch self {
        case .gemma4_12b: "gemma4-12b-mference-v2-r4-q4_k_m"
        case .swiftQwen4: "swift-qwen4-35b-a3b-iq2_s"
        case .quick: "qwen3.5-4b"
        case .deep: "qwen3.8-27b"
        case .bonsai27b: "bonsai-2.5-27b-q2_0"
        case .minicpm5_15b: "minicpm5-15b-a2.5b-q4_k_m"
        case .qwen36: "qwen3.6-35b-a3b"
        case .minicpm5: "minicpm5-2b-int4g64"
        case .minicpm5_1b: "minicpm5-1b-mlx-4bit"
        case .maple: "maple-preview-2bit-mlx"
        case .inkling2Mini: "inkling-2-mini-ud-q4_k_xl"
        case .qwen4: "qwen4-35b-a3b"
        }
    }

    public var displayName: String {
        switch self {
        case .gemma4_12b: "Gemma 4 12B · Mference R4"
        case .swiftQwen4: "Swift-Qwen4 35B-A3B"
        case .quick: "Quick (Qwen3.5 4B)"
        case .deep: "Deep (Qwen3.8 27B)"
        case .bonsai27b: "Bonsai 2.5 27B (ternary Qwen3.8 27B)"
        case .minicpm5_15b: "MiniCPM5 15B-A2.5B"
        case .qwen36: "Qwen 3.6 35B-A3B"
        case .minicpm5: "MiniCPM5 2B"
        case .minicpm5_1b: "MiniCPM5 1B"
        case .maple: "Maple Preview"
        case .inkling2Mini: "Inkling 2 Mini"
        case .qwen4: "Qwen4 35B-A3B"
        }
    }

    public var engine: EngineKind {
        switch self {
        case .gemma4_12b, .swiftQwen4, .quick, .deep, .bonsai27b, .minicpm5_15b, .qwen4: .llamaCpp
        case .qwen36, .minicpm5, .minicpm5_1b, .maple, .inkling2Mini: .mference
        }
    }

    /// The least physical memory a Mac needs for the product to offer this
    /// model, or nil for no floor of the engine's own. Discovery skips the
    /// slot's install below it, with `memoryFloorReason`. (Deep's rule, more
    /// than 16 GB, is the app's: it is still offered there with approval.)
    public var minimumPhysicalMemory: UInt64? {
        switch self {
        case .gemma4_12b, .minicpm5_15b: 16 << 30
        case .inkling2Mini, .qwen4, .swiftQwen4: 32 << 30
        case .quick, .deep, .bonsai27b, .qwen36, .minicpm5, .minicpm5_1b, .maple: nil
        }
    }

    /// Whether the slot is served only from a file with an MTP (nextn) head:
    /// the GGUF models whose product file is an `-mtp` file. Qwen4's pinned
    /// file carries its head without the name, so it is not checked here.
    public var requiresMTP: Bool {
        switch self {
        case .deep, .bonsai27b: true
        case .gemma4_12b, .swiftQwen4, .quick, .minicpm5_15b, .qwen36, .minicpm5, .minicpm5_1b, .maple, .inkling2Mini, .qwen4: false
        }
    }

    /// The context the product's memory estimates assume (32K tokens).
    public static let estimateContextTokens = 32_768

    /// The bytes this model keeps resident with `installBytes` on disk on a
    /// Mac with `physicalMemory`, at `contextTokens`, when the runtime can
    /// say before loading it; nil for the models it cannot (the app then uses
    /// its own profile). Inkling 2 Mini: `Inkling2MemoryFootprint`, which
    /// follows the runtime's expert residency plan.
    public func estimatedResidentBytes(installBytes: UInt64, physicalMemory: UInt64,
                                       contextTokens: Int = EngineProductSlot.estimateContextTokens) -> UInt64? {
        switch self {
        case .inkling2Mini:
            Inkling2MemoryFootprint.estimate(installBytes: installBytes, physicalMemory: physicalMemory)?
                .bytes(contextTokens: contextTokens)
        case .gemma4_12b, .swiftQwen4, .minicpm5_15b:
            ggufResidentBytes(installBytes: installBytes, contextTokens: contextTokens)
        case .quick, .deep, .bonsai27b, .qwen36, .minicpm5, .minicpm5_1b, .maple, .qwen4: nil
        }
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
    /// `general.architecture`, for example `qwen35`.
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
    /// A `.gturbo` install directory. `checkpointID` is the manifest's model
    /// identifier, which tells checkpoint variants of one family apart.
    case gturbo(family: ModelFamily, checkpointID: String?)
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
    /// The `.gturbo` directory or the `.gguf` file.
    public let location: URL
    /// Bytes on disk: the whole install directory, or the GGUF file.
    public let sizeBytes: UInt64
    /// The model's native maximum context. The context a loaded model actually
    /// runs with is `EngineModelTraits.maxContext`.
    public let contextLength: Int
    /// The product slot this model fills, or nil for a model listed only by
    /// the developer scope `EngineCatalogScope.all`.
    public let product: EngineProductSlot?
    /// The most context this Mac's memory allows the model, below its native
    /// context, or nil for none (`ModelFamily.memoryContextCap`: Inkling 2 on
    /// hosts under 48 GB). Any request, `max` included, is lowered to it.
    public let hostContextCap: Int?
    /// The vision projector discovery paired with a GGUF model, or nil. With
    /// one, the loaded model accepts images (`EngineModelTraits.supportsVision`).
    public let visionProjector: EngineVisionProjector?

    /// The context a GGUF model runs with when none is requested (spec
    /// section 3); a backend may still lower it where memory requires.
    public static let defaultGGUFContext = 32_768

    /// The context this model runs with for a requested context, as listed in
    /// `/v1/models` before anything is loaded. Nil asks for the default: the
    /// native maximum of a `.gturbo` install (the server's `--max-context
    /// max`), `defaultGGUFContext` for a GGUF. A GGUF never runs past its
    /// native context; a `.gturbo` model never past its `hostContextCap`.
    public func resolvedContext(requested: Int?) -> Int {
        switch format {
        case .gturbo:
            let context = requested ?? contextLength
            return hostContextCap.map { min(context, $0) } ?? context
        case .gguf:
            return min(requested ?? Self.defaultGGUFContext, contextLength)
        }
    }

    /// The context this model runs with under `options`: the request for its
    /// own format, resolved as `resolvedContext(requested:)` does.
    public func resolvedContext(options: EngineLoadOptions) -> Int {
        switch format {
        case .gturbo:
            let resolved = resolvedContext(requested: options.nativeMaxContext)
            return options.preferredTextWindow == nil ? resolved : min(resolved, contextLength)
        case .gguf: return resolvedContext(requested: options.ggufMaxContext)
        }
    }

    public init(id: String,
                displayName: String,
                engine: EngineKind,
                format: EngineModelFormat,
                location: URL,
                sizeBytes: UInt64,
                contextLength: Int,
                product: EngineProductSlot?,
                hostContextCap: Int? = nil,
                visionProjector: EngineVisionProjector? = nil) {
        self.id = id
        self.displayName = displayName
        self.engine = engine
        self.format = format
        self.location = location
        self.sizeBytes = sizeBytes
        self.contextLength = contextLength
        self.product = product
        self.hostContextCap = hostContextCap
        self.visionProjector = visionProjector
    }

    /// The same model with `projector` paired, or unpaired with nil.
    public func pairing(_ projector: EngineVisionProjector?) -> EngineModelDescriptor {
        EngineModelDescriptor(id: id, displayName: displayName, engine: engine, format: format,
                              location: location, sizeBytes: sizeBytes, contextLength: contextLength,
                              product: product, hostContextCap: hostContextCap,
                              visionProjector: projector)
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
}

/// Whether a backend may use draft (speculative) decoding, such as Deep's MTP
/// head. A backend uses it only where it is greedy-exact.
public enum EngineDraftDecoding: String, Sendable, Hashable {
    /// The backend's default for the model: MTP on for Deep.
    case automatic
    case off
}

/// Options applied when a model is loaded. One value serves every backend; a
/// backend ignores the fields that do not apply to it.
public struct EngineLoadOptions: Sendable, Equatable {
    /// The server's `--max-context` default, applied to native models.
    public static let defaultNativeMaxContext = 16_384

    /// Context for `.gturbo` models; nil is each model's native maximum.
    /// Defaults to the server's `--max-context` default.
    public var nativeMaxContext: Int?

    /// Mference uses a single text budget for discovery and live loads.
    /// Library and server clients keep their existing defaults.
    public static let standardApp: Self = {
        let window = 65_536
        var options = Self(nativeMaxContext: window, growTextContext: true, kvCacheType: .q8_0)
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
    public var integrityPolicy: ModelIntegrityPolicy
    public var shadowPrefetchBudget: Int?
    public var prefillChunkTokens: Int?
    public var reserveFullKV: Bool

    public init(nativeMaxContext: Int? = EngineLoadOptions.defaultNativeMaxContext,
                ggufMaxContext: Int? = nil,
                growTextContext: Bool = false,
                kvCacheType: EngineKVCacheType = .f16,
                draftDecoding: EngineDraftDecoding = .automatic,
                promptCacheMode: EnginePromptCacheMode = .multiPrefix,
                promptCacheBytes: EnginePromptCacheBytes = .auto,
                integrityPolicy: ModelIntegrityPolicy = .trustedReceiptWhenValid,
                shadowPrefetchBudget: Int? = nil,
                prefillChunkTokens: Int? = nil,
                reserveFullKV: Bool = false) {
        self.nativeMaxContext = nativeMaxContext
        self.ggufMaxContext = ggufMaxContext
        self.growTextContext = growTextContext
        self.kvCacheType = kvCacheType
        self.draftDecoding = draftDecoding
        self.promptCacheMode = promptCacheMode
        self.promptCacheBytes = promptCacheBytes
        self.integrityPolicy = integrityPolicy
        self.shadowPrefetchBudget = shadowPrefetchBudget
        self.prefillChunkTokens = prefillChunkTokens
        self.reserveFullKV = reserveFullKV
    }
}

/// What a loaded model supports, known only once it is loaded (the chat
/// dialect, for example, comes from the loaded tokenizer, not the family).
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
    /// Optional encrypted first-document prefix for ordinary Quick and MiniCPM5 15B.
    public var prefixFile: EnginePrefixFile? = nil
    public var messages: [MFTokenizer.Message]
    public var tools: [MFTokenizer.FunctionDefinition]
    /// Sampling and stop strings. `maxNewTokens` is ignored; the cap is
    /// `maximumCompletionTokens`, further limited by the context left.
    public var generationConfig: GenerationConfig
    public var maximumCompletionTokens: Int
    public var reasoningEffort: QwenReasoningEffort?
    public var preserveThinking: Bool
    /// Inkling 2's own effort names beyond the four `reasoningEffort` has
    /// (`minimal`, `high`, `max`); used by that dialect only.
    public var inkling2Effort: MFTokenizer.Inkling2Effort?
    /// `reasoningEffort` stands for a bare "thinking on" (the server's
    /// `enable_thinking: true` with no effort named), not a chosen level. A
    /// GGUF template is then rendered as llama-server renders it: with
    /// `enable_thinking` only, so the template applies its own default
    /// effort (Qwen4's `high`). Native models ignore it.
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
                inkling2Effort: MFTokenizer.Inkling2Effort? = nil,
                effortFromThinkingSwitch: Bool = false,
                media: [Int: [EngineMedia]] = [:]) {
        self.messages = messages
        self.tools = tools
        self.generationConfig = generationConfig
        self.maximumCompletionTokens = maximumCompletionTokens
        self.reasoningEffort = reasoningEffort
        self.preserveThinking = preserveThinking
        self.inkling2Effort = inkling2Effort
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
    /// Operator-only runtime diagnostics from the native backend, never part
    /// of an API response body.
    public var diagnostics: RuntimeDiagnostics?

    public init(content: String,
                reasoningContent: String? = nil,
                toolCalls: [ParsedToolCall] = [],
                finishReason: EngineFinishReason,
                usage: EngineUsage,
                timings: EngineTimings = EngineTimings(),
                diagnostics: RuntimeDiagnostics? = nil) {
        self.content = content
        self.reasoningContent = reasoningContent
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
        self.timings = timings
        self.diagnostics = diagnostics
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
