import Foundation

// SHARED CONTRACT (App Program spec sections 4.3 and 8). The app talks to the
// engine only through `EngineServicing`. Views and view models import
// MferenceAppCore, never MferenceEngine or Mference directly. Changes to the
// types in this file go through one PR the coordinator approves; U2 owns the
// implementation (`EngineService`).

/// Which picker group a model belongs to (decision L2).
public enum ModelGroup: String, Sendable, Hashable, Codable, CaseIterable {
    case recommended
    case alsoOnThisMac
    case builtIntoMacOS
}

/// Stable identities for current models and the authors of saved answers.
public enum AppModel: String, Sendable, Hashable, Codable, CaseIterable, Identifiable {
    case gemma4_12b, minicpm5_15b, swiftQwen4, k2Horizon_3_7b, museGlimmer30B

    // Keep the authors of older messages decodable after an upgrade.
    case quick, deep, bonsai27b, inkling2Mini, qwen4, minicpm5, minicpm5_1b, maple
    /// Apple Foundation Models was also available in earlier chats.
    case apple

    /// The engine's model identifier (`EngineProductSlot.modelID`).
    public var modelID: String {
        switch self {
        case .gemma4_12b: "gemma4-12b-mference-v2-r4-q4_k_m"
        case .swiftQwen4: "swift-qwen4-35b-a3b-iq2_s"
        case .k2Horizon_3_7b: "k2-horizon-3.7b-pareto-q5_k_m"
        case .museGlimmer30B: "muse-glimmer-1.5-30b-exact-qad-2.5bpw"
        case .quick: "qwen3.5-4b"
        case .deep: "qwen3.8-27b"
        case .bonsai27b: "bonsai-2.5-27b-q2_0"
        case .inkling2Mini: "inkling-2-mini-ud-q4_k_xl"
        case .qwen4: "qwen4-35b-a3b"
        case .minicpm5_15b: "minicpm5-15b-a2.5b-q4_k_m"
        case .minicpm5: "minicpm5-2b-int4g64"
        case .minicpm5_1b: "minicpm5-1b-mlx-4bit"
        case .maple: "maple-preview-2bit-mlx"
        case .apple: "apple-foundation-model"
        }
    }

    public var id: String { modelID }

    /// Whether the in-process engine runs it (every model but `.apple`).
    public var isEngineModel: Bool { self != .apple }

    /// The models the engine, the model library and downloads list.
    public static let engineModels: [AppModel] = [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b,
                                                  .museGlimmer30B]

    public var isCurrent: Bool { Self.engineModels.contains(self) }

    /// R4's template opens a thought channel unless explicitly switched off.
    /// Match the direct-answer default in the composer and the engine.
    public var defaultThinking: Bool? { self == .gemma4_12b ? false : nil }

    /// An old preference can name a retired model. Keep that identity on the
    /// original answer, but never select it when starting a new conversation.
    static func currentSelection(_ value: Any?) -> AppModel? {
        guard let raw = value as? String, let model = AppModel(rawValue: raw), model.isCurrent else { return nil }
        return model
    }

    public init?(modelID: String) {
        guard let model = Self.allCases.first(where: { $0.modelID == modelID }) else { return nil }
        self = model
    }

    public var group: ModelGroup {
        switch self {
        case .gemma4_12b: .recommended
        case .quick, .deep, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B: .alsoOnThisMac
        case .bonsai27b, .inkling2Mini, .qwen4, .minicpm5_15b, .minicpm5, .minicpm5_1b, .maple: .alsoOnThisMac
        case .apple: .builtIntoMacOS
        }
    }

    /// Picker name ("Quick"), mockup 02b.
    public var name: String {
        switch self {
        case .gemma4_12b: "Gemma 4"
        case .swiftQwen4: "Swift-Qwen4"
        case .k2Horizon_3_7b: "Pico"
        case .museGlimmer30B: "Muse"
        case .quick: "Quick"
        case .deep: "Deep"
        case .bonsai27b: "Bonsai 2.5"
        case .inkling2Mini: "Inkling 2 Mini"
        case .qwen4: "Qwen 4"
        case .minicpm5: "MiniCPM5"
        case .minicpm5_1b: "MiniCPM5"
        case .minicpm5_15b: "MiniCPM5"
        case .maple: "Maple"
        case .apple: "Apple Intelligence"
        }
    }

    /// Short name on the composer button and under answers ("Quick 4B").
    public var shortName: String {
        switch self {
        case .gemma4_12b: "Gemma 4 12B"
        case .swiftQwen4: "Swift-Qwen4 35B"
        case .k2Horizon_3_7b: "Pico 3.7B"
        case .museGlimmer30B: "Muse 30B"
        case .quick: "Quick 4B"
        case .deep: "Deep 27B"
        case .bonsai27b: "Bonsai 27B"
        case .inkling2Mini: "Inkling 2"
        case .qwen4: "Qwen 4"
        case .minicpm5: "MiniCPM5"
        case .minicpm5_1b: "MiniCPM5 1B"
        case .minicpm5_15b: "MiniCPM5 15B"
        case .maple: "Maple"
        case .apple: AppleModelLabels.current.shortName
        }
    }

    /// The detail after the name in the picker ("12B · Mference R4").
    public var detail: String {
        switch self {
        case .gemma4_12b: "12B · Mference R4"
        case .swiftQwen4: "35B-A3B · IQ2_S"
        case .k2Horizon_3_7b: "K2-Horizon 3.7B"
        case .museGlimmer30B: "Muse Glimmer 1.5 30B"
        case .quick: "Qwen3.5 4B"
        case .deep: "Qwen3.8 27B · MTP"
        case .bonsai27b: "Ternary Qwen3.8 27B · MTP"
        case .inkling2Mini: "Looped MoE"
        case .qwen4: "35B-A3B · MTP"
        case .minicpm5: "2B"
        case .minicpm5_1b: "1B"
        case .minicpm5_15b: "15B-A2.5B"
        case .maple: "Preview"
        case .apple: AppleModelLabels.current.detail
        }
    }

    /// One-line description in the picker.
    public var summary: String {
        switch self {
        case .gemma4_12b: "Everyday chat, email, search and working with files."
        case .swiftQwen4: "A larger model for research, planning and complex text tasks."
        case .k2Horizon_3_7b: "Fast compact model for everyday chat, coding, and tools. Runs on 8 GB Macs."
        case .museGlimmer30B: "Larger text model for coding and multi-step work with tools. Thinks before every answer."
        case .quick: "Everyday chat, mail and web answers. Runs on every Mac and iPhone."
        case .deep: "Harder reasoning and long documents. Drafts several tokens at once."
        case .bonsai27b: "Deep-tier model in ternary weights, tuned for tool use. A third smaller than Deep."
        case .inkling2Mini: "Deep-tier mixture-of-experts model."
        case .qwen4: "Mixture-of-experts model. Drafts several tokens at once."
        case .minicpm5: "Very small and quick. Good for short replies."
        case .minicpm5_1b: "The smallest and fastest. Good for quick, short replies."
        case .minicpm5_15b: "Mixture-of-experts with 2.5B active. Kept fully in memory."
        case .maple: "Experimental model."
        case .apple: "Apple’s on-device model. Short chats and quick rewrites. Nothing to download."
        }
    }

    /// Engine label shown small in the picker and in Settings > Details only.
    public var engineLabel: String {
        switch self {
        case .gemma4_12b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B, .quick, .deep, .bonsai27b, .qwen4,
             .minicpm5_15b: "llama.cpp"
        case .inkling2Mini, .minicpm5, .minicpm5_1b, .maple: "Mference"
        case .apple: "Apple"
        }
    }

    /// Shown with a Preview badge: Maple only.
    public var isPreview: Bool { self == .maple }

    /// Whether the model can see images once its image-understanding add-on
    /// (the vision projector, `DownloadSource.imageUnderstanding`) is
    /// installed. Whether it is installed is
    /// `ModelOption.seesImages`.
    public var supportsImageUnderstanding: Bool {
        switch self {
        case .gemma4_12b, .quick, .deep, .bonsai27b: true
        case .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B: false
        case .inkling2Mini, .qwen4, .minicpm5_15b, .minicpm5, .minicpm5_1b, .maple, .apple: false
        }
    }

    /// Whether the model has a thinking switch. Pico always reasons: its
    /// template has no off setting and refuses the effort that "on" sends.
    /// Muse always reasons too: its template takes four levels, none of
    /// them off, and the chat keeps the template's own default.
    public var supportsThinking: Bool {
        switch self {
        case .gemma4_12b, .swiftQwen4, .quick, .deep, .bonsai27b, .inkling2Mini, .qwen4, .minicpm5_15b: true
        case .k2Horizon_3_7b, .museGlimmer30B, .minicpm5, .minicpm5_1b, .maple, .apple: false
        }
    }

    /// Whether a quick request (Answer now, a summary) can ask for less
    /// thinking (`GenerationOptions.thinking` false): off where the model
    /// has a switch, Muse's lowest level.
    public var canThinkLess: Bool { supportsThinking || self == .museGlimmer30B }
}

/// What the picker shows for one model (spec 4.3: Loaded / Ready / Loading /
/// Not installed).
public enum ModelAvailability: Sendable, Hashable {
    /// Resident in memory now.
    case loaded
    /// Installed and runnable; loads on first use.
    case ready
    /// Being loaded. Loads cannot be interrupted.
    case loading
    /// Being released (idle unload, swap, or quit).
    case unloading
    /// Not on this Mac, or the install was declined; `reason` is user-facing.
    case notInstalled(reason: String)
}

/// One row of the picker and the model library.
public struct ModelOption: Sendable, Hashable, Identifiable {
    public let model: AppModel
    public var availability: ModelAvailability
    /// A missing or already installed model that this Mac cannot offer.
    /// The picker must never suggest a download to solve this.
    public var isMemoryLimited: Bool
    /// Size on disk, 0 when not installed.
    public var sizeBytes: UInt64
    /// Context the engine resolves for this model, 0 when not installed.
    public var contextLength: Int
    /// Optional planning ceiling for text. Admission depends on live memory.
    public var textContextCeiling: Int?
    /// Install location, nil when not installed.
    public var location: URL?
    /// The model is installed with its image-understanding add-on next to it,
    /// so images reach it as pixels (`ChatTurn.images`).
    public var seesImages: Bool
    /// Size of that add-on on disk, 0 when not installed.
    public var imageUnderstandingBytes: UInt64
    /// The projector file the engine paired with the model (the app's
    /// download, the repository's name, or one the person put beside the
    /// model); nil when none.
    public var imageUnderstandingLocation: URL?

    public var id: String { model.modelID }

    public init(model: AppModel, availability: ModelAvailability, isMemoryLimited: Bool = false,
                sizeBytes: UInt64 = 0, contextLength: Int = 0, textContextCeiling: Int? = nil,
                location: URL? = nil,
                seesImages: Bool = false, imageUnderstandingBytes: UInt64 = 0,
                imageUnderstandingLocation: URL? = nil) {
        self.model = model
        self.availability = availability
        self.isMemoryLimited = isMemoryLimited
        self.sizeBytes = sizeBytes
        self.contextLength = contextLength
        self.textContextCeiling = textContextCeiling
        self.location = location
        self.seesImages = seesImages
        self.imageUnderstandingBytes = imageUnderstandingBytes
        self.imageUnderstandingLocation = imageUnderstandingLocation
    }
}

/// The engine's state, for the picker, the toolbar and Settings.
public struct EngineServiceStatus: Sendable, Hashable {
    public enum Phase: String, Sendable, Hashable { case empty, loading, ready, unloading }

    public var phase: Phase
    /// The model loaded and usable; nil while loading or unloading.
    public var residentModel: AppModel?
    /// The model being loaded or released.
    public var targetModel: AppModel?
    /// A generation is running.
    public var isGenerating: Bool
    /// Requests waiting their turn.
    public var queuedRequests: Int
    /// User-facing message for the most recent failed load, if any.
    public var lastLoadFailure: String?
    /// The model that most recent failed load was for (cleared with the
    /// message by the next successful load), so a library row can offer Retry.
    public var lastLoadFailureModel: AppModel?
    /// Bumped whenever the catalog changes (a download finished, a refresh
    /// found new installs). Subscribers that list models re-read `models()`
    /// when it changes.
    public var catalogRevision: Int

    public init(phase: Phase = .empty, residentModel: AppModel? = nil, targetModel: AppModel? = nil,
                isGenerating: Bool = false, queuedRequests: Int = 0, lastLoadFailure: String? = nil,
                lastLoadFailureModel: AppModel? = nil, catalogRevision: Int = 0) {
        self.phase = phase
        self.residentModel = residentModel
        self.targetModel = targetModel
        self.isGenerating = isGenerating
        self.queuedRequests = queuedRequests
        self.lastLoadFailure = lastLoadFailure
        self.lastLoadFailureModel = lastLoadFailureModel
        self.catalogRevision = catalogRevision
    }

    public static let empty = EngineServiceStatus()
}

/// A JSON value for tool schemas and tool-call arguments, so callers need not
/// import the engine's own type.
public indirect enum ToolJSON: Sendable, Hashable, Codable {
    case null
    case bool(Bool)
    case integer(Int64)
    case number(Double)
    case string(String)
    case array([ToolJSON])
    case object([String: ToolJSON])
}

/// A function the model may call (`web_search`, `open_page`, ...).
public struct ToolDefinition: Sendable, Hashable {
    public var name: String
    public var description: String
    /// JSON Schema of the arguments.
    public var parameters: ToolJSON

    public init(name: String, description: String, parameters: ToolJSON) {
        self.name = name
        self.description = description
        self.parameters = parameters
    }
}

/// A tool call the model made, or one replayed from history.
public struct ToolCall: Sendable, Hashable, Codable, Identifiable {
    public var id: String
    public var name: String
    public var arguments: ToolJSON
    /// The arguments exactly as the model wrote them.
    public var argumentsJSON: String

    public init(id: String, name: String, arguments: ToolJSON, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.arguments = arguments
        self.argumentsJSON = argumentsJSON
    }
}

/// A picture attached to a user turn: the encoded file (PNG, JPEG, HEIC, ...)
/// as ImageIO reads it. A model that sees images gets its pixels; any other
/// model never receives it (the turn's text carries what was read from it).
public struct ChatImage: Sendable, Hashable, Codable {
    public var data: Data

    public init(data: Data) {
        self.data = data
    }
}

/// One turn of history sent to the model.
public struct ChatTurn: Sendable, Hashable {
    public enum Role: String, Sendable, Hashable, Codable { case system, user, assistant, tool }

    public var role: Role
    public var content: String?
    /// Assistant thinking, replayed in history (engine contract).
    public var reasoning: String?
    /// Calls an assistant turn made.
    public var toolCalls: [ToolCall]
    /// For `role == .tool`: the call this result answers.
    public var toolCallID: String?
    /// For `role == .tool`: the tool's name.
    public var toolName: String?
    /// For `role == .user`: pictures, placed before the text. Sent only to a
    /// model that sees images (`ModelOption.seesImages`); dropped otherwise.
    public var images: [ChatImage]
    /// Local display metadata. The model receives the same content and images.
    var hasPartialFileText = false

    public init(role: Role, content: String?, reasoning: String? = nil, toolCalls: [ToolCall] = [],
                toolCallID: String? = nil, toolName: String? = nil, images: [ChatImage] = []) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.toolName = toolName
        self.images = images
    }
}

/// Per-request options. Sampling uses the model's own defaults unless
/// `temperature` is set.
public struct GenerationOptions: Sendable, Hashable {
    /// In-memory GGUF prefix ownership, separate from both disk features.
    var privatePrefixScope: UUID?
    var documentTicket: DocumentCache.Ticket?
    var qwenPagingScope: UUID?
    /// The caller sized `maximumCompletionTokens` for the visible answer alone
    /// (short mail, note, week or summary jobs). A model that always thinks
    /// (Muse) gets extra room above that cap for low-effort thinking; explicit
    /// hard caps (smoke, full chat, cutoff retries) leave this false.
    var allowsReasoningHeadroom = false
    /// Thinking on maps to reasoning effort `.xhigh`, off to `.off` (Muse,
    /// which has no off: `.low`); nil leaves the model's default.
    public var thinking: Bool?
    public var maximumCompletionTokens: Int
    /// Chat can compact older turns when preparation leaves too little room.
    /// Other clients retain the engine's normal output clamping.
    public var reservedAnswerTokens = 0
    public var tools: [ToolDefinition]
    public var temperature: Float?
    public var seed: UInt64?

    public init(thinking: Bool? = nil, maximumCompletionTokens: Int = 4_096,
                tools: [ToolDefinition] = [], temperature: Float? = nil, seed: UInt64? = nil) {
        self.thinking = thinking
        self.maximumCompletionTokens = maximumCompletionTokens
        self.tools = tools
        self.temperature = temperature
        self.seed = seed
    }
}

/// Why a generation ended.
public enum GenerationFinish: String, Sendable, Hashable, Codable {
    case stop, length, toolCalls
}

/// The summary that ends a successful generation.
public struct GenerationSummary: Sendable, Hashable {
    public var content: String
    public var reasoning: String?
    public var toolCalls: [ToolCall]
    public var finish: GenerationFinish
    public var promptTokens: Int
    public var completionTokens: Int
    public var prefillSeconds: Double?
    public var decodeSeconds: Double?
    /// Prompt tokens the engine reused from its cached prefix instead of
    /// reading them again; nil when the backend does not report it.
    public var cachedPromptTokens: Int?
    /// Completion tokens spent thinking, when the backend reports it.
    public var reasoningTokens: Int?
    /// Draft tokens proposed and accepted, for models with MTP draft
    /// decoding; nil for the others.
    public var draftTokensProposed: Int?
    /// True only when the loaded drafter prevents prefix reuse, including
    /// steps that did not propose draft tokens (for example a photo).
    public var draftDisablesReuse: Bool?
    public var draftTokensAccepted: Int?
    /// The oldest turns were left out so the chat fits the model's context
    /// (Apple's model, 4K tokens on most Macs); the chat shows a notice.
    public var historyTrimmed: Bool

    public init(content: String, reasoning: String?, toolCalls: [ToolCall], finish: GenerationFinish,
                promptTokens: Int, completionTokens: Int,
                prefillSeconds: Double? = nil, decodeSeconds: Double? = nil,
                cachedPromptTokens: Int? = nil, reasoningTokens: Int? = nil,
                draftTokensProposed: Int? = nil, draftTokensAccepted: Int? = nil,
                historyTrimmed: Bool = false) {
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.finish = finish
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
        self.cachedPromptTokens = cachedPromptTokens
        self.reasoningTokens = reasoningTokens
        self.draftTokensProposed = draftTokensProposed
        self.draftTokensAccepted = draftTokensAccepted
        self.historyTrimmed = historyTrimmed
    }
}

/// One element of a generation stream, in order: `prepared`, then any mix of
/// `content` / `reasoning` / `toolCall`, then `completed`.
public enum GenerationUpdate: Sendable, Hashable {
    /// The prompt was accepted; generation starts next.
    case prepared(promptTokens: Int, window: Int? = nil)
    case content(String)
    case reasoning(String)
    case toolCall(ToolCall)
    case completed(GenerationSummary)
}

/// One generation as an async sequence. Each iteration is one request,
/// started by `makeAsyncIterator()`; the iterator owns the request, so
/// releasing it (or cancelling the iterating task) cancels the request.
public struct GenerationStream: AsyncSequence, Sendable {
    public typealias Element = GenerationUpdate
    public typealias Continuation = AsyncThrowingStream<GenerationUpdate, any Error>.Continuation

    private let start: @Sendable (Continuation) -> Task<Void, Never>

    /// `start` launches the request, yields its updates into the
    /// continuation and finishes it; it must stop when its task is cancelled.
    public init(start: @escaping @Sendable (Continuation) -> Task<Void, Never>) {
        self.start = start
    }

    public func makeAsyncIterator() -> Iterator {
        let (elements, continuation) = AsyncThrowingStream<GenerationUpdate, any Error>.makeStream()
        let task = start(continuation)
        continuation.onTermination = { _ in task.cancel() }
        return Iterator(base: elements.makeAsyncIterator(), request: RequestHandle(task: task))
    }

    public struct Iterator: AsyncIteratorProtocol {
        var base: AsyncThrowingStream<GenerationUpdate, any Error>.Iterator
        let request: RequestHandle
        var completed = false

        /// Ends with `.completed`, or throws: a request that stops because
        /// the iterating task was cancelled throws `CancellationError`
        /// rather than ending quietly without a completion.
        public mutating func next() async throws -> GenerationUpdate? {
            let element = try await base.next()
            if case .completed? = element { completed = true }
            if element == nil, !completed { try Task.checkCancellation() }
            return element
        }
    }

    /// Cancels the request when the last iterator copy goes away.
    final class RequestHandle: Sendable {
        let task: Task<Void, Never>

        init(task: Task<Void, Never>) { self.task = task }

        deinit { task.cancel() }
    }
}

/// Errors the service throws, each with one user-facing message.
public enum EngineServiceError: Error, Sendable, Hashable {
    case unknownModel(String)
    case notInstalled(model: String, reason: String)
    case engineUnavailable
    case requestTooLarge(String)
    /// The model cannot run this request (template or option not supported).
    case invalidRequest(String)
    case busy
    case shuttingDown
    case modelUnloaded
    case loadFailed(String)
    /// Generation stopped on an engine error after it started.
    case generationFailed(String)

    /// The sentence the UI shows.
    public var userMessage: String {
        switch self {
        case .unknownModel: "That model is not available in this version of Mference."
        case .notInstalled(let model, _): "\(model) is not installed on this Mac."
        case .engineUnavailable: "This model's engine is not included in this build."
        case .requestTooLarge(let message): "This conversation is too long for the model. \(message)"
        case .invalidRequest(let message): "This model cannot answer that request: \(message)"
        case .busy: "Mference is busy with other requests. Try again in a moment."
        case .shuttingDown: "Mference is quitting."
        case .modelUnloaded: "The model was unloaded. Send the message again."
        case .loadFailed(let message): "The model could not be loaded: \(message)"
        case .generationFailed(let message): "The answer stopped because of an error: \(message)"
        }
    }
}

/// The app's one door to the engine (spec 4.3). One resident model, one
/// generation at a time (queued), swaps release the old model first.
public protocol EngineServicing: Sendable {
    /// Every product model, installed or not, in picker order.
    func models() async -> [ModelOption]
    /// Re-runs discovery (after a download finishes).
    func refreshCatalog() async
    /// The current status, readable without awaiting.
    var status: EngineServiceStatus { get }
    /// Status changes; yields the current status first.
    func statusUpdates() -> AsyncStream<EngineServiceStatus>
    /// Makes `model` resident (warm-up when a chat opens with it).
    func load(_ model: AppModel) async throws
    /// Releases the resident model after the running and queued requests.
    func unload() async throws
    /// Streams one generation, started when iteration starts. Cancelling the
    /// consuming task, or dropping the iterator (breaking out of the loop),
    /// stops it at the next token, even if the caller keeps the stream.
    func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream
    /// Stops the running generation, if any.
    func cancelActiveGeneration() async
    /// Unloads and refuses further work; call on quit.
    func shutdown() async
}
