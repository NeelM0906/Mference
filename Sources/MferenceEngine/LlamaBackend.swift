import Foundation
import LlamaCpp
import Mference
import Metal

/// Failures of the llama.cpp backend itself. Request problems are
/// `EngineError.invalidRequest`; cancellation is `CancellationError`.
public enum LlamaBackendError: Error, Equatable, Sendable, CustomStringConvertible {
    /// The descriptor is not a `.gguf` model.
    case notGGUF(String)
    case modelLoadFailed(String)
    case contextCreationFailed(String)
    case memoryUnavailable
    case vocabularyUnavailable
    /// The GGUF carries no `tokenizer.chat_template`.
    case missingChatTemplate(String)
    case invalidChatTemplate(String)
    /// The vocabulary lacks a special token the chat dialect needs.
    case unsupportedTokenizer(String)
    /// `llama_decode` failed with this status.
    case decodeFailed(Int32)
    case rollingUnavailable
    /// llama.cpp could not create the MTP draft context.
    case draftContextFailed(String)
    /// The vision projector could not be loaded or used.
    case projectorFailed(String)

    public var description: String {
        switch self {
        case .notGGUF(let id): "model \(id) is not a GGUF file"
        case .modelLoadFailed(let path): "llama.cpp could not load \(path)"
        case .contextCreationFailed(let id): "llama.cpp could not create a context for \(id)"
        case .memoryUnavailable: "There isn’t enough free memory for this request. Close other apps or shorten the conversation and try again."
        case .vocabularyUnavailable: "the GGUF model has no vocabulary"
        case .missingChatTemplate(let id): "model \(id) has no chat template in its GGUF metadata"
        case .invalidChatTemplate(let reason): "the GGUF chat template does not parse: \(reason)"
        case .unsupportedTokenizer(let reason): "unsupported GGUF tokenizer: \(reason)"
        case .rollingUnavailable: "Qwen 4 could not access temporary context storage. Check free space and memory, then retry."
        case .decodeFailed(let status): "llama_decode failed with status \(status)"
        case .draftContextFailed(let id): "llama.cpp could not create the MTP draft context for \(id)"
        case .projectorFailed(let reason): "the vision projector failed: \(reason)"
        }
    }
}

/// Runs `.gguf` models through llama.cpp, linked in-process.
///
/// A load maps the file (`use_mmap`; the weights never pass through Swift
/// memory), offloads every layer to Metal when the device supports
/// llama.cpp's fast paths (otherwise the CPU backend, which is faster on
/// paravirtual GPUs in VMs). Fixed allocations use the configured limit;
/// Muse's default one may be smaller (`LlamaKVCapacity.reserveFixed`).
/// Adaptive text sessions wait for a rendered prompt before sizing the KV
/// cache. `EngineHost` loads only with no other model
/// resident, and `LlamaModel.unload` frees the context and the model before the
/// host drops it.
///
/// A descriptor with a `visionProjector` loads as a vision model when the
/// file's header says it has a vision encoder; the projector itself loads
/// (`mtmd_init_from_file`) on the first request that carries an image, so a
/// text-only session never pays its memory.
public struct LlamaBackend: EngineBackend {
    public var engine: EngineKind { .llamaCpp }

    /// llama.cpp's default logical and physical batch sizes (`n_batch`,
    /// `n_ubatch`); prompts prefill in `logicalBatch`-token chunks exactly as
    /// the upstream tools do, so their logits match.
    public static let logicalBatch = 2048
    public static let physicalBatch = 512
    /// Tokens the MTP head drafts per step: llama.cpp's default
    /// (`--spec-draft-n-max`).
    public static let draftLimit = 3

    public init() {}

    // More queries per expert at small contexts. Keep logical chunks unchanged.
    // Above 32K the adaptive Q8 plan can use 1,024 within its ordinary
    // graph budget. A wider batch requires a second live reservation.
    static func miniBatch(physicalMemory: UInt64, workingSet: UInt64, context: Int,
                          adaptiveText: Bool = false, precision: EngineKVCacheType = .f16) -> Int {
        guard physicalMemory >= 32 << 30, workingSet >= 20 << 30, context >= logicalBatch else {
            return physicalBatch
        }
        if context <= EngineModelDescriptor.defaultGGUFContext { return logicalBatch }
        return adaptiveText && precision == .q8_0 && context <= 65_536 ? 1_024 : physicalBatch
    }

    /// Below 32 rows MiniCPM uses per-expert vector products instead of
    /// grouped matrix products. Keep that last physical batch separate when
    /// a wider batch would absorb it and change the reference arithmetic.
    static func miniPrefillCount(_ count: Int, width: Int) -> Int {
        let tail = count % physicalBatch
        guard width > physicalBatch, (1..<32).contains(tail), count % width > tail else { return count }
        return count - tail
    }

    /// Whether the default Metal device can run llama.cpp's fast kernel
    /// paths — the same `supportsFamily(.apple7)` capability ggml-metal
    /// checks before enabling simdgroup matrix multiply. False when there
    /// is no GPU, or the GPU is a paravirtual device capped at Apple5.
    static func metalSupportsFastPaths() -> Bool {
        guard let device = MetalContext.makeSystemDefaultDevice() else { return false }
        return device.supportsFamily(.apple7)
    }

    /// Picks llama.cpp's `n_gpu_layers`: full Metal offload when the device
    /// supports the fast kernel paths, CPU otherwise; an explicit
    /// `MFERENCE_LLAMA_GPU_LAYERS` override wins either way.
    static func gpuLayerCount(supportsFastPaths: Bool, override: Int32? = nil) -> Int32 {
        if let override { return override }
        return supportsFastPaths ? -1 : 0
    }

    public func load(_ descriptor: EngineModelDescriptor,
                     options: EngineLoadOptions) async throws -> any EngineModel {
        guard case .gguf(let metadata) = descriptor.format else {
            throw LlamaBackendError.notGGUF(descriptor.id)
        }
        let physical = ProcessInfo.processInfo.physicalMemory
        if let reason = descriptor.product?.memoryFloorReason(physicalMemory: physical) {
            throw EngineError.modelNotRunnable(id: descriptor.id, reason: reason)
        }
        if descriptor.product != nil,
           !LlamaKVCapacity.pressureIsNormal() || LiveMemoryBudget.shared.pressure != .normal {
            throw LlamaBackendError.memoryUnavailable
        }
        let options = LlamaKVCapacity.resolved(descriptor, options: options, physical: physical)
        let checkpointLimit = LlamaRecurrentCheckpoint.limit(for: descriptor, options: options)
        // Charge the optional recurrent state before mapping the weights.
        // After a large prefill the file-cache lower bound is often zero.
        let slot = LlamaRecurrentCheckpoint.reserve(limit: checkpointLimit, loading: true)
        LlamaRuntime.initialize()
        // MTP: load the nextn head too, then decode speculatively with
        // llama.cpp's draft-mtp unless draft decoding is off.
        let wantsDraft = metadata.hasMTP && options.draftDecoding != .off

        var modelParams = llama_model_default_params()
        // Offload every layer to Metal, unless the device can't run the fast
        // kernel paths llama.cpp needs. ggml-metal's simdgroup matrix-multiply
        // path requires MTLGPUFamilyApple7; paravirtual GPUs in virtual
        // machines report Apple5 and decode slower than the CPU backend, so
        // keep the model on CPU there. On real Apple silicon (M1 and later)
        // the check always passes and the offload decision is unchanged.
        let gpuOverride = ProcessInfo.processInfo.environment["MFERENCE_LLAMA_GPU_LAYERS"]
            .flatMap(Int32.init)
        modelParams.n_gpu_layers = Self.gpuLayerCount(
            supportsFastPaths: Self.metalSupportsFastPaths(), override: gpuOverride)
        // Map the file, never read it into process memory; no mlock.
        modelParams.load_mode = LLAMA_LOAD_MODE_MMAP
        modelParams.load_mtp = wantsDraft
        let modelPointer = try Self.openModel(descriptor, params: modelParams)
        let handle = LlamaModelHandle(modelPointer)
        if descriptor.product == .gemma4_12b {
            guard llama_model_n_swa(modelPointer) == LlamaKVCapacity.gemmaWindow,
                  llama_model_n_layer(modelPointer) == 48, llama_model_n_embd(modelPointer) == 3_840,
                  llama_model_n_layer_nextn(modelPointer) == 0 else {
                handle.free()
                throw EngineError.modelNotRunnable(id: descriptor.id, reason: "Unexpected Gemma 4 R4 attention layout.")
            }
        }
        if descriptor.product == .museGlimmer30B {
            guard llama_model_n_swa(modelPointer) == LlamaKVCapacity.museWindow,
                  llama_model_n_layer(modelPointer) == 52, llama_model_n_embd(modelPointer) == 6_656,
                  llama_model_n_head_kv(modelPointer) == 2, llama_model_n_layer_nextn(modelPointer) == 0 else {
                handle.free()
                throw EngineError.modelNotRunnable(id: descriptor.id, reason: "Unexpected Muse Glimmer attention layout.")
            }
        }

        guard let templatePointer = llama_model_chat_template(modelPointer, nil) else {
            handle.free()
            throw LlamaBackendError.missingChatTemplate(descriptor.id)
        }
        let vocabulary: LlamaVocabulary
        let tokenizer: MFTokenizer
        let template: LlamaChatTemplate
        do {
            vocabulary = try LlamaVocabulary(model: handle)
            do {
                tokenizer = try MFTokenizer(tokenizer: vocabulary)
            } catch {
                throw LlamaBackendError.unsupportedTokenizer("\(error)")
            }
            template = try LlamaChatTemplate(source: String(cString: templatePointer),
                                             bosToken: vocabulary.bosToken,
                                             eosToken: vocabulary.eosToken)
        } catch {
            handle.free()
            throw error
        }

        let useDraft = wantsDraft && llama_model_n_layer_nextn(modelPointer) > 0
        var contextTokens = descriptor.resolvedContext(options: options)
        let growth = modelParams.n_gpu_layers == 0 ? nil : LlamaKVCapacity.automatic(descriptor, options: options)
        let precision: EngineKVCacheType = options.growTextContext && growth == nil ? .f16 : options.kvCacheType
        // With adaptive text capacity, wait for the first rendered prompt.
        // Fixed contexts (including archival contexts) remain eager.
        var context: OpaquePointer?
        var mtp: OpaquePointer?
        if growth == nil {
            do {
                let hold: LiveMemoryBudget.Reservation?
                let muse = descriptor.product == .museGlimmer30B
                if descriptor.product == .gemma4_12b || muse, modelParams.n_gpu_layers != 0 {
                    var fixedOptions = options
                    fixedOptions.kvCacheType = precision
                    guard let layout = LlamaKVCapacity(descriptor, options: fixedOptions),
                          let allocation = layout.reserveFixed(
                              contextTokens, requested: options.ggufMaxContext != nil, declined: {
                                  fputs("[kv] declined \(muse ? "muse" : "gemma")-fixed \($0)\n", stderr)
                              }) else {
                        throw LlamaBackendError.memoryUnavailable
                    }
                    contextTokens = allocation.positions
                    hold = allocation.reservation
                } else {
                    hold = nil
                }
                defer { hold?.release() }
                (context, mtp) = try Self.makeContexts(modelPointer, descriptor: descriptor, tokens: contextTokens,
                                                      useDraft: useDraft, precision: precision)
            } catch {
                handle.free()
                throw error
            }
        }
        let projector = descriptor.visionProjector.map(\.location).flatMap { url in
            mtmd_get_cap_from_file(url.path).inp_vision ? url : nil
        }
        return LlamaModel(descriptor: descriptor, handle: handle, context: context, useDraft: useDraft,
                          precision: precision, requestedContext: contextTokens,
                          vocabulary: vocabulary, tokenizer: tokenizer, template: template,
                          batchSize: Self.logicalBatch, mtp: mtp, draftLimit: Self.draftLimit,
                          cacheMode: options.promptCacheMode, cacheBytes: options.promptCacheBytes,
                          projector: projector, projectorUsesGPU: modelParams.n_gpu_layers != 0,
                          growth: growth, checkpoint: slot, checkpointLimit: checkpointLimit)
    }

    /// Opens the descriptor's weights. Every model is opened by its first file,
    /// with llama.cpp's default lazy policy. Swift-Qwen4 with its compact table
    /// is opened from both paths, and the table is always read on demand: the
    /// default policy reads a table of 4 GiB or less up front. The loaders are
    /// parameters so tests can check the request without a model.
    static func openModel(
        _ descriptor: EngineModelDescriptor, params: llama_model_params,
        fromFile: (String, llama_model_params) -> OpaquePointer? = { llama_model_load_from_file($0, $1) },
        fromSplits: ([String], llama_model_params) -> OpaquePointer? = { SwiftCompactTable.load($0, $1) }
    ) throws -> OpaquePointer {
        let main = descriptor.location.path
        let model: OpaquePointer?
        if let table = SwiftCompactTable.url(for: descriptor) {
            try SwiftCompactTable.validate(table)
            var params = params
            params.lazy_mode = LLAMA_LAZY_MODE_ON
            model = fromSplits([main, table.path], params)
        } else {
            model = fromFile(main, params)
        }
        guard let model else { throw LlamaBackendError.modelLoadFailed(main) }
        return model
    }

    /// Keep target and draft parameters identical across initial loads and growth.
    static func contextParameters(_ descriptor: EngineModelDescriptor, tokens contextTokens: Int,
                                  useDraft: Bool, precision: EngineKVCacheType = .f16,
                                  adaptiveText: Bool = false, rolling: QwenRollingStore? = nil)
        throws -> (llama_context_params, mference_mtp_params) {
        guard contextTokens > 0, contextTokens <= min(descriptor.contextLength, Int(Int32.max) - 255) else {
            throw EngineError.modelNotRunnable(id: descriptor.id, reason: "Invalid GGUF context size.")
        }
        let gemma = descriptor.product == .gemma4_12b
        if gemma {
            guard !useDraft, LlamaKVCapacity(descriptor, options: .init()) != nil else {
                throw EngineError.modelNotRunnable(id: descriptor.id, reason: "Unexpected Gemma 4 R4 checkpoint.")
            }
        }
        let muse = descriptor.product == .museGlimmer30B
        if muse {
            guard !useDraft, LlamaKVCapacity(descriptor, options: .init()) != nil else {
                throw EngineError.modelNotRunnable(id: descriptor.id, reason: "Unexpected Muse Glimmer checkpoint.")
            }
        }
        var contextParams = llama_context_default_params()
        contextParams.n_ctx = UInt32(contextTokens)
        contextParams.n_batch = UInt32(Self.logicalBatch)
        let adaptiveQwen = adaptiveText && descriptor.product == .swiftQwen4
        let qwen = adaptiveQwen && precision != .f16
        var batch = qwen ? LlamaKVCapacity.qwenBatch(contextTokens) : Self.physicalBatch
        if (descriptor.product == .minicpm5_15b || descriptor.product == .k2Horizon_3_7b), !useDraft,
           ProcessInfo.processInfo.environment["MFERENCE_LLAMA_GPU_LAYERS"] == nil,
           ProcessInfo.processInfo.environment["GGML_METAL_TENSOR_ENABLE"] == nil,
           let device = MetalContext.makeSystemDefaultDevice(), device.supportsFamily(.apple7),
           !device.supportsFamily(.apple10) {
            batch = miniBatch(physicalMemory: ProcessInfo.processInfo.physicalMemory,
                              workingSet: device.recommendedMaxWorkingSetSize, context: contextTokens,
                              adaptiveText: adaptiveText, precision: precision)
        }
        contextParams.n_ubatch = UInt32(rolling?.batch ?? batch)
        // The local cache needs only Gemma's attention window plus one
        // physical batch. The eight full-attention layers keep every token.
        if gemma { contextParams.swa_full = false }
        // Muse keeps every position of its local layers too. Any prefix the
        // context holds can then be reused after a rewind of any length: an
        // edited turn, a client that drops old reasoning, or a new chat with
        // the same instructions and tools.
        if muse { contextParams.swa_full = true }
        if !useDraft && (gemma || muse || descriptor.product == .minicpm5_15b || descriptor.product == .k2Horizon_3_7b || adaptiveQwen) {
            // Only the last prompt token needs logits. Speculative verification
            // above one token needs its own, wider output matrix.
            contextParams.n_outputs_max = 1
            contextParams.n_outputs_max_per_seq = 1
        }
        contextParams.n_seq_max = 1
        contextParams.no_perf = true
        var draftParams = mference_mtp_default_params()
        precision.apply(target: &contextParams, draft: &draftParams)
        draftParams.n_draft_max = Int32(Self.draftLimit)
        draftParams.n_batch = Int32(Self.logicalBatch)
        draftParams.n_ubatch = Int32(contextParams.n_ubatch)
        draftParams.n_threads = contextParams.n_threads
        draftParams.n_threads_batch = contextParams.n_threads_batch
        if useDraft {
            // Recurrent rollback and per-step outputs, as llama.cpp's tools
            // create the target context for draft-mtp.
            mference_mtp_target_params(&contextParams, draftParams)
        }
        draftParams.compact_index = qwen && contextTokens > EngineModelDescriptor.defaultGGUFContext
        draftParams.rolling = rolling?.binding ?? mference_qsa_io()
        return (contextParams, draftParams)
    }

    /// The caller holds the entire KV + 1 GiB graph reservation throughout.
    /// Only the longer Q8 window needs an extra 512 MiB to try a wider graph.
    static func makeAdaptiveMiniContext<Result>(
        _ params: llama_context_params, budget: LiveMemoryBudget = .shared,
        normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal,
        create: (llama_context_params) -> Result?
    ) throws -> Result? {
        func checkPressure() throws {
            let normal = normalPressure() && budget.pressure == .normal
            try Task.checkCancellation()
            guard normal else { throw LlamaBackendError.memoryUnavailable }
        }
        func attempt(_ candidate: llama_context_params) throws -> Result? {
            try Task.checkCancellation()
            // Hand a successful pointer to the owner before checking cancellation again.
            if let target = create(candidate) { return target }
            try Task.checkCancellation()
            return nil
        }
        guard params.n_ubatch == 1_024, params.n_batch == 2_048, params.n_outputs_max == 1,
              params.n_ctx > 32_768, params.n_ctx <= 65_536,
              params.type_k == GGML_TYPE_Q8_0, params.type_v == GGML_TYPE_Q8_0 else {
            if let context = try attempt(params) { return context }
            // Short adaptive windows already start wide. Retry once inside
            // the same reservation, changing only the physical batch.
            guard params.n_batch == UInt32(logicalBatch), params.n_ubatch == params.n_batch,
                  params.n_ctx >= params.n_batch, params.n_ctx <= UInt32(EngineModelDescriptor.defaultGGUFContext),
                  params.n_outputs_max == 1, params.n_outputs_max_per_seq == 1, params.n_seq_max == 1 else { return nil }
            try checkPressure()
            var narrow = params
            narrow.n_ubatch = UInt32(physicalBatch)
            return try attempt(narrow)
        }
        try checkPressure()
        if let extra = budget.reserve(512 << 20, for: .prefixCache, basis: .includingFileCache, gpuResident: true) {
            defer { extra.release() }
            try checkPressure()
            var wide = params
            wide.n_ubatch = wide.n_batch
            if let context = try attempt(wide) { return context }
        }
        try checkPressure()
        return try attempt(params)
    }

    /// Either both contexts succeed or the caller keeps the original pair.
    static func makeContexts(_ modelPointer: OpaquePointer, descriptor: EngineModelDescriptor, tokens: Int,
                             useDraft: Bool, precision: EngineKVCacheType = .f16, adaptiveText: Bool = false,
                             rolling: QwenRollingStore? = nil) throws -> (OpaquePointer, OpaquePointer?) {
        let id = descriptor.id
        let (contextParams, draftParams) = try contextParameters(
            descriptor, tokens: tokens, useDraft: useDraft, precision: precision,
            adaptiveText: adaptiveText, rolling: rolling)
        func create(_ params: llama_context_params) -> OpaquePointer? {
            mference_qsa_init(modelPointer, params, draftParams.compact_index, draftParams.rolling)
        }
        let target: OpaquePointer?
        if descriptor.product == .minicpm5_15b, adaptiveText, !useDraft, rolling == nil {
            target = try makeAdaptiveMiniContext(contextParams, create: create)
        } else {
            target = create(contextParams)
        }
        guard let context = target else { throw LlamaBackendError.contextCreationFailed(id) }
        var mtp: OpaquePointer?
        if useDraft {
            mtp = mference_mtp_init(modelPointer, context, draftParams)
            guard mtp != nil else {
                llama_free(context)
                throw LlamaBackendError.draftContextFailed(id)
            }
        }
        return (context, mtp)
    }
}

/// Process-wide llama.cpp setup: backend registration once, and logging cut
/// down to warnings and errors (llama.cpp logs every tensor at load).
enum LlamaRuntime {
    private static let once: Void = {
        llama_backend_init()
        let log: ggml_log_callback = { level, text, _ in
            guard let text, level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR else { return }
            fputs(String(cString: text), stderr)
        }
        llama_log_set(log, nil)
        mtmd_log_set(log, nil)
    }()

    static func initialize() {
        _ = once
    }
}
