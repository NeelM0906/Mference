import Foundation
import LlamaCpp
import Mference
import Synchronization

/// A GGUF model loaded into llama.cpp: one model, one context, one sequence.
///
/// `prepare` renders the GGUF's own chat template and tokenizes with the
/// model's vocabulary; `generate` prefills (reusing whatever prefix of the
/// prompt the context already holds), samples one token at a time, and turns
/// the tokens into the same events, finish reasons and usage as the native
/// path (`StructuredAssistantDecoder`, `StreamingStopMatcher`).
///
/// With a vision projector, a request that carries images is tokenized by
/// `mtmd_tokenize` and prefilled chunk by chunk as llama.cpp's `mtmd-helper`
/// does (images encoded, then decoded as embeddings at M-RoPE positions);
/// it always decodes plainly, without MTP. A request without images takes
/// exactly the text-only path.
actor LlamaModel: EngineColdContextModel {
    private(set) var requiresColdUnload = false
    nonisolated let descriptor: EngineModelDescriptor
    nonisolated let traits: EngineModelTraits

    private let handle: LlamaModelHandle
    private var contextOwner: LlamaContextHandle?
    /// MTP speculative decoding (Deep), when the GGUF has an MTP head and
    /// draft decoding is on; nil runs plain decoding.
    private var drafter: LlamaDrafter?
    private var context: OpaquePointer?
    private let vocabulary: LlamaVocabulary
    private let tokenizer: MFTokenizer
    private let template: LlamaChatTemplate
    private let batchSize: Int
    private let abortFlag = LlamaAbortFlag()

    /// What the context's memory holds, for prompt-prefix reuse.
    private var promptCache = LlamaPromptCache()
    private var physicalContext: Int
    private let growth: LlamaKVCapacity?
    private var precision: EngineKVCacheType
    private let checkpointLimit: Int
    private var checkpoint: LlamaRecurrentCheckpoint?
    private var pressureRegistration: LiveMemoryBudget.PressureRegistration?
    /// The C++ loop owns the evaluated IDs and both contexts. Only Swift
    /// knows whether decoding, stop handling and stream assembly succeeded.
    private var committedMTP = 0
    private let checkpointBytes: Int
    /// Every token the last generation sampled, the end-of-generation token
    /// included. Kept for the token-identity checks against upstream tools.
    private(set) var lastSampledTokens: [Int32] = []

    /// The vision projector (`mmproj`) file, when the model has one.
    private let projector: URL?
    private let projectorUsesGPU: Bool
    /// The loaded projector (`mtmd_context`), from the first image on.
    private var media: OpaquePointer?
    /// The batch media prompts prefill through (explicit positions).
    private var mediaBatch: OpaquePointer?
    /// The text that stands for an image in a rendered prompt. Random per
    /// load, as llama.cpp's server makes it, so no typed text can be taken
    /// for an image.
    private let mediaMarker = "<__media_\(UUID().uuidString.lowercased())__>"
    /// The media prompt `prepare` last tokenized, for `generate` to reuse.
    private var preparedMedia: LlamaMediaPrompt?

    /// The prompt text `prepare` tokenizes: the GGUF's template rendered for
    /// `request`, with one media marker per image.
    func renderedPrompt(_ request: EngineRequest) throws -> String {
        let rendered = try template.render(
            messages: request.messages,
            tools: request.tools,
            keywordArguments: LlamaChatTemplate.keywordArguments(
                reasoningEffort: request.reasoningEffort,
                preserveThinking: request.preserveThinking,
                readsEnableThinking: template.readsEnableThinking,
                readsReasoningEffort: template.readsReasoningEffort,
                mediumEffortName: template.mediumEffortName,
                highEffortName: template.highEffortName,
                effortFromThinkingSwitch: request.effortFromThinkingSwitch),
            mediaCounts: request.media.mapValues(\.count).filter { $0.value > 0 },
            mediaMarker: mediaMarker)
        return template.strippingImplicitSpecialTokens(rendered, addsBOS: vocabulary.addsBOS,
                                                       addsEOS: vocabulary.addsEOS)
    }

    init(descriptor: EngineModelDescriptor,
         handle: LlamaModelHandle,
         context: OpaquePointer?, useDraft: Bool,
         precision: EngineKVCacheType,
         requestedContext: Int,
         vocabulary: LlamaVocabulary,
         tokenizer: MFTokenizer,
         template: LlamaChatTemplate,
         batchSize: Int,
         mtp: OpaquePointer? = nil,
         draftLimit: Int = LlamaBackend.draftLimit,
         cacheMode: EnginePromptCacheMode = .singlePrefix,
         cacheBytes: EnginePromptCacheBytes = .auto,
         projector: URL? = nil,
         projectorUsesGPU: Bool = true,
         growth: LlamaKVCapacity? = nil,
         checkpoint: LlamaRecurrentCheckpoint? = nil,
         checkpointLimit: Int = 0) {
        self.precision = precision
        self.growth = growth
        self.checkpoint = checkpoint
        self.checkpointLimit = checkpointLimit
        self.descriptor = descriptor
        self.projector = projector
        self.projectorUsesGPU = projectorUsesGPU
        self.handle = handle
        let contextOwner = context.map { LlamaContextHandle($0, model: handle) }
        self.contextOwner = contextOwner
        let drafter = contextOwner.flatMap { owner in
            mtp.map { LlamaDrafter($0, draftLimit: draftLimit, context: owner) }
        }
        self.drafter = drafter
        let cap = 256 << 20
        switch cacheBytes {
        case .auto: checkpointBytes = cap
        case .bytes(let bytes): checkpointBytes = min(cap, max(0, bytes))
        }
        self.context = context
        self.vocabulary = vocabulary
        self.tokenizer = tokenizer
        self.template = template
        self.batchSize = batchSize
        // llama.cpp rounds allocations up. Padding is not available to the caller.
        let physicalContext = context.map { min(requestedContext, Int(llama_n_ctx($0))) } ?? requestedContext
        self.physicalContext = physicalContext
        let ceiling = max(physicalContext, growth?.ceiling(physical: ProcessInfo.processInfo.physicalMemory) ?? 0)
        traits = EngineModelTraits(
            chatDialect: tokenizer.dialect,
            generationDefaults: .defaults,
            maxContext: ceiling,
            acceptsReasoningEffort: template.readsEnableThinking || template.readsReasoningEffort,
            // Qwen 3.8's source template, which reads the effort level and
            // rejects developer messages, as the server's Qwen 3.8 rules do.
            supportsQwenReasoningEffort: template.readsReasoningEffort,
            reusesPromptPrefixes: cacheMode != .off,
            usesDraftDecoding: useDraft,
            supportsVision: projector != nil)
        if let context { Self.installCancellation(context, mtp: mtp, flag: abortFlag) }
    }

    /// Allocation diagnostics for installed engine qualification.
    var pageCounts: (reads: UInt64, writes: UInt64) {
        (contextOwner?.rolling?.reads ?? 0, contextOwner?.rolling?.writes ?? 0)
    }

    func contextUsage() -> String {
        let actual = mference_context_measure(context)
        let draft = mference_context_measure(drafter?.pointer.flatMap(mference_mtp_draft_context))
        let snap = LiveMemoryBudget.shared.snapshot()
        return "hot=\(contextOwner?.rolling?.hot ?? 0) reads=\(pageCounts.reads) writes=\(pageCounts.writes) capacity=\(physicalContext) target=\(actual.state) graph=\(actual.compute)"
            + " draft=\(draft.state) draftGraph=\(draft.compute) metal=\(snap.gpuCurrentAllocated ?? 0)"
            + " ram=\(snap.availableIncludingFileCache) pressure=\(snap.pressure) swap=\(snap.swapUsed)"
    }

    private static func installCancellation(_ context: OpaquePointer, mtp: OpaquePointer?, flag: LlamaAbortFlag) {
        for pointer in [context, mtp.flatMap(mference_mtp_draft_context)].compactMap({ $0 }) {
            llama_set_abort_callback(pointer, { data in
                guard let data else { return false }
                return Unmanaged<LlamaAbortFlag>.fromOpaque(data).takeUnretainedValue().isSet
            }, Unmanaged.passUnretained(flag).toOpaque())
        }
    }

    /// Keep the old pair alive until the new target and optional draft have
    /// both succeeded. No token, media batch or checkpoint crosses contexts.
    private func growIfNeeded(prompt: Int, completion: Int, scope: UUID? = nil, force: Bool = false) async throws {
        guard let growth, let pointer = handle.pointer else { return }
        try Task.checkCancellation()
        let limit = traits.maxContext
        if prompt >= limit {
            let reason = prompt >= growth.native ? "native" : "ceiling"
            fputs("[kv] reason=\(reason) prompt=\(prompt) ceiling=\(limit) native=\(growth.native)\n", stderr)
            return
        }
        if context == nil, growth.product == .gemma4_12b {
            guard let (size, hold) = growth.reserveGemmaStart(prompt: prompt, completion: completion) else {
                throw LlamaBackendError.memoryUnavailable
            }
            defer { hold.release() }
            try installContexts(pointer, tokens: size, precision: growth.precision)
            return
        }
        // On a cold text load, keep the full conversation window when
        // possible. The 32 GiB Swift-Qwen4 profile needs room for pages
        // from the embedding table before its first decode.
        let coldText = context == nil && prompt > 0 && growth.preferredTextWindow != nil
        let start = coldText ? growth.swiftStart(prompt: prompt, completion: completion, ceiling: limit,
                                                  physical: ProcessInfo.processInfo.physicalMemory) : nil
        let target = start ?? (coldText && limit > physicalContext ? limit
            : growth.growth(prompt: prompt, completion: completion, current: physicalContext, ceiling: limit))
        if let preferred = target {
            let minimum = prompt + min(completion, preferred - prompt)
            let size = context == nil && !coldText
                ? growth.initialSize(minimum: minimum, preferred: preferred) : preferred
            if context == nil && growth.compact {
                // A cold mmap can transiently raise pressure. Wait for a normal
                // sample, with bounded latency and cancellation, before admission.
                for _ in 0..<40 {
                    if LlamaKVCapacity.pressureIsNormal() { break }
                    try await Task.sleep(for: .milliseconds(250))
                    guard handle.pointer == pointer else { throw EngineError.modelUnloaded(descriptor.id) }
                }
            }
            let required = coldText && start == nil ? max(minimum, physicalContext + 1) : minimum
            let replacing = context == nil ? nil : physicalContext
            if !force, let (next, reservation) = growth.reserveText(
                size, minimum: required, replacing: replacing, checkpoint: &checkpoint,
                declined: { message in
                    fputs("[kv] declined physical=\(replacing ?? 0) \(message)\n", stderr)
                }) {
                defer { reservation.release() }
                do {
                    let baseline = UInt64(EngineModelDescriptor.defaultGGUFContext) * growth.initialRow
                    let allocated = UInt64(next) * growth.row
                    var slot: LlamaRecurrentCheckpoint?
                    if context == nil, checkpoint == nil, checkpointLimit > 0, baseline > allocated {
                        slot = LlamaRecurrentCheckpoint.initialSlot(limit: checkpointLimit,
                                                                   savings: baseline - allocated)
                    }
                    try installContexts(pointer, tokens: next, precision: growth.precision)
                    if let slot { checkpoint = slot }
                    return
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    fputs("[kv] reason=allocation positions=\(next) error=\(error)\n", stderr)
                }
            }
            if let scope, let (store, hold) = growth.rolling(minimum: minimum, cold: context == nil, scope: scope) {
                defer { hold.release() }
                fputs("[kv] rolling positions=\(store.positions) hot=\(store.hot) ubatch=\(store.batch)\n", stderr)
                try installContexts(pointer, tokens: store.positions, precision: growth.precision, rolling: store)
                return
            }
            if scope != nil, growth.compact {
                let snap = LiveMemoryBudget.shared.snapshot()
                fputs("[kv] rolling refused normal=\(LlamaKVCapacity.pressureIsNormal()) free=\(snap.free) external=\(snap.external) wired=\(snap.wired) compressed=\(snap.compressed) pending=\(LiveMemoryBudget.shared.reservedBytes(for: .prefixCache))\n", stderr)
            }
            // This valid cold prompt needs a larger first window. No
            // baseline can fit it, so the usual admission error below
            // will be skipped. Preserve the existing overflow response.
            if context == nil, !force, prompt >= physicalContext,
               EngineProductSlot.shipping.contains(growth.product) {
                requiresColdUnload = true
            }
        }
        // Keep the old pair on failure. A cold oversized request can fail
        // without allocating a baseline pair that won't fit its prompt.
        if context == nil && prompt < physicalContext {
            let start = growth.startupPrecision(text: prompt > 0)
            if EngineProductSlot.shipping.contains(growth.product) {
                guard let (size, hold) = LlamaKVCapacity.reserveBaseline(
                    descriptor, positions: physicalContext, prompt: prompt, completion: completion,
                    precision: start, useDraft: traits.usesDraftDecoding) else {
                    throw LlamaBackendError.memoryUnavailable
                }
                defer { hold.release() }
                try installContexts(pointer, tokens: size, precision: start)
                return
            }
            try installContexts(pointer, tokens: physicalContext, precision: start)
            // The live counters now include the new context. Quick can use
            // part of the saved KV space to rewind its thinking header.
            if start == .q8_0, checkpoint == nil, checkpointLimit > 0,
               growth.initialRow > growth.row, LlamaKVCapacity.pressureIsNormal() {
                let savings = UInt64(physicalContext) * (growth.initialRow - growth.row)
                checkpoint = LlamaRecurrentCheckpoint.initialSlot(limit: checkpointLimit, savings: savings)
            }
        }
    }

    private func installContexts(_ pointer: OpaquePointer, tokens: Int, precision: EngineKVCacheType,
                                 rolling: QwenRollingStore? = nil, retainingProjector: Bool = false) throws {
        let (target, mtp) = try LlamaBackend.makeContexts(
            pointer, descriptor: descriptor, tokens: tokens, useDraft: traits.usesDraftDecoding,
            precision: precision, adaptiveText: true, rolling: rolling)
        let owner = LlamaContextHandle(target, model: handle, rolling: rolling)
        let newDraft = mtp.map { LlamaDrafter($0, draftLimit: LlamaBackend.draftLimit, context: owner) }
        Self.installCancellation(target, mtp: mtp, flag: abortFlag)
        try Task.checkCancellation()
        // mtmd holds the model and its vocabulary across context changes.
        // Reuse its preprocessed chunks only with the same image token cap.
        // llama_batch_ext holds the context's KV pointer and must be rebuilt
        // before the old batch and context can safely be released.
        let replacementBatch: OpaquePointer?
        if retainingProjector {
            guard descriptor.product == .gemma4_12b, let context, media != nil, mediaBatch != nil,
                  llama_get_model(context) == llama_get_model(target),
                  llama_n_ubatch(context) == llama_n_ubatch(target), Int(llama_n_ctx(target)) >= tokens,
                  let batch = llama_batch_ext_init(target) else {
                throw LlamaBackendError.contextCreationFailed(descriptor.id)
            }
            replacementBatch = batch
        } else {
            replacementBatch = nil
        }
        preparedMedia = nil
        if context != nil { discardCachedPrompt() }
        if let mediaBatch { llama_batch_ext_free(mediaBatch) }
        mediaBatch = replacementBatch
        if !retainingProjector {
            if let media { mtmd_free(media) }
            media = nil
        }
        drafter?.free()
        contextOwner?.free()
        contextOwner = owner
        drafter = newDraft
        context = target
        requiresColdUnload = false
        self.precision = precision
        physicalContext = min(tokens, Int(llama_n_ctx(target)))
    }

    private func releaseRollingContext() {
        guard contextOwner?.rolling != nil else { return }
        discardCachedPrompt()
        drafter?.free()
        contextOwner?.free()
        drafter = nil
        contextOwner = nil
        context = nil
        physicalContext = EngineModelDescriptor.defaultGGUFContext
    }

    // MARK: EngineModel

    func prepare(_ request: EngineRequest) async throws -> EnginePreparedPrompt {
        do {
            return try await preparePrompt(request)
        } catch let error as LlamaBackendError {
            // The host may already be reporting the weights as resident.
            // Never discard an earlier working context on a failed resize
            // or projector load. Only a committed context clears a denial.
            if context == nil, let growth, EngineProductSlot.shipping.contains(growth.product) {
                switch error {
                case .memoryUnavailable, .contextCreationFailed, .draftContextFailed:
                    requiresColdUnload = true
                default: break
                }
            }
            throw error
        }
    }

    private func preparePrompt(_ request: EngineRequest) async throws -> EnginePreparedPrompt {
        guard handle.pointer != nil else { throw EngineError.modelUnloaded(descriptor.id) }
        if request.reasoningEffort != nil, !traits.acceptsReasoningEffort {
            throw EngineError.invalidRequest(message: "reasoning_effort is not supported by this model",
                                             param: "reasoning_effort", code: "unsupported_value")
        }
        try request.validateMedia(supportsVision: traits.supportsVision)
        if let store = contextOwner?.rolling, !store.permits(request) {
            releaseRollingContext()
        }
        preparedMedia = nil
        let tokens: [Int32]
        var pendingMedia: LlamaMediaPrompt?
        if request.hasMedia {
            try await growIfNeeded(prompt: 0, completion: 0)
            let prompt = try mediaPrompt(request)
            tokens = prompt.layout.promptTokens
            if let growth, let pointer = handle.pointer {
                try growth.growGemmaMedia(prompt: tokens.count, completion: request.maximumCompletionTokens,
                                          current: physicalContext) { size in
                    try installContexts(pointer, tokens: size, precision: growth.precision, retainingProjector: true)
                }
            }
            pendingMedia = prompt
        } else {
            tokens = vocabulary.tokenIDs(try renderedPrompt(request), addSpecial: true)
        }
        // (`renderedPrompt` already dropped any BOS/EOS tokenization adds.)
        guard !tokens.isEmpty else {
            throw EngineError.invalidRequest(message: "the rendered prompt is empty",
                                             param: "messages", code: "invalid_chat_template")
        }
        if !request.hasMedia {
            try await growIfNeeded(prompt: tokens.count, completion: request.maximumCompletionTokens,
                                   scope: request.qwenPagingScope, force: request.forceQwenPaging)
        }
        let contextLimit = physicalContext
        guard tokens.count < contextLimit else {
            let message = growth?.overflowMessage(prompt: tokens.count, media: request.hasMedia, ceiling: traits.maxContext)
                ?? "effective prompt exceeds the configured context"
            throw EngineError.invalidRequest(message: message,
                                             param: "messages", code: "context_length_exceeded")
        }
        preparedMedia = pendingMedia
        var prepared = EnginePreparedPrompt(request: request, promptTokens: tokens,
                                            needsToolTemplate: request.needsToolTemplate)
        prepared.contextLimit = contextLimit
        return prepared
    }

    func generate(_ prepared: EnginePreparedPrompt,
                  onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineCompletion {
        guard let context else { throw EngineError.modelUnloaded(descriptor.id) }
        if let store = contextOwner?.rolling, !store.permits(prepared.request) {
            throw EngineError.modelUnloaded(descriptor.id)
        }
        abortFlag.clear()
        do {
            return try await withTaskCancellationHandler {
                try run(prepared, context: context, onEvent: onEvent)
            } onCancel: {
                abortFlag.set()
            }
        } catch {
            // llama_decode may have returned while Metal still writes the
            // shared KV or recurrent state. Drain before a retry can zero it.
            if self.context == context, drafter?.pointer == nil || prepared.request.hasMedia,
               promptCache.abandonIfUntrusted(synchronize: { llama_synchronize(context) }) {
                checkpoint = nil
                committedMTP = 0
            }
            // A failed CPU selector can have changed the staging slots
            // before a Metal write. Never let a retry inherit that pair.
            let failedIO = contextOwner?.rolling?.failed == true
            releaseRollingContext()
            try Task.checkCancellation()
            if failedIO { throw LlamaBackendError.rollingUnavailable }
            throw error
        }
    }

    /// The text of `tokens` with special tokens spelled out, as llama.cpp's
    /// tools print a generation, without a final end-of-generation token.
    func printedText(_ tokens: [Int32]) -> String {
        var tokens = tokens
        if let last = tokens.last, vocabulary.isEndOfGeneration(last) { tokens.removeLast() }
        return String(decoding: tokens.flatMap { vocabulary.pieceBytes($0, special: true) }, as: UTF8.self)
    }

    /// Forgets the prompt prefix the memory holds, so the next request
    /// prefills from scratch (used by the token-identity checks, which compare
    /// cold runs with the upstream tools).
    private func shedCheckpoint() { checkpoint = nil }

    func discardCachedPrompt() {
        promptCache.discard(checkpoint: &checkpoint, committedMTP: &committedMTP)
    }

    func unload() async {
        abortFlag.set()
        pressureRegistration = nil
        checkpoint = nil
        preparedMedia = nil
        if let mediaBatch { llama_batch_ext_free(mediaBatch) }
        mediaBatch = nil
        if let media { mtmd_free(media) }
        media = nil
        context = nil
        drafter?.free()
        contextOwner?.free()
        contextOwner = nil
        promptCache.invalidate()
        handle.free()
    }

    // MARK: Generation

    private func slidingState(_ context: OpaquePointer) -> LlamaPromptCache.SlidingState? {
        guard descriptor.product == .gemma4_12b else { return nil }
        let memory = llama_get_memory(context)
        return .init(first: Int(llama_memory_seq_pos_min(memory, 0)), last: Int(llama_memory_seq_pos_max(memory, 0)))
    }

    private func run(_ prepared: EnginePreparedPrompt,
                     context: OpaquePointer,
                     onEvent: @escaping @Sendable (EngineEvent) -> Void) throws -> EngineCompletion {
        let request = prepared.request
        if request.hasMedia || !promptCache.isTrusted { checkpoint = nil }
        if checkpointLimit > 0 && pressureRegistration == nil {
            pressureRegistration = LiveMemoryBudget.shared.onPressure(.prefixCache) { [weak self] level in
                if level != .normal { Task { await self?.shedCheckpoint() } }
            }
        }
        if checkpoint != nil && LiveMemoryBudget.shared.pressure != .normal { shedCheckpoint() }
        let prompt = prepared.promptTokens
        let maxContext = physicalContext
        guard !prompt.isEmpty, prompt.count < maxContext else {
            throw EngineError.invalidRequest(message: "effective prompt exceeds the configured context",
                                             param: "messages", code: "context_length_exceeded")
        }
        try request.generationConfig.validate()
        let config = request.generationConfig
        let maxNewTokens = min(request.maximumCompletionTokens, maxContext - prompt.count)

        // Admission has finished. Bind before any text, image or draft reuse.
        promptCache.useScope(request.privatePrefixScope, checkpoint: &checkpoint, committedMTP: &committedMTP)
        // Consume the previous commit once. A failure, cancellation or
        // image request cannot authorize reuse on a later MTP request.
        let committed = committedMTP
        committedMTP = 0
        if !traits.reusesPromptPrefixes { promptCache.invalidate() }

        // Tokens become events the same way on both paths.
        let decoder = StructuredAssistantDecoder(
            tokenizer: tokenizer,
            allowedTools: Set(request.tools.map(\.name)),
            startsInThought: tokenizer.startsInThinking(reasoningEffort: request.reasoningEffort,
                                                        promptIDs: prompt),
            toolDefinitions: request.tools)
        var assembler = LlamaEventAssembler(stops: config.stopStrings, onEvent: onEvent)
        // Reasoning bypasses the stop matcher, as on the native path.
        var reasoning = ""
        decoder.onReasoning = { [onEvent] text in
            reasoning += text
            onEvent(.reasoning(text))
        }
        var utf8 = LlamaUTF8Stream()
        lastSampledTokens = []
        var generated = 0
        var hitLimit = false

        /// Records one sampled token; false once generation must end (end of
        /// generation, a stop string, or the token budget).
        func take(_ token: Int32) throws -> Bool {
            lastSampledTokens.append(token)
            generated += 1
            if vocabulary.isEndOfGeneration(token)
                || tokenizer.stopTokenIDs.contains(token)
                || config.extraStopTokens.contains(token) {
                return false
            }
            let delta = utf8.push(vocabulary.pieceBytes(token, special: false))
            try assembler.take(decoder.consume(tokenID: token, delta: delta))
            if assembler.isStopped { return false }
            guard generated < maxNewTokens else {
                hitLimit = true
                return false
            }
            return true
        }

        let reused: Int
        let clock = ContinuousClock()
        let prefillSeconds: Double
        let decodeStart: ContinuousClock.Instant
        var draftProposed: Int?
        var draftAccepted: Int?

        if let drafter, let mtp = drafter.pointer, !request.hasMedia {
            var cached: Int32 = 0
            promptCache.invalidate()
            let prefillStart = clock.now
            let limit = traits.reusesPromptPrefixes ? checkpointBytes : 0
            let status = prompt.withUnsafeBufferPointer { buffer in
                mference_mtp_begin(mtp, buffer.baseAddress, Int32(buffer.count),
                                   LlamaSampler.mtpSampling(config, contextSize: Int32(maxContext)),
                                   Int32(committed), limit, &cached)
            }
            reused = Int(cached)
            if status == 2 || abortFlag.isSet { throw CancellationError() }
            guard status == 0 else { throw LlamaBackendError.decodeFailed(status) }
            llama_synchronize(context)
            prefillSeconds = (clock.now - prefillStart).seconds
            decodeStart = clock.now
            var proposed = 0
            var accepted = 0
            var buffer = [Int32](repeating: 0, count: drafter.stepCapacity)
            stepping: while true {
                try Task.checkCancellation()
                guard generated < maxNewTokens else {
                    hitLimit = true
                    break
                }
                var drafted: Int32 = 0
                let count = mference_mtp_step(mtp, Int32(maxNewTokens - generated),
                                              &buffer, Int32(buffer.count), &drafted)
                if count == -2 || abortFlag.isSet { throw CancellationError() }
                guard count > 0 else { throw LlamaBackendError.decodeFailed(count) }
                proposed += Int(drafted)
                // Of the step's tokens, all but the target's last one are
                // accepted drafts; count only those that reached the output.
                var taken = 0
                defer { accepted += min(taken, Int(count) - 1) }
                for token in buffer.prefix(Int(count)) {
                    taken += 1
                    guard try take(token) else { break stepping }
                }
            }
            draftProposed = proposed
            draftAccepted = accepted
        } else {
            // Decides what to reuse, trims or clears the memory to match, and
            // leaves the cache untrusted until a clean return.
            let memory = llama_get_memory(context)
            let prefillStart = clock.now
            if request.hasMedia {
                reused = try prefillMedia(request, context: context)
            } else {
                let live = promptCache.begin(
                    prompt: prompt,
                    sliding: slidingState(context),
                    trim: { llama_memory_seq_rm(memory, 0, llama_pos($0), -1) },
                    clear: { llama_memory_clear(memory, true) },
                    rewind: { common in
                        guard let checkpoint, checkpoint.position <= common,
                              checkpoint.restore(context: context) else { return nil }
                        return checkpoint.position
                    })
                // A restored state must match the caller's exact token prefix.
                let file = traits.reusesPromptPrefixes && drafter == nil
                    ? request.prefixFile?.admitted(for: descriptor.product) : nil
                if let restored = file?.restore(context, prompt: prompt, format: precision, replacing: live) {
                    // A disk snapshot replaces the entire sequence. Even an earlier
                    // recurrent checkpoint may belong to a different conversation.
                    checkpoint = nil
                    promptCache.invalidate()
                    if restored == 0 || slidingState(context)?.permits(prefix: restored, recorded: restored) == false {
                        llama_memory_clear(memory, true)
                        reused = 0
                    } else {
                        promptCache.append(Array(prompt.prefix(restored)))
                        reused = restored
                    }
                } else {
                    reused = live
                }
                // A short opening turn may have been entirely in RAM. The first
                // large paste should still establish a reusable document.
                let saveAt = file?.saveBoundary(count: prompt.count, reused: reused)
                let swift = descriptor.product == .swiftQwen4
                var boundary: Int?
                if checkpointLimit > 0 {
                    boundary = swift ? LlamaRecurrentCheckpoint.swiftBoundary(
                        count: prompt.count, reused: reused, previous: checkpoint?.position,
                        rolling: contextOwner?.rolling != nil)
                        : LlamaRecurrentCheckpoint.boundary(in: prompt, think: tokenizer.thinkStartID, after: reused)
                }
                if !swift, boundary != nil {
                    if checkpoint == nil {
                        checkpoint = LlamaRecurrentCheckpoint.reserve(limit: checkpointLimit)
                    }
                    if checkpoint == nil {
                        if prompt.count > 32_768 { fputs("[kv] checkpoint unavailable reason=budget\n", stderr) }
                        boundary = nil
                    }
                } else if let checkpoint, reused < checkpoint.position {
                    self.checkpoint = nil
                }
                var position = reused
                let miniWidth = descriptor.product == .minicpm5_15b ? Int(llama_n_ubatch(context)) : nil
                while position < prompt.count {
                    try Task.checkCancellation()
                    var end = min(position + batchSize, prompt.count)
                    if let boundary, position < boundary { end = min(end, boundary) }
                    if let saveAt, position < saveAt { end = min(end, saveAt) }
                    if let miniWidth {
                        end = position + LlamaBackend.miniPrefillCount(end - position, width: miniWidth)
                    }
                    try decode(Array(prompt[position..<end]), context: context)
                    position = end
                    if position == saveAt {
                        file?.save(context, prefix: prompt.prefix(position), format: precision)
                    }
                    if position == boundary {
                        try Task.checkCancellation()
                        if swift, checkpoint == nil {
                            checkpoint = LlamaRecurrentCheckpoint.reserve(limit: checkpointLimit)
                        }
                        if checkpoint?.capture(context: context, position: position) != true { checkpoint = nil }
                    }
                }
            }
            // llama_decode only queues GPU work; wait for it so the prefill time
            // is the prefill's, not the first sampled token's.
            llama_synchronize(context)
            prefillSeconds = (clock.now - prefillStart).seconds

            let sampler = LlamaSampler(config: config, vocabularySize: Int32(vocabulary.tokenCount),
                                       contextSize: Int32(maxContext),
                                       suppressedTokens: vocabulary.suppressedTokens)
            // Text tokens only: llama.cpp's server skips an image's tokens.
            for token in prompt where token != EngineMedia.placeholderToken { sampler.accept(token) }
            decodeStart = clock.now
            while true {
                try Task.checkCancellation()
                guard generated < maxNewTokens else {
                    hitLimit = true
                    break
                }
                guard try take(sampler.sample(context: context)) else { break }
                try decode([lastSampledTokens[lastSampledTokens.count - 1]], context: context)
            }
        }
        try assembler.take(decoder.consumeFlushedText(utf8.finish()))
        try assembler.take(decoder.finish())
        assembler.finish()
        let decodeSeconds = (clock.now - decodeStart).seconds
        try Task.checkCancellation()

        let finishReason: EngineFinishReason =
            !assembler.toolCalls.isEmpty ? .toolCalls : (hitLimit && !assembler.isStopped ? .length : .stop)
        let counts = decoder.payloadTokenCounts
        if drafter == nil && traits.reusesPromptPrefixes {
            promptCache.commit()
        } else {
            promptCache.invalidate()
            if traits.reusesPromptPrefixes && !request.hasMedia {
                // The last sampled token has not been consumed by the target.
                committedMTP = prompt.count + max(0, generated - 1)
            }
        }
        return EngineCompletion(
            content: assembler.content,
            reasoningContent: reasoning.isEmpty ? nil : reasoning,
            toolCalls: assembler.toolCalls,
            finishReason: finishReason,
            usage: EngineUsage(promptTokens: prompt.count,
                               completionTokens: generated,
                               cachedPromptTokens: reused,
                               reasoningTokens: counts?.reasoning,
                               visibleTokens: assembler.isStopped ? nil : counts?.visible),
            timings: EngineTimings(prefillSeconds: prefillSeconds, decodeSeconds: decodeSeconds,
                                   draftTokensProposed: draftProposed,
                                   draftTokensAccepted: draftAccepted))
    }

    // MARK: Media

    /// The loaded projector, loading it on first use.
    private func mediaContext() throws -> OpaquePointer {
        if let media { return media }
        guard let projector, let model = handle.pointer, let context else {
            throw EngineError.invalidRequest(message: "this model does not accept images",
                                             param: "messages", code: "unsupported_content")
        }
        var params = mtmd_context_params_default()
        params.use_gpu = projectorUsesGPU
        params.print_timings = false
        if descriptor.product == .gemma4_12b {
            if projectorUsesGPU,
               !LlamaKVCapacity.canLoadGemmaProjector(sizeBytes: descriptor.visionProjector?.sizeBytes ?? 0) {
                throw LlamaBackendError.memoryUnavailable
            }
            // A non-causal image must fit in a single physical batch.
            params.image_max_tokens = Int32(llama_n_ubatch(context))
        }
        let loaded = mediaMarker.withCString { marker -> OpaquePointer? in
            params.media_marker = marker
            return mtmd_init_from_file(projector.path, model, params)
        }
        guard let loaded else { throw LlamaBackendError.projectorFailed("could not load \(projector.path)") }
        guard mtmd_support_vision(loaded), let batch = llama_batch_ext_init(context) else {
            mtmd_free(loaded)
            throw LlamaBackendError.projectorFailed("\(projector.lastPathComponent) has no vision encoder")
        }
        media = loaded
        mediaBatch = batch
        return loaded
    }

    /// `request` rendered and tokenized with its images.
    private func mediaPrompt(_ request: EngineRequest) throws -> LlamaMediaPrompt {
        let media = try mediaContext()
        return try LlamaMediaPrompt(rendered: try renderedPrompt(request), media: request.orderedMedia,
                                    context: media)
    }

    /// Prefills a prompt with images, reusing what the memory holds of it, as
    /// llama.cpp's `mtmd_helper_eval_chunks` does: text at one position per
    /// token, each image encoded and then decoded as embeddings at its M-RoPE
    /// positions (`t`, `y`, `x`, `z`), the position advancing by the image's
    /// `n_pos`. Logits are kept for the last prompt token only. Returns the
    /// prompt tokens reused.
    private func prefillMedia(_ request: EngineRequest, context: OpaquePointer) throws -> Int {
        let prompt: LlamaMediaPrompt
        if let prepared = preparedMedia, prepared.mediaHashes == request.orderedMedia.map(\.hash),
           prepared.rendered == (try renderedPrompt(request)) {
            prompt = prepared
        } else {
            prompt = try mediaPrompt(request)
        }
        preparedMedia = nil
        guard let media, let batch = mediaBatch, let model = handle.pointer else {
            throw EngineError.modelUnloaded(descriptor.id)
        }
        let layout = prompt.layout
        let memory = llama_get_memory(context)
        let keys = layout.cacheKeys
        let reusedPositions = promptCache.begin(
            prompt: keys,
            media: layout.mediaStarts,
            sliding: slidingState(context),
            trim: { llama_memory_seq_rm(memory, 0, llama_pos($0), -1) },
            clear: { llama_memory_clear(memory, true) })
        var plan = layout.remaining(afterReusing: reusedPositions)
        if plan == nil {
            // Ends inside an image (cannot happen with whole-image keys):
            // start over.
            llama_memory_clear(memory, true)
            promptCache.invalidate()
            plan = layout.remaining(afterReusing: 0)
        }
        guard let (pieces, reusedTokens) = plan else { throw LlamaBackendError.decodeFailed(-1) }

        let embeddingWidth = Int(llama_model_n_embd_inp(model))
        let usesMRoPE = mtmd_decode_use_mrope(media)
        for (pieceIndex, piece) in pieces.enumerated() {
            try Task.checkCancellation()
            let isLast = pieceIndex == pieces.count - 1
            switch piece {
            case .text(let segment, let skipping, let start):
                guard case .text(let all) = layout.segments[segment] else { continue }
                let tokens = Array(all[skipping...])
                var offset = 0
                while offset < tokens.count {
                    let end = min(offset + batchSize, tokens.count)
                    llama_batch_ext_clear(batch)
                    for index in offset..<end {
                        let entry = llama_batch_ext_add_token(batch, 0, tokens[index])
                        var position: [llama_pos] = [llama_pos(start + index), 0, 0, 0]
                        guard entry >= 0, llama_batch_ext_set_pos(batch, entry, &position) else {
                            throw LlamaBackendError.decodeFailed(-1)
                        }
                        if isLast, index == tokens.count - 1 {
                            _ = llama_batch_ext_set_output_logits(batch, entry, true)
                        }
                    }
                    try process(batch, context: context)
                    promptCache.append(Array(tokens[offset..<end]))
                    offset = end
                }
            case .media(let segment, let start):
                guard case .media(let count, let positions, let hash) = layout.segments[segment],
                      let chunk = prompt.chunk(segment) else { continue }
                let nonCausal = mtmd_decode_use_non_causal(media, chunk)
                guard !nonCausal || count <= Int(llama_n_ubatch(context)) else {
                    throw LlamaBackendError.projectorFailed("The image exceeds the model's physical batch size.")
                }
                guard mtmd_encode_chunk(media, chunk) == 0, let rows = mtmd_get_output_embd(media) else {
                    if abortFlag.isSet { throw CancellationError() }
                    throw LlamaBackendError.projectorFailed("an image could not be encoded")
                }
                let imageTokens = mtmd_input_chunk_get_tokens_image(chunk)
                if nonCausal { llama_set_causal_attn(context, false) }
                defer { if nonCausal { llama_set_causal_attn(context, true) } }
                var offset = 0
                while offset < count {
                    let end = min(offset + batchSize, count)
                    llama_batch_ext_clear(batch)
                    for index in offset..<end {
                        let entry = llama_batch_ext_add_embd(
                            batch, 0, llama_embd(data: rows + index * embeddingWidth, n_rows: 1,
                                                 n_embd: embeddingWidth))
                        var position: [llama_pos]
                        if usesMRoPE, let imageTokens {
                            let at = mtmd_image_tokens_get_decoder_pos(imageTokens, llama_pos(start), index)
                            position = [llama_pos(at.t), llama_pos(at.y), llama_pos(at.x), llama_pos(at.z)]
                        } else {
                            position = [llama_pos(start + index), 0, 0, 0]
                        }
                        guard entry >= 0, llama_batch_ext_set_pos(batch, entry, &position) else {
                            throw LlamaBackendError.decodeFailed(-1)
                        }
                    }
                    try process(batch, context: context)
                    offset = end
                }
                promptCache.appendMedia(Array(keys[start..<(start + positions)]), hash: hash)
            }
        }
        llama_batch_ext_clear(batch)
        return reusedTokens
    }

    private func process(_ batch: OpaquePointer, context: OpaquePointer) throws {
        let status = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
        if status == 2 || abortFlag.isSet { throw CancellationError() }
        guard status == 0 else { throw LlamaBackendError.decodeFailed(status) }
    }

    private func decode(_ tokens: [Int32], context: OpaquePointer) throws {
        var tokens = tokens
        let status = tokens.withUnsafeMutableBufferPointer { buffer in
            llama_decode(context, llama_batch_get_one(buffer.baseAddress, Int32(buffer.count)))
        }
        if status == 2 || abortFlag.isSet { throw CancellationError() }
        guard status == 0 else { throw LlamaBackendError.decodeFailed(status) }
        promptCache.append(tokens)
    }
}

/// The tokens a llama.cpp context's memory holds, for prompt-prefix reuse.
///
/// A request calls `begin` once: it decides how much of the new prompt the
/// memory already holds (while the record is still trusted), trims or clears
/// the memory to match, and only then marks the record untrusted. Decoded
/// tokens are `append`ed, and `commit` trusts the record again after a clean
/// finish; a request that fails or is cancelled never commits, so the next one
/// starts from an empty memory. At least one prompt token is always left to
/// decode, for its logits.
///
/// An image's entries are short keys derived from its hash, so the record
/// also keeps each image's full SHA-256 by the position it starts at, and an
/// image is reused only when the memory holds that very image there.
struct LlamaPromptCache {
    struct SlidingState {
        let first: Int
        let last: Int

        /// llama.cpp guarantees a contiguous range [first, last]. seq_rm
        /// can succeed even after a key needed by the next query was evicted.
        /// Gemma's window includes the new token, leaving 1,023 prior keys.
        func permits(prefix: Int, recorded: Int) -> Bool {
            if recorded == 0 { return prefix == 0 && first == -1 && last == -1 }
            return prefix > 0 && prefix <= recorded && last == recorded - 1
                && first >= 0 && first <= max(0, prefix - (LlamaKVCapacity.gemmaWindow - 1))
        }
    }

    private var privateScope: UUID?

    /// One resident sequence. A different owner must start cold even when
    /// every ID matches. Plain cache invalidations during MTP keep ownership.
    mutating func useScope(_ scope: UUID?, checkpoint: inout LlamaRecurrentCheckpoint?, committedMTP: inout Int) {
        guard scope != privateScope else { return }
        privateScope = scope
        // Preserve a fresh reservation that has never held a prefix.
        if tokens.isEmpty, committedMTP == 0, checkpoint?.position == 0 { return }
        discard(checkpoint: &checkpoint, committedMTP: &committedMTP)
    }

    mutating func discard(checkpoint: inout LlamaRecurrentCheckpoint?, committedMTP: inout Int) {
        checkpoint = nil
        committedMTP = 0
        invalidate()
    }

    private(set) var tokens: [Int32] = []
    private(set) var isTrusted = true
    /// The full hash of each image the memory holds, by its first position.
    private(set) var mediaHashes: [Int: String] = [:]

    /// Returns how many leading prompt tokens are reused. `media` gives the
    /// prompt's images (first position to full hash); reuse stops at the
    /// first one the memory does not hold. `trim(n)` drops everything from
    /// position `n` on and reports whether the memory could (a recurrent state
    /// cannot roll back); `clear()` empties it.
    mutating func begin(prompt: [Int32], media: [Int: String] = [:],
                        sliding: SlidingState? = nil,
                        trim: (Int) -> Bool, clear: () -> Void,
                        rewind: (Int) -> Int? = { _ in nil }) -> Int {
        defer { isTrusted = false }
        var common = 0
        if isTrusted {
            var limit = min(tokens.count, prompt.count - 1)
            for (start, hash) in media where start < limit && mediaHashes[start] != hash {
                limit = start
            }
            while common < limit, tokens[common] == prompt[common] { common += 1 }
            if let sliding, !sliding.permits(prefix: common, recorded: tokens.count) {
                clear()
                invalidate()
                return 0
            }
            if common == tokens.count {
                return common
            }
            if common > 0, trim(common) {
                tokens.removeLast(tokens.count - common)
                mediaHashes = mediaHashes.filter { $0.key < common }
                return common
            }
            // Only contiguous, trusted text can own a recurrent checkpoint.
            // A failed restore may have changed both memories. Clear below.
            if common > 0, media.isEmpty, mediaHashes.isEmpty,
               let restored = rewind(common), restored > 0, restored <= common {
                tokens.removeLast(tokens.count - restored)
                return restored
            }
        }
        clear()
        tokens = []
        mediaHashes = [:]
        return 0
    }

    mutating func append(_ decoded: [Int32]) {
        tokens += decoded
    }

    /// Records an image decoded at the next position: its keys and full hash.
    mutating func appendMedia(_ keys: [Int32], hash: String) {
        mediaHashes[tokens.count] = hash
        tokens += keys
    }

    mutating func commit() {
        isTrusted = true
    }

    /// A failed batch may have submitted work before its IDs were recorded.
    /// Leave a committed prefix intact on validation errors before begin().
    mutating func abandonIfUntrusted(synchronize: () -> Void) -> Bool {
        guard !isTrusted else { return false }
        synchronize()
        invalidate()
        return true
    }

    /// Forgets the record; the next `begin` clears the memory.
    mutating func invalidate() {
        isTrusted = false
        tokens = []
        mediaHashes = [:]
    }
}

/// Collects decoder events into the completion and forwards them, applying
/// stop strings to visible text the same way the server's native path does.
struct LlamaEventAssembler {
    private var stopMatcher: StreamingStopMatcher
    private let onEvent: @Sendable (EngineEvent) -> Void
    private(set) var content = ""
    private(set) var toolCalls: [ParsedToolCall] = []

    init(stops: [String], onEvent: @escaping @Sendable (EngineEvent) -> Void) {
        stopMatcher = StreamingStopMatcher(stops: stops)
        self.onEvent = onEvent
    }

    var isStopped: Bool { stopMatcher.isStopped }

    mutating func take(_ events: [StructuredAssistantEvent]) {
        for event in events {
            switch event {
            case .content(let text):
                let visible = stopMatcher.push(text)
                if !visible.isEmpty {
                    content += visible
                    onEvent(.content(visible))
                }
            case .toolCall(let call):
                toolCalls.append(call)
                onEvent(.toolCall(call))
            }
        }
    }

    /// Releases text the stop matcher was holding back as a possible prefix.
    mutating func finish() {
        let tail = stopMatcher.finish()
        if !tail.isEmpty {
            content += tail
            onEvent(.content(tail))
        }
    }
}

/// Set from a cancellation handler on another thread; read by llama.cpp's
/// abort callback between graph nodes.
final class LlamaAbortFlag: Sendable {
    private let flag = Atomic<Bool>(false)
    var isSet: Bool { flag.load(ordering: .acquiring) }
    func set() { flag.store(true, ordering: .releasing) }
    func clear() { flag.store(false, ordering: .releasing) }
}

fileprivate extension Duration {
    var seconds: Double {
        let (seconds, attoseconds) = components
        return Double(seconds) + Double(attoseconds) / 1e18
    }
}
