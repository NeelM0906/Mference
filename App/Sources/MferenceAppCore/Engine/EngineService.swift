import Darwin
import Foundation
import Mference
import MferenceEngine
import Synchronization

/// The live `EngineServicing` over one shared `EngineHost` (spec 4.3.1).
///
/// - **Discovery is lazy and off the caller's thread.** Building the service
///   does no file-system work; the first call that needs the catalog runs
///   discovery on a detached task (it reads and checks model files, which is
///   too slow for the main thread).
/// - **One host, one resident model, one generation at a time.** The host
///   queues requests first come first served and releases the old model
///   before a swap loads the next.
/// - **Refresh after a download.** `refreshCatalog()` rediscovers. The host's
///   catalog is fixed, so a changed catalog gets a new host: at once when
///   nothing is resident or running, otherwise when a request needs a model
///   the old host cannot serve, after the old host has finished its running
///   and queued work and released its model. A model the old host already
///   serves as discovered now keeps being served by it without a reload.
/// - **Idle unload** is the host's own timer, with an `IdleUnloadControl` as
///   its clock so Settings can change the delay while a model is resident.
public actor EngineService: EngineServicing {
    public static let qwenPagingKey = "Mference.qwen4Rolling"
    /// Ten minutes after the last token (decision L13).
    public static let defaultIdleUnload: Duration = .seconds(600)

    public typealias HostFactory = @Sendable (EngineCatalog, @escaping @Sendable (EngineHostEvent) -> Void)
        -> EngineHost

    private let discover: @Sendable () -> EngineCatalog
    private let makeHost: HostFactory
    private let broadcaster: StatusBroadcaster
    /// What the models' memory floors are checked against (L4, spec 4.3).
    private let physicalMemory: UInt64
    typealias PressureWatch = @Sendable (@escaping @Sendable (MemoryPressureLevel) -> Void) -> @Sendable () -> Void
    private let watchPressure: PressureWatch?
    private let swiftPressureSample: (@Sendable () -> Int32?)?
    // The host serializes prepare and unload, including swaps and idle release.
    private nonisolated let swiftPrepared = Mutex(false)

    /// The newest discovery result; picker rows come from it.
    private var catalog: EngineCatalog?
    private var discovery: Task<EngineCatalog, Never>?
    /// Each refresh takes the next number; only the newest one stores its
    /// catalog, so overlapping refreshes never install an older result.
    private var refreshGeneration: UInt64 = 0
    // An explicit load, unload or answer can overtake a suspended library retry.
    private var modelRequest: UInt64 = 0
    private var host: EngineHost?
    /// Requests and loads handed a host and not yet finished, per host.
    private var inFlight: [ObjectIdentifier: Int] = [:]
    private var drainWaiters: [ObjectIdentifier: [CheckedContinuation<Void, Never>]] = [:]
    /// A host replacement in progress; new work waits for it.
    private var replacement: Task<Void, Never>?
    private var isShutDown = false

    /// The production service: default discovery roots, the llama.cpp
    /// backend, idle unload driven by `idleUnload`.
    public static func live(idleUnload: IdleUnloadControl = IdleUnloadControl()) -> EngineService {
        let catalog = AppCatalog()
        return EngineService(
            discover: { catalog.discover() },
            makeHost: { catalog, observer in
                EngineHost(catalog: catalog,
                           backends: [LlamaBackend()],
                           loadOptions: .standardApp,
                           idleUnloadAfter: defaultIdleUnload,
                           maxQueuedRequests: 8,
                           sleep: idleUnload.sleeper,
                           observer: observer)
            },
            physicalMemory: ProcessInfo.processInfo.physicalMemory,
            swiftPressureSample: {
                // Distinguish an unavailable sample from confirmed pressure.
                // Allocation checks in the engine still require a normal read.
                var level: Int32 = 0
                var size = MemoryLayout<Int32>.size
                guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0,
                      size == MemoryLayout<Int32>.size else { return nil }
                return level
            },
            watchPressure: { notify in
                let budget = LiveMemoryBudget.shared
                let token = budget.onPressure(.prefixCache, notify)
                notify(budget.pressure)
                return { token.cancel() }
            })
    }

    /// Tests and previews: inject discovery and the host (with
    /// `FakeEngineBackend`). Neither is called until the service needs them.
    public init(discover: @escaping @Sendable () -> EngineCatalog, makeHost: @escaping HostFactory,
                physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) {
        self.init(discover: discover, makeHost: makeHost, physicalMemory: physicalMemory, watchPressure: nil)
    }

    init(discover: @escaping @Sendable () -> EngineCatalog, makeHost: @escaping HostFactory,
         physicalMemory: UInt64, swiftPressureSample: (@Sendable () -> Int32?)? = nil,
         watchPressure: PressureWatch?) {
        self.swiftPressureSample = swiftPressureSample
        self.watchPressure = watchPressure
        self.broadcaster = StatusBroadcaster()
        self.discover = discover
        self.makeHost = makeHost
        self.physicalMemory = physicalMemory
    }

    /// The reason when `model` may not run on a Mac with `physicalMemory`
    /// (`EngineProductSlot.minimumPhysicalMemory`), else nil.
    public static func memoryGateReason(_ model: AppModel, physicalMemory: UInt64) -> String? {
        EngineProductSlot(modelID: model.modelID)?.memoryFloorReason(physicalMemory: physicalMemory)
    }

    /// The engine's own estimate of what `model` keeps resident with
    /// `sizeBytes` on disk (32K context); nil when the size is not the pinned
    /// files'.
    public static func runtimeResidentEstimate(_ model: AppModel, sizeBytes: UInt64) -> UInt64? {
        EngineProductSlot(modelID: model.modelID)?.estimatedResidentBytes(installBytes: sizeBytes)
    }

    /// What a picker row says when `model` is not installed and the catalog
    /// gives no reason: models download from Settings > Models
    /// (`DownloadManager`), so the row says where.
    static func notInstalledReason(_ model: AppModel) -> String {
        if DownloadSource.product[model] != nil { return "Not installed. Download it in Settings > Models." }
        return "Not installed on this Mac."
    }

    /// The catalog's reason for skipping `model`, in the picker's words where
    /// the person can fix it: a split GGUF with a part missing (part 1 alone)
    /// downloads from Settings > Models, which fetches only the parts not
    /// already in place. Any other reason passes through unchanged.
    static func unavailableReason(_ engineReason: String, for model: AppModel) -> String {
        if model == .gemma4_12b {
            return UnusableInstall.prefix + "\(AppModel.gemma4_12b.name)’s files are unavailable or failed verification. Check them in Settings > Models."
        }
        if model.isCurrent, engineReason.hasPrefix("unreadable GGUF") {
            return UnusableInstall.prefix + "Keep the model files on this Mac and check them in Settings > Models."
        }
        guard engineReason.hasPrefix("incomplete split GGUF") else { return engineReason }
        let files = (DownloadSource.product[model]?.parts.count ?? 0) + 1
        return "One of its \(files == 2 ? "two " : "")files is missing. Download it in Settings > Models."
    }

    // MARK: Catalog

    public func models() async -> [ModelOption] {
        let catalog = await currentCatalog()
        return Self.options(catalog: catalog, status: host?.status ?? EngineHostStatus(),
                            physicalMemory: physicalMemory)
    }

    enum GemmaRetry: Sendable { case ready, missing, superseded }

    func retryGemma(at original: URL) async -> GemmaRetry {
        guard !Task.isCancelled, !isShutDown else { return .superseded }
        modelRequest &+= 1
        let request = modelRequest
        let version = refreshGeneration
        let result = await prepareGemmaRetry(at: original)
        guard !Task.isCancelled, !isShutDown, modelRequest == request,
              refreshGeneration == version else { return .superseded }
        if case .ready = result { try? await load(.gemma4_12b) }
        return result
    }

    /// Only a user retry after a failed load may look for another copy. A permission
    /// or I/O error leaves the current choice in place.
    func prepareGemmaRetry(at original: URL) async -> GemmaRetry {
        let id = AppModel.gemma4_12b.modelID
        guard !isShutDown, !Task.isCancelled, let catalog, original.isFileURL,
              catalog.descriptor(for: id)?.location == original else { return .superseded }
        let version = refreshGeneration
        let request = modelRequest
        let discover = self.discover
        let fresh = await BlockingWork.run { () -> EngineCatalog? in
            var info = stat()
            guard lstat(original.path, &info) != 0, errno == ENOENT else { return nil }
            let scanned = discover()
            // A drive can reappear during verification of another copy.
            guard lstat(original.path, &info) != 0, errno == ENOENT else { return nil }
            return scanned
        }
        guard !isShutDown, !Task.isCancelled, request == modelRequest,
              refreshGeneration == version, self.catalog == catalog else { return .superseded }
        guard let fresh else { return .ready }
        guard let copy = fresh.descriptor(for: id), copy.product == .gemma4_12b,
              copy.location != original else { return .missing }
        // Publishing a missing Gemma would move an unsent chat to another model.
        // Adopt only the verified replacement, keeping other picker entries intact.
        setCatalog(EngineCatalog(models: catalog.models.map { $0.id == id ? copy : $0 },
                                 skipped: catalog.skipped.filter { $0.location != copy.location }))
        return .ready
    }

    public func refreshCatalog() async {
        guard !isShutDown else { return }
        refreshGeneration &+= 1
        let generation = refreshGeneration
        let discover = self.discover
        let fresh = await BlockingWork.run { discover() }
        // A newer refresh started meanwhile: its catalog wins.
        guard !isShutDown, generation == refreshGeneration else { return }
        discovery = nil
        setCatalog(fresh)
        // Replace an idle, empty host now so its rows and the next load agree;
        // a busy or loaded one is replaced when a request needs it.
        if let host, host.catalog != fresh, replacement == nil {
            let status = host.status
            if status.phase == .empty, status.activeRequests == 0, status.queuedRequests == 0,
               inFlight[ObjectIdentifier(host), default: 0] == 0 {
                await replaceHost(with: fresh)
            }
        }
        broadcaster.publish()
    }

    static func options(catalog: EngineCatalog, status: EngineHostStatus,
                        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> [ModelOption] {
        AppModel.engineModels.map { model in
            guard let descriptor = catalog.descriptor(for: model.modelID) else {
                // Where Settings > Models does not offer it (below its floor,
                // or too large for this Mac), the memory reason comes first,
                // not a pointer to a row that is not there.
                if let reason = MemoryFit(physicalMemory: physicalMemory).missingModelReason(model) {
                    return ModelOption(model: model, availability: .notInstalled(reason: reason), isMemoryLimited: true)
                }
                if let reason = catalog.unavailableReason(for: model.modelID) {
                    return ModelOption(model: model, availability: .notInstalled(reason: unavailableReason(reason, for: model)))
                }
                return ModelOption(model: model, availability: .notInstalled(reason: notInstalledReason(model)))
            }
            if let reason = memoryGateReason(model, physicalMemory: physicalMemory) {
                return ModelOption(model: model, availability: .notInstalled(reason: reason), isMemoryLimited: true,
                                   sizeBytes: descriptor.sizeBytes, location: descriptor.location)
            }
            let availability: ModelAvailability
            if status.residentModelID == model.modelID, status.phase == .ready {
                availability = .loaded
            } else if status.targetModelID == model.modelID, status.phase == .loading {
                availability = .loading
            } else if status.targetModelID == model.modelID, status.phase == .unloading {
                availability = .unloading
            } else {
                availability = .ready
            }
            return ModelOption(model: model, availability: availability,
                               sizeBytes: descriptor.sizeBytes,
                               contextLength: descriptor.contextLength,
                               textContextCeiling: descriptor.textContextCeiling(
                                   options: .standardApp, physicalMemory: physicalMemory),
                               location: descriptor.location,
                               seesImages: model.supportsImageUnderstanding && descriptor.visionProjector != nil,
                               imageUnderstandingBytes: descriptor.visionProjector?.sizeBytes ?? 0,
                               imageUnderstandingLocation: model.supportsImageUnderstanding
                                   ? descriptor.visionProjector?.location : nil)
        }
    }

    private func currentCatalog() async -> EngineCatalog {
        if let catalog { return catalog }
        let task: Task<EngineCatalog, Never>
        if let discovery {
            task = discovery
        } else {
            let discover = self.discover
            task = Task.detached { await BlockingWork.run { discover() } }
            discovery = task
        }
        let result = await task.value
        // A refresh may have stored a newer catalog while this one ran.
        if let catalog { return catalog }
        if discovery == task { discovery = nil }
        setCatalog(result)
        return result
    }

    /// Stores `fresh` and tells subscribers when it differs.
    private func setCatalog(_ fresh: EngineCatalog) {
        let changed = catalog != fresh
        if changed { host?.validatePendingLoads(against: fresh) }
        catalog = fresh
        if changed { broadcaster.bumpCatalogRevision() }
    }

    // MARK: Host

    /// The host that should serve `model`, created or replaced as needed,
    /// reserved for the caller until `release(_:)`: a replacement waits for
    /// every reservation on the old host before shutting it down.
    private func reserveHost(for model: AppModel) async throws -> EngineHost {
        while true {
            if isShutDown { throw EngineServiceError.shuttingDown }
            try Task.checkCancellation()
            if let replacement {
                await replacement.value
                continue
            }
            let catalog = await currentCatalog()
            if isShutDown { throw EngineServiceError.shuttingDown }
            try Task.checkCancellation()
            if replacement != nil { continue }
            // A refresh can remove a previously offered model. Reject it
            // against the current catalog before displacing the resident.
            let target: EngineModelDescriptor
            do { target = try catalog.resolve(model.modelID) }
            catch { throw Self.map(error, stage: .load) }
            guard let host else {
                let fresh = makeHost(catalog, observer)
                host = fresh
                broadcaster.setHost(fresh)
                return reserve(fresh)
            }
            if host.catalog == catalog { return reserve(host) }
            // The old host still serves this model exactly as discovered now.
            if host.catalog.descriptor(for: model.modelID) == target {
                return reserve(host)
            }
            await replaceHost(with: catalog, target: target)
        }
    }

    private func reserve(_ host: EngineHost) -> EngineHost {
        inFlight[ObjectIdentifier(host), default: 0] += 1
        return host
    }

    private func release(_ host: EngineHost) {
        let id = ObjectIdentifier(host)
        let count = inFlight[id, default: 1] - 1
        guard count == 0 else {
            inFlight[id] = count
            return
        }
        inFlight[id] = nil
        for waiter in drainWaiters.removeValue(forKey: id) ?? [] { waiter.resume() }
    }

    /// Returns once nothing holds a reservation on `host`.
    private func drain(_ host: EngineHost) async {
        let id = ObjectIdentifier(host)
        guard inFlight[id, default: 0] > 0 else { return }
        await withCheckedContinuation { drainWaiters[id, default: []].append($0) }
    }

    /// Waits until every request and load already handed the old host has
    /// finished, shuts it down (releasing its model), then installs a host
    /// over `catalog`. Concurrent callers wait; no request is cancelled.
    private func replaceHost(with catalog: EngineCatalog, target: EngineModelDescriptor? = nil) async {
        if let replacement { return await replacement.value }
        let old = host
        let task = Task {
            if let old {
                await self.drain(old)
                // Until shutdown starts, the old host can still serve work.
                // Wake all waiters to reconsider a cancelled or stale switch.
                if let target, Task.isCancelled || self.catalog?.descriptor(for: target.id) != target {
                    self.replacement = nil
                    return
                }
                await old.shutdown()
            }
            self.installHost(catalog)
        }
        replacement = task
        await withTaskCancellationHandler {
            await task.value
        } onCancel: {
            if target != nil { task.cancel() }
        }
    }

    private func installHost(_ catalog: EngineCatalog) {
        replacement = nil
        guard !isShutDown else { return }
        let fresh = makeHost(catalog, observer)
        host = fresh
        broadcaster.setHost(fresh)
        broadcaster.publish()
    }

    private nonisolated var observer: @Sendable (EngineHostEvent) -> Void {
        { [weak self, broadcaster] event in
            if case .unloadStarted = event { self?.swiftPrepared.withLock { $0 = false } }
            broadcaster.publish(after: event)
        }
    }

    // MARK: Status

    public nonisolated var status: EngineServiceStatus { broadcaster.current }

    public nonisolated func statusUpdates() -> AsyncStream<EngineServiceStatus> {
        broadcaster.subscribe()
    }

    // MARK: Lifecycle

    public func load(_ model: AppModel) async throws {
        try await withReservedHost(model) { host in
            do { try await host.load(model.modelID) } catch { throw Self.map(error, stage: .load) }
        }
        broadcaster.publish()
    }

    public func unload() async throws {
        if isShutDown { throw EngineServiceError.shuttingDown }
        modelRequest &+= 1
        await replacement?.value
        // Nothing can be resident without a host.
        guard let host else { return }
        _ = reserve(host)
        defer { release(host) }
        do { try await host.unload() } catch { throw Self.map(error, stage: .load) }
        broadcaster.publish()
    }

    public func cancelActiveGeneration() async {
        await host?.cancelActiveRequest()
    }

    /// Stops the current host first (cancelling its request and releasing its
    /// model), so quitting never waits behind a replacement still draining.
    public func shutdown() async {
        guard !isShutDown else { return }
        isShutDown = true
        await host?.shutdown()
        await replacement?.value
        await host?.shutdown()
        broadcaster.publish()
        broadcaster.finish()
    }

    /// Runs `body` on the host for `model`, reserved for the duration.
    private func withReservedHost<T: Sendable>(_ model: AppModel,
                                               _ body: (EngineHost) async throws -> T) async throws -> T {
        guard model.isCurrent else { throw EngineServiceError.unknownModel(model.modelID) }
        if let reason = Self.memoryGateReason(model, physicalMemory: physicalMemory) {
            throw EngineServiceError.notInstalled(model: model.name, reason: reason)
        }
        if !Task.isCancelled { modelRequest &+= 1 }
        let host = try await reserveHost(for: model)
        defer { release(host) }
        return try await body(host)
    }

    // MARK: Generation

    public nonisolated func generate(model: AppModel, turns: [ChatTurn],
                                     options: GenerationOptions) -> GenerationStream {
        generate(model: model, turns: turns, options: options, selection: nil)
    }

    nonisolated func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions,
                              selection: SelectedSourceAccess?) -> GenerationStream {
        GenerationStream { continuation in
            Task {
                do {
                    let summary = try await self.run(model: model, turns: turns, options: options,
                                                     selection: selection) { update in
                        continuation.yield(update)
                    }
                    continuation.yield(.completed(summary))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// Opening the single restartable slot can evict another chat. Do that
    /// only after admission and only when a full prefix plus logits fits.
    static func admit(_ prepared: EnginePreparedPrompt, window: Int, reserve: Int,
                      checkpoint: () -> EnginePrefixFile?) throws -> EnginePreparedPrompt {
        let count = prepared.promptTokens.count
        let needed = max(0, reserve)
        if window < count || window - count < needed {
            throw EngineServiceError.requestTooLarge(
                "The prompt uses \(count) tokens and the answer needs \(needed) more.")
        }
        try Task.checkCancellation()
        guard count > LlamaBackend.logicalBatch else { return prepared }
        let file = checkpoint()
        try Task.checkCancellation()
        guard let file else { return prepared }
        var request = prepared.request
        request.prefixFile = file
        var admitted = EnginePreparedPrompt(request: request, promptTokens: prepared.promptTokens,
                                            needsToolTemplate: prepared.needsToolTemplate)
        admitted.contextLimit = prepared.contextLimit
        return admitted
    }

    private func run(model: AppModel, turns: [ChatTurn], options: GenerationOptions,
                     selection: SelectedSourceAccess? = nil,
                     emit: @escaping @Sendable (GenerationUpdate) -> Void) async throws -> GenerationSummary {
        let broadcaster = self.broadcaster
        let watch = watchPressure
        let sample = model == .swiftQwen4 && physicalMemory == 32 << 30 ? swiftPressureSample : nil
        let messages = turns.map { Self.message($0, for: model) }
        let tools = options.tools.map {
            MFTokenizer.FunctionDefinition(name: $0.name, description: $0.description,
                                           parameters: Self.engineJSON($0.parameters))
        }
        broadcaster.publish()
        defer { broadcaster.publish() }
        return try await withReservedHost(model) { host in
            let started = StartFlag()
            do {
                let answer: @Sendable (any EngineModel) async throws -> GenerationSummary = { engineModel in
                    // Sample inside the FIFO and after subscribing. A repeat
                    // inside the live window may need no allocation at all.
                    if let sample, self.swiftPrepared.withLock({ $0 }),
                       let level = sample(), level == 2 || level == 4 {
                        throw EngineServiceError.pressureInterruption
                    }
                    var config = engineModel.traits.generationDefaults
                    if let temperature = options.temperature { config.temperature = temperature }
                    if let seed = options.seed { config.seed = seed }
                    let effort = Self.reasoningEffort(for: model, thinking: options.thinking,
                                                      acceptsReasoningEffort: engineModel.traits.acceptsReasoningEffort)
                    var request = EngineRequest(messages: messages, tools: tools, generationConfig: config,
                                                maximumCompletionTokens: Self.completionLimit(for: model, options),
                                                reasoningEffort: effort,
                                                // Replay earlier turns' reasoning too (Qwen templates
                                                // drop it before the last user turn otherwise).
                                                preserveThinking: engineModel.traits.acceptsReasoningEffort,
                                                media: engineModel.traits.supportsVision
                                                    ? Self.media(turns) : [:])
                    request.privatePrefixScope = options.privatePrefixScope
                    if request.media.isEmpty, model == .swiftQwen4 {
                        request.qwenPagingScope = options.qwenPagingScope
                    }
                    // A warning may have arrived during the sample or request setup.
                    try Task.checkCancellation()
                    if let selection {
                        guard options.documentTicket == nil, request.privatePrefixScope == nil,
                              !request.needsToolTemplate, request.media.isEmpty,
                              request.qwenPagingScope == nil else { throw CancellationError() }
                        try await selection.check()
                    }
                    let prepared = try await engineModel.prepare(request)
                    try Task.checkCancellation()
                    if sample != nil { self.swiftPrepared.withLock { $0 = true } }
                    let count = prepared.promptTokens.count
                    // A loaded context can be smaller than its catalog listing.
                    // Apply the same quarter-window ceiling as ContextBudget.
                    let window = prepared.contextLimit ?? engineModel.traits.maxContext
                    emit(.prepared(promptTokens: count, window: window))
                    // A selection has no compaction or continuation path. A partial reply
                    // cannot be approved as the complete answer to the selected question.
                    let reserve = Self.admissionReserve(for: model, options: options, window: window,
                                                        isSelection: selection != nil)
                    let admitted = try Self.admit(prepared, window: window, reserve: reserve) {
                        guard let ticket = options.documentTicket, request.media.isEmpty,
                              engineModel.traits.reusesPromptPrefixes,
                              engineModel.traits.maxContext <= 524_288 else { return nil }
                        return DocumentCache.checkpoint(
                            ticket: ticket, model: model,
                            inputCharacters: turns.reduce(0) { $0 + ($1.content?.utf8.count ?? 0) })
                    }
                    // Source access can change during either a FIFO wait or preparation.
                    try await selection?.check()
                    let completion = try await engineModel.generate(admitted) { event in
                        switch event {
                        case .content(let text): emit(.content(text))
                        case .reasoning(let text): emit(.reasoning(text))
                        case .toolCall(let call): emit(.toolCall(Self.toolCall(call)))
                        }
                    }
                    var summary = Self.summary(completion)
                    summary.draftDisablesReuse = engineModel.traits.usesDraftDecoding
                        && !engineModel.traits.reusesPromptPrefixes
                    return summary
                }
                return try await host.withModel(model.modelID,
                                                onQueued: { broadcaster.publishQueued() }) { engineModel in
                    started.set()
                    broadcaster.publish()
                    return try await AnswerPressure<GenerationSummary>().run(watch) { try await answer(engineModel) }
                }
            } catch {
                let failure = Self.map(error, stage: started.isSet ? .generation : .load)
                if selection != nil, let typed = failure as? EngineServiceError, case .requestTooLarge = typed {
                    throw Self.selectionTooLarge
                }
                throw failure
            }
        }
    }

    /// The app's summary of a finished generation: the engine's text, calls,
    /// usage and timings.
    static func summary(_ completion: EngineCompletion) -> GenerationSummary {
        let finish: GenerationFinish = switch completion.finishReason {
        case .stop: .stop
        case .length: .length
        case .toolCalls: .toolCalls
        }
        return GenerationSummary(
            content: completion.content,
            reasoning: completion.reasoningContent,
            toolCalls: completion.toolCalls.map(Self.toolCall),
            finish: finish,
            promptTokens: completion.usage.promptTokens,
            completionTokens: completion.usage.completionTokens,
            prefillSeconds: completion.timings.prefillSeconds,
            decodeSeconds: completion.timings.decodeSeconds,
            cachedPromptTokens: completion.usage.cachedPromptTokens,
            reasoningTokens: completion.usage.reasoningTokens,
            draftTokensProposed: completion.timings.draftTokensProposed,
            draftTokensAccepted: completion.timings.draftTokensAccepted)
    }

    private static let selectionTooLarge = EngineServiceError.requestTooLarge(
        "Choose fewer or smaller sources, or shorten your question to leave room for the answer.")

    // MARK: Mapping

    /// The pictures of the user turns, decoded, by turn index. A picture
    /// ImageIO cannot read is left out (the turn's text still names it).
    static func media(_ turns: [ChatTurn]) -> [Int: [EngineMedia]] {
        var media: [Int: [EngineMedia]] = [:]
        for (index, turn) in turns.enumerated() where turn.role == .user && !turn.images.isEmpty {
            let decoded = turn.images.compactMap { EngineMedia.image(encoded: $0.data) }
            if !decoded.isEmpty { media[index] = decoded }
        }
        return media
    }

    /// Maps `GenerationOptions.thinking` to an engine effort level. Models
    /// without a thinking switch (such as Pico, whose template refuses `xhigh`)
    /// always keep their template default. Muse keeps it too, except that a
    /// request for no thinking gets its lowest level: it has no off, and an
    /// omitted level would mean its highest.
    static func reasoningEffort(for model: AppModel, thinking: Bool?,
                                acceptsReasoningEffort: Bool) -> QwenReasoningEffort? {
        guard acceptsReasoningEffort else { return nil }
        if model == .museGlimmer30B { return thinking == false ? .low : nil }
        guard model.supportsThinking else { return nil }
        switch thinking ?? model.defaultThinking {
        case .some(true): return .xhigh
        case .some(false): return .off
        case nil: return nil
        }
    }

    /// Extra completion tokens granted to short answer-only utility jobs on
    /// Muse, which always thinks: at its lowest level it has used up to 1,520
    /// characters, about 400 tokens.
    static let museReasoningHeadroom = 1_024

    static func reasoningHeadroom(for model: AppModel, _ options: GenerationOptions) -> Int {
        guard model == .museGlimmer30B, options.thinking == false,
              options.allowsReasoningHeadroom, options.maximumCompletionTokens > 0 else { return 0 }
        return museReasoningHeadroom
    }

    /// The request's token cap. Only short utility jobs that explicitly mark
    /// their cap as answer-only (`allowsReasoningHeadroom`) get Muse's extra
    /// thinking room; smoke, full chat, Answer now and cutoff retries keep
    /// their exact hard caps.
    static func completionLimit(for model: AppModel, _ options: GenerationOptions) -> Int {
        let room = reasoningHeadroom(for: model, options)
        guard room > 0 else { return options.maximumCompletionTokens }
        let (sum, overflow) = options.maximumCompletionTokens.addingReportingOverflow(room)
        return overflow ? .max : sum
    }

    /// Tokens reserved in the prepared context before generation starts.
    /// Aligns short Muse utility jobs with their effective completion cap so
    /// tight contexts reject or re-chunk cleanly before generating.
    static func admissionReserve(for model: AppModel, options: GenerationOptions,
                                 window: Int, isSelection: Bool) -> Int {
        let effectiveCap = max(0, completionLimit(for: model, options))
        if isSelection { return effectiveCap }
        let base = min(max(0, options.reservedAnswerTokens), max(0, window) / 4)
        guard reasoningHeadroom(for: model, options) > 0 else { return base }
        return max(base, effectiveCap)
    }

    static func message(_ turn: ChatTurn, for model: AppModel) -> MFTokenizer.Message {
        let role: MFTokenizer.Role = switch turn.role {
        case .system: .system
        case .user: .user
        case .assistant: .assistant
        case .tool: .tool
        }
        // Pico's template refuses an assistant turn with no reasoning field,
        // such as an earlier answer by another model.
        let reasoning = turn.reasoning ?? (model == .k2Horizon_3_7b && role == .assistant ? "" : nil)
        return MFTokenizer.Message(
            role: role, content: turn.content,
            toolCalls: turn.toolCalls.map {
                MFTokenizer.HistoricalToolCall(id: $0.id, name: $0.name, arguments: engineJSON($0.arguments))
            },
            toolCallID: turn.toolCallID, name: turn.toolName, reasoningContent: reasoning)
    }

    static func toolCall(_ call: ParsedToolCall) -> ToolCall {
        ToolCall(id: call.id, name: call.name, arguments: appJSON(call.arguments), argumentsJSON: call.argumentsJSON)
    }

    static func engineJSON(_ value: ToolJSON) -> JSONValue {
        switch value {
        case .null: .null
        case .bool(let b): .bool(b)
        case .integer(let i): .integer(i)
        case .number(let d): .number(d)
        case .string(let s): .string(s)
        case .array(let a): .array(a.map(engineJSON))
        case .object(let o): .object(o.mapValues(engineJSON))
        }
    }

    static func appJSON(_ value: JSONValue) -> ToolJSON {
        switch value {
        case .null: .null
        case .bool(let b): .bool(b)
        case .integer(let i): .integer(i)
        case .unsignedInteger(let u): u <= UInt64(Int64.max) ? .integer(Int64(u)) : .number(Double(u))
        case .decimal(let d): .number(NSDecimalNumber(decimal: d).doubleValue)
        case .number(let d): .number(d)
        case .string(let s): .string(s)
        case .array(let a): .array(a.map(appJSON))
        case .object(let o): .object(o.mapValues(appJSON))
        }
    }

    /// Where an error came from: getting the model resident, or running the
    /// request on it.
    enum Stage { case load, generation }

    /// The host stores the backend description after erasing the error type.
    /// Use the same display text there and for the thrown load failure.
    private static func fileFailureMessage(_ message: String) -> String {
        let fallback: String
        if message.hasPrefix(LlamaBackendError.modelLoadFailed("").description) {
            fallback = "the model file"
        } else if message.hasPrefix(LlamaBackendError.projectorFailed("could not load ").description),
                  message.contains("/") {
            fallback = "the vision projector file"
        } else {
            return message
        }
        // Only the product catalog can supply a displayable file name.
        let sources = Array(DownloadSource.product.values) + Array(DownloadSource.imageUnderstanding.values)
        let names = sources.flatMap { [$0.localFileName] + $0.knownParts.map(\.localFileName) }
        let file = names.first { message.hasSuffix("/" + $0) } ?? fallback
        return "Couldn’t open \(file). Check that the file is available on this Mac."
    }

    /// Maps every error to an `EngineServiceError`, except cancellation,
    /// which stays `CancellationError` so callers can tell a stop apart.
    static func map(_ error: any Error, stage: Stage = .generation) -> any Error {
        if error is CancellationError || error is EngineServiceError { return error }
        guard let engineError = error as? EngineError else {
            let message = fileFailureMessage(String(describing: error))
            return switch stage {
            case .load: EngineServiceError.loadFailed(message)
            case .generation: EngineServiceError.generationFailed(message)
            }
        }
        return switch engineError {
        case .unknownModel(let id): EngineServiceError.unknownModel(id)
        case .modelNotRunnable(let id, let reason):
            EngineServiceError.notInstalled(model: AppModel(modelID: id)?.name ?? id, reason: reason)
        case .backendUnavailable: EngineServiceError.engineUnavailable
        case .invalidRequest(let message, _, let code):
            code == "context_length_exceeded"
                ? EngineServiceError.requestTooLarge(message)
                : EngineServiceError.invalidRequest(message)
        case .queueFull: EngineServiceError.busy
        case .shuttingDown: EngineServiceError.shuttingDown
        case .modelUnloaded: EngineServiceError.modelUnloaded
        }
    }

    static func status(_ status: EngineHostStatus) -> EngineServiceStatus {
        let phase: EngineServiceStatus.Phase = switch status.phase {
        case .empty: .empty
        case .loading: .loading
        case .ready: .ready
        case .unloading: .unloading
        }
        return EngineServiceStatus(
            phase: phase,
            residentModel: status.residentModelID.flatMap(AppModel.init(modelID:)),
            targetModel: status.targetModelID.flatMap(AppModel.init(modelID:)),
            isGenerating: status.activeRequests > 0,
            queuedRequests: status.queuedRequests,
            lastLoadFailure: status.lastLoadFailure.map { fileFailureMessage($0.message) },
            lastLoadFailureModel: status.lastLoadFailure.flatMap { AppModel(modelID: $0.modelID) })
    }
}

/// Bound to one host body. A late dispatch callback can only reach this
/// body's worker, never a successor that has since acquired the FIFO gate.
private final class AnswerPressure<Output: Sendable>: Sendable {
    private struct State {
        var interrupted = false
        var worker: Task<Output, Error>?
    }
    private let state = Mutex(State())

    private func interrupt() {
        let worker = state.withLock { state in
            state.interrupted = true
            return state.worker
        }
        // Cancellation handlers can run synchronously. Hold no lock here.
        worker?.cancel()
    }

    func run(_ watch: EngineService.PressureWatch?,
             body: @escaping @Sendable () async throws -> Output) async throws -> Output {
        guard let watch else { return try await body() }
        try Task.checkCancellation()
        let unregister = watch { [self] level in
            if level != .normal { interrupt() }
        }
        defer { unregister() }
        try Task.checkCancellation()
        let worker = try state.withLock { state -> Task<Output, Error> in
            guard !state.interrupted else { throw EngineServiceError.pressureInterruption }
            let task = Task {
                try Task.checkCancellation()
                return try await body()
            }
            state.worker = task
            return task
        }
        // Always wait for cancellation cleanup under the host reservation.
        let result = await withTaskCancellationHandler {
            await worker.result
        } onCancel: {
            worker.cancel()
        }
        let interrupted = state.withLock { state in
            state.worker = nil
            return state.interrupted
        }
        try Task.checkCancellation()
        if interrupted { throw EngineServiceError.pressureInterruption }
        return try result.get()
    }
}

extension EngineServiceError {
    static let pressureInterruption = Self.generationFailed(
        "Memory is low on this Mac. Wait for memory to become available, then try again.")
}

/// Set once the request body runs, so an error before it counts as a load
/// failure and one after it as a generation failure.
private final class StartFlag: Sendable {
    private let value = Mutex(false)
    var isSet: Bool { value.withLock { $0 } }
    func set() { value.withLock { $0 = true } }
}

/// Fans host status out to every subscriber. Publishing re-reads the host's
/// synchronous snapshot, so subscribers always see a consistent status.
final class StatusBroadcaster: Sendable {
    private struct State {
        var host: EngineHost?
        var last = EngineServiceStatus.empty
        var subscribers: [UUID: AsyncStream<EngineServiceStatus>.Continuation] = [:]
        var isFinished = false
        var catalogRevision = 0

        /// The host's status with the service's own fields.
        var snapshot: EngineServiceStatus {
            var status = host.map { EngineService.status($0.status) } ?? last
            status.catalogRevision = catalogRevision
            return status
        }
    }

    private let state = Mutex(State())

    var current: EngineServiceStatus {
        state.withLock { $0.snapshot }
    }

    /// The catalog changed: subscribers re-read `models()`.
    func bumpCatalogRevision() {
        state.withLock { $0.catalogRevision += 1 }
        publish()
    }

    func setHost(_ host: EngineHost) {
        state.withLock { $0.host = host }
    }

    /// Publishes the status a host event leads to. The host reports
    /// `unloadFinished` (idle, requested, shutdown) just before it moves its
    /// status from unloading to empty, so that one is published as empty.
    func publish(after event: EngineHostEvent) {
        guard case .unloadFinished(let modelID, let reason) = event else { return publish() }
        // A swap keeps the status at loading; the next load publishes it.
        if case .swap = reason { return publish() }
        publish { status in
            guard status.phase == .unloading, status.targetModel?.modelID == modelID else { return }
            status.phase = .empty
            status.targetModel = nil
        }
    }

    /// The host calls `onQueued` just before it counts the new waiter and
    /// publishes nothing after, so this publishes the count it is about to
    /// have.
    func publishQueued() {
        publish { $0.queuedRequests += 1 }
    }

    func publish(adjust: (inout EngineServiceStatus) -> Void = { _ in }) {
        state.withLock { s in
            guard !s.isFinished else { return }
            var next = s.snapshot
            adjust(&next)
            guard next != s.last else { return }
            s.last = next
            for continuation in s.subscribers.values { continuation.yield(next) }
        }
    }

    /// Yields the current status first. After `finish()` the stream yields
    /// that one status and ends.
    func subscribe() -> AsyncStream<EngineServiceStatus> {
        let (stream, continuation) = AsyncStream<EngineServiceStatus>.makeStream(bufferingPolicy: .bufferingNewest(1))
        let id = UUID()
        let finished = state.withLock { s -> Bool in
            continuation.yield(s.snapshot)
            guard !s.isFinished else { return true }
            s.subscribers[id] = continuation
            return false
        }
        if finished {
            continuation.finish()
            return stream
        }
        continuation.onTermination = { [weak self] _ in
            self?.state.withLock { _ = $0.subscribers.removeValue(forKey: id) }
        }
        return stream
    }

    func finish() {
        let subscribers = state.withLock { s in
            s.isFinished = true
            defer { s.subscribers.removeAll() }
            return Array(s.subscribers.values)
        }
        for continuation in subscribers { continuation.finish() }
    }
}
