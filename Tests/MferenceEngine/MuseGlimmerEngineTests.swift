import Foundation
import LlamaCpp
@testable import Mference
@testable import MferenceEngine
import Testing

/// Muse Glimmer 1.5 30B Exact-QAD in the engine: KV accounting, admission,
/// context parameters, prefix reuse and reasoning. Loads no model, tokenizer
/// or GPU context.
@Suite("Muse Glimmer engine")
struct MuseGlimmerEngineTests {
    private static let file = ProductWeights.museGlimmerExactQAD

    private func muse(size: UInt64 = ProductWeights.museGlimmerExactQAD.sizeBytes, architecture: String = "muse-glimmer",
                      hasDraft: Bool = false) -> EngineModelDescriptor {
        EngineModelDescriptor(
            id: EngineProductSlot.museGlimmer30B.modelID, displayName: "fixture", engine: .llamaCpp,
            format: .gguf(.init(architecture: architecture, contextLength: 1_048_576,
                                tensorCount: 731, nextNTensorCount: hasDraft ? 1 : 0, embeddingLength: 6_656)),
            location: URL(filePath: "/unused").appending(path: Self.file.fileName), sizeBytes: size,
            contextLength: 1_048_576, product: .museGlimmer30B)
    }

    /// `availableMiB` is what the governor can grant after its 4 GiB headroom.
    private func budget(_ gib: UInt64 = 32, availableMiB: UInt64, metalMiB: UInt64 = 12_288,
                        device: Bool = true) -> LiveMemoryBudget {
        budgetBytes(gib, available: availableMiB << 20, metal: metalMiB << 20, device: device)
    }

    /// `available` is what the governor can grant after its 4 GiB headroom.
    private func budgetBytes(_ gib: UInt64 = 32, available: UInt64, metal: UInt64 = 12_288 << 20,
                             device: Bool = true) -> LiveMemoryBudget {
        LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: gib << 30, free: (4 << 30) + available,
                               inactive: 0, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: device ? metal + (512 << 20) : nil,
                               gpuCurrentAllocated: 0)
        })
    }

    /// A 32 GiB Mac in use, just after the weights were mapped: 96 MiB free
    /// and 6 GiB of file pages, none provably inactive.
    private func busyMac() -> LiveMemoryBudget {
        LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: 96 << 20, inactive: 0, purgeable: 0, speculative: 0,
                               active: 7 << 30, external: 6 << 30, wired: 12 << 30, compressed: 3 << 30,
                               gpuRecommendedMaxWorkingSet: 24 << 30, gpuCurrentAllocated: 12 << 30)
        })
    }

    // MARK: Memory

    @Test func everyLayerIsChargedForTheWholeContext() throws {
        // 52 layers, two KV heads of 128, keys and values: the 39 local
        // layers are kept at full length beside the 13 global ones.
        let rotation: UInt64 = 4_259_840
        #expect(LlamaKVCapacity.bytesPerPosition(product: .museGlimmer30B, draft: false) == 53_248)
        #expect(LlamaKVCapacity.bytesPerPosition(product: .museGlimmer30B, draft: false, precision: .q8_0) == 28_288)
        let exact = try #require(LlamaKVCapacity(muse(), options: .init()))
        let app = try #require(LlamaKVCapacity.automatic(muse(), options: .standardApp))
        for (positions, mib) in [(8_192, UInt64(416)), (32_768, 1_664), (65_536, 3_328)] {
            #expect(exact.stateBytes(positions) == mib << 20)
        }
        for (positions, mib) in [(8_192, UInt64(221)), (32_768, 884), (65_536, 1_768)] {
            #expect(app.stateBytes(positions) == (mib << 20) + rotation)
        }
    }

    @Test func quantizedStateAndPaddingMatchLlamaCpp() throws {
        let rotation: UInt64 = 52 * (128 * 128 + 64 * 64) * 4
        #expect(rotation == 4_259_840)
        let f16 = try #require(LlamaKVCapacity(muse(), options: .init(kvCacheType: .f16)))
        let q8 = try #require(LlamaKVCapacity(muse(), options: .init(kvCacheType: .q8_0)))
        let q4 = try #require(LlamaKVCapacity(muse(), options: .init(kvCacheType: .q4_0)))
        // 256-position padding applies to every precision; rotation applies only to quantized KV.
        #expect(f16.stateBytes(1) == 13 << 20)
        #expect(f16.stateBytes(256) == 13 << 20)
        #expect(f16.stateBytes(257) == 26 << 20)
        #expect(f16.stateBytes(8_193) == 429 << 20)
        #expect(q8.stateBytes(1) == 256 * 28_288 + rotation)
        #expect(q8.stateBytes(257) == 512 * 28_288 + rotation)
        #expect(q8.stateBytes(8_193) == 8_448 * 28_288 + rotation)
        // Matches M1 Max measured target=931201024 at 32,768 Q8_0.
        #expect(q8.stateBytes(32_768) == 931_201_024)
        #expect(q8.stateBytes(65_536) == 1_858_142_208)
        #expect(q4.stateBytes(32_768) == 490_733_568 + rotation)
    }

    @Test func admissionAndCeilingsChargePaddingAndRotation() throws {
        let rotation: UInt64 = 4_259_840
        let scratch: UInt64 = 1_024 << 20

        // Fixed load charges 256-position padding (8,193 pads to 8,448 = 429 MiB FP16).
        let fixedFP16 = try #require(LlamaKVCapacity(muse(), options: .init(kvCacheType: .f16)))
        let padded8193 = (UInt64(429) << 20) + scratch
        #expect(fixedFP16.reserveFixed(8_193, requested: true,
                                       budget: budgetBytes(available: 8 << 30, metal: padded8193 - 1),
                                       normalPressure: { true }) == nil)
        let exact8193 = try #require(fixedFP16.reserveFixed(8_193, requested: true,
                                                            budget: budgetBytes(available: 8 << 30, metal: padded8193),
                                                            normalPressure: { true }))
        #expect(exact8193.positions == 8_193 && exact8193.reservation.bytes == padded8193)
        exact8193.reservation.release()

        // Fixed Q8 load charges rotation: explicit 32K refuses when only unrotated fits;
        // default halves to 16K and still charges rotation.
        let fixedQ8 = try #require(LlamaKVCapacity(muse(), options: .init(kvCacheType: .q8_0)))
        let unrotated32KQ8 = UInt64(1_908) << 20
        #expect(fixedQ8.reserveFixed(32_768, requested: true,
                                     budget: budgetBytes(available: 8 << 30, metal: unrotated32KQ8),
                                     normalPressure: { true }) == nil)
        let halvedQ8 = try #require(fixedQ8.reserveFixed(32_768, requested: false,
                                                         budget: budgetBytes(available: 8 << 30, metal: unrotated32KQ8),
                                                         normalPressure: { true }))
        #expect(halvedQ8.positions == 16_384 && halvedQ8.reservation.bytes == (UInt64(1_466) << 20) + rotation)
        halvedQ8.reservation.release()

        // Replacement step-down subtracts rotation before aligning to 4,096 so it lands on
        // 57,344 instead of overestimating 61,440 and failing the final reservation.
        let app = try #require(LlamaKVCapacity.automatic(muse(), options: .standardApp))
        let need61440 = UInt64(61_440) * 28_288 + rotation + scratch
        let stepped = try #require(app.reserve(65_536, minimum: 32_769, cold: false, replacing: 32_768,
                                               budget: budgetBytes(available: need61440 - 1),
                                               normalPressure: { true }))
        #expect(stepped.positions == 57_344 && stepped.reservation.bytes == UInt64(57_344) * 28_288 + rotation + scratch)
        stepped.reservation.release()
        let exact61440 = try #require(app.reserve(65_536, minimum: 32_769, cold: false, replacing: 32_768,
                                                  budget: budgetBytes(available: need61440),
                                                  normalPressure: { true }))
        #expect(exact61440.positions == 61_440 && exact61440.reservation.bytes == need61440)
        exact61440.reservation.release()

        // Cold baseline fallback charges rotation for both 32K and 8K Q8_0.
        let baseline32K = try #require(LlamaKVCapacity.reserveBaseline(
            muse(), positions: 32_768, prompt: 512, completion: 4_096, precision: .q8_0, useDraft: false,
            budget: busyMac(), normalPressure: { true }))
        #expect(baseline32K.positions == 32_768 && baseline32K.reservation.bytes == unrotated32KQ8 + rotation)
        baseline32K.reservation.release()
        let shortFor8K = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: (1_245 + 512) << 20,
                               inactive: 0, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: 24 << 30, gpuCurrentAllocated: 12 << 30)
        })
        #expect(LlamaKVCapacity.reserveBaseline(
            muse(), positions: 32_768, prompt: 4_096, completion: 4_096, precision: .q8_0, useDraft: false,
            budget: shortFor8K, normalPressure: { true }) == nil)

        // Quantized growth ceiling accounts for both contexts' rotation matrices during replacement.
        let libraryQ8 = try #require(LlamaKVCapacity.automatic(
            muse(), options: .init(growTextContext: true, kvCacheType: .q8_0)))
        let boundaryPhysical: UInt64 = 34_450_218_000
        let ceiling = libraryQ8.ceiling(physical: boundaryPhysical)
        #expect(ceiling == 262_144)
        var current = 32_768
        while let next = libraryQ8.growth(prompt: current - 1, completion: 2, current: current, ceiling: ceiling) {
            #expect(libraryQ8.fixed + libraryQ8.stateBytes(current) + libraryQ8.stateBytes(next)
                    <= boundaryPhysical * 3 / 4)
            current = next
        }
        #expect(current == ceiling)
    }

    @Test func residentEstimateCountsWeightsGraphAndFP16KV() throws {
        let slot = EngineProductSlot.museGlimmer30B
        for (tokens, mib) in [(1, 13), (256, 13), (257, 26), (8_192, 416), (32_768, 1_664), (65_536, 3_328)] {
            #expect(slot.estimatedResidentBytes(installBytes: Self.file.sizeBytes, contextTokens: tokens)
                    == Self.file.sizeBytes + (UInt64(1_536 + mib) << 20))
        }
        #expect(slot.estimatedResidentBytes(installBytes: Self.file.sizeBytes) == 12_287_964_192)
        #expect(slot.estimatedResidentBytes(installBytes: Self.file.sizeBytes + 1) == nil)
    }

    @Test func onlyThePinnedCheckpointWithoutADraftHeadHasAPlan() {
        #expect(LlamaKVCapacity(muse(), options: .init()) != nil)
        for other in [muse(size: 1), muse(architecture: "muse-spark"), muse(hasDraft: true)] {
            #expect(LlamaKVCapacity(other, options: .init()) == nil)
            #expect(LlamaKVCapacity.automatic(other, options: .standardApp) == nil)
            #expect(other.textContextCeiling(options: .standardApp, physicalMemory: 64 << 30) == nil)
        }
        // A requested context, or a plain load, stays fixed.
        #expect(LlamaKVCapacity.automatic(muse(), options: .init()) == nil)
        #expect(LlamaKVCapacity.automatic(muse(), options: .init(ggufMaxContext: 8_192, growTextContext: true)) == nil)
        #expect(muse().resolvedContext(options: .init()) == 32_768)
        #expect(muse().resolvedContext(options: .init(ggufMaxContext: 8_192)) == 8_192)
    }

    @Test func ceilingsStartAt32GiBAndLeaveAQuarterOfMemoryFree() throws {
        for gib: UInt64 in [8, 16, 24] {
            #expect(muse().textContextCeiling(options: .standardApp, physicalMemory: gib << 30) == nil)
        }
        for gib: UInt64 in [32, 48, 64, 128] {
            #expect(muse().textContextCeiling(options: .standardApp, physicalMemory: gib << 30) == 65_536)
        }
        // The app's Q8 policy is unchanged for Muse, and nothing is drafted.
        #expect(LlamaKVCapacity.resolved(muse(), options: .standardApp, physical: 32 << 30) == .standardApp)

        let library = try #require(LlamaKVCapacity.automatic(muse(), options: .init(growTextContext: true)))
        #expect(library.ceiling(physical: 32 << 30) == 147_456)
        for gib: UInt64 in [32, 36, 48, 64, 96, 128, 256] {
            let physical = gib << 30
            let ceiling = library.ceiling(physical: physical)
            #expect(ceiling >= 32_768 && ceiling <= 1_048_576)
            var current = 32_768
            while let next = library.growth(prompt: current - 1, completion: 2, current: current, ceiling: ceiling) {
                #expect(library.fixed + library.stateBytes(current) + library.stateBytes(next) <= physical * 3 / 4)
                current = next
            }
            #expect(current == ceiling)
        }
    }

    // MARK: Admission

    @Test func aChatStartsWithTheWholeWindowWhenMemoryAllows() throws {
        let full = (UInt64(2_792) << 20) + 4_259_840
        let app = try #require(LlamaKVCapacity.automatic(muse(), options: .standardApp))
        let ceiling = app.ceiling(physical: 32 << 30)
        // A larger context replays the whole prefix, so none is planned small.
        #expect(app.swiftStart(prompt: 50, completion: 80, ceiling: ceiling, physical: 32 << 30) == nil)
        let host = budgetBytes(available: full)
        let start = try #require(app.reserve(ceiling, minimum: 32_769, cold: true,
                                             budget: host, normalPressure: { true }))
        #expect(start.positions == 65_536 && start.reservation.bytes == full)
        #expect(app.growth(prompt: 40_000, completion: 32_768, current: start.positions, ceiling: ceiling) == nil)
        start.reservation.release()
        #expect(host.reservedBytes(for: .prefixCache) == 0)
        // One byte short of that takes the next smaller aligned window.
        let less = try #require(app.reserve(ceiling, minimum: 32_769, cold: true,
                                            budget: budgetBytes(available: full - 1), normalPressure: { true }))
        #expect(less.positions == 61_440)
    }

    @Test func aBusy32GiBMacStillStartsAt32K() throws {
        let app = try #require(LlamaKVCapacity.automatic(muse(), options: .standardApp))
        let host = busyMac()
        #expect(app.reserve(65_536, minimum: 32_769, cold: true, budget: host, normalPressure: { true }) == nil)
        let start = try #require(LlamaKVCapacity.reserveBaseline(
            muse(), positions: 32_768, prompt: 512, completion: 32_768, precision: .q8_0, useDraft: false,
            budget: host, normalPressure: { true }))
        #expect(start.positions == 32_768 && start.reservation.bytes == (UInt64(1_908) << 20) + 4_259_840)
        // The estimate is spent once and never covers a second live context.
        #expect(app.reserve(32_768, cold: true, budget: host, normalPressure: { true }) == nil)
        #expect(app.reserve(65_536, replacing: 32_768, budget: host, normalPressure: { true }) == nil)
        start.reservation.release()
        #expect(app.reserve(32_768, budget: host, normalPressure: { true }) == nil)
        #expect(host.reservedBytes(for: .prefixCache) == 0)
    }

    /// The server's own load: one FP16 window for the life of the model.
    @Test func aFixedWindowIsChargedAtLoad() throws {
        let fixed = try #require(LlamaKVCapacity(muse(), options: .init()))
        func load(_ positions: Int, requested: Bool, _ host: LiveMemoryBudget)
            -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
            fixed.reserveFixed(positions, requested: requested, budget: host, normalPressure: { true })
        }
        for requested in [false, true] {
            let whole = try #require(load(32_768, requested: requested, budget(availableMiB: 2_688)))
            #expect(whole.positions == 32_768 && whole.reservation.bytes == 2_688 << 20)
        }
        // The estimate behind a cold load stops at 2 GiB. The default window
        // halves to fit it; a requested one is the caller's to change.
        let busy = busyMac()
        let halved = try #require(load(32_768, requested: false, busy))
        #expect(halved.positions == 16_384 && halved.reservation.bytes == 1_856 << 20)
        halved.reservation.release()
        #expect(load(32_768, requested: true, busy) == nil)
        for (positions, mib) in [(8_192, UInt64(1_440)), (16_384, 1_856)] {
            let hold = try #require(load(positions, requested: true, busy))
            #expect(hold.positions == positions && hold.reservation.bytes == mib << 20)
            hold.reservation.release()
        }
        #expect(busy.reservedBytes(for: .prefixCache) == 0)
        #expect(load(32_768, requested: false, budget(availableMiB: 8_192, metalMiB: 1_024)) == nil)
        #expect(fixed.reserveFixed(32_768, requested: false, budget: busy, normalPressure: { false }) == nil)
    }

    @Test func aSmallWindowNeedsRoomForThePromptAndItsAnswer() throws {
        let need8K = (UInt64(1_245) << 20) + 4_259_840
        let host = budget(availableMiB: 0)
        let small = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: need8K + (512 << 20),
                               inactive: 0, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: 24 << 30, gpuCurrentAllocated: 12 << 30)
        })
        let short = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: need8K + (512 << 20) - 1,
                               inactive: 0, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: 24 << 30, gpuCurrentAllocated: 12 << 30)
        })
        func start(_ prompt: Int, _ host: LiveMemoryBudget, pressure: Bool = true)
            -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
            LlamaKVCapacity.reserveBaseline(
                muse(), positions: 32_768, prompt: prompt, completion: 4_096, precision: .q8_0, useDraft: false,
                budget: host, normalPressure: { pressure })
        }
        let held = try #require(start(4_096, small))
        #expect(held.positions == 8_192 && held.reservation.bytes == need8K)
        held.reservation.release()
        #expect(start(4_096, short) == nil)
        #expect(start(4_097, small) == nil)
        #expect(start(4_096, small, pressure: false) == nil)
        // With 4 GiB free the cold allowance covers the whole baseline.
        #expect(start(4_096, host)?.positions == 32_768)
        for refused in [budget(24, availableMiB: 8_192), budget(availableMiB: 8_192, metalMiB: 0),
                        budget(availableMiB: 8_192, device: false)] {
            #expect(start(4_096, refused) == nil)
        }
    }

    // MARK: Context

    @Test func contextsKeepFullLocalLayersAndOneOutputRow() throws {
        for (tokens, precision, adaptive) in [(8_192, EngineKVCacheType.f16, false), (32_768, .f16, false),
                                              (32_768, .q8_0, true), (65_536, .q8_0, true)] {
            let (p, draft) = try LlamaBackend.contextParameters(
                muse(), tokens: tokens, useDraft: false, precision: precision, adaptiveText: adaptive)
            #expect(p.swa_full)
            #expect(p.n_ctx == tokens && p.n_seq_max == 1)
            #expect(p.n_batch == 2_048 && p.n_ubatch == 512)
            #expect(p.n_outputs_max == 1 && p.n_outputs_max_per_seq == 1)
            #expect(p.type_k == (precision == .f16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0) && p.type_v == p.type_k)
            #expect(!draft.compact_index)
        }
        for other in [muse(size: 12), muse(architecture: "muse-spark"), muse(hasDraft: true)] {
            #expect(throws: EngineError.self) {
                _ = try LlamaBackend.contextParameters(other, tokens: 8_192, useDraft: false)
            }
        }
        #expect(throws: EngineError.self) {
            _ = try LlamaBackend.contextParameters(muse(), tokens: 8_192, useDraft: true)
        }
        #expect(throws: EngineError.self) {
            _ = try LlamaBackend.contextParameters(muse(), tokens: 1_048_577, useDraft: false)
        }
    }

    // MARK: Prefix reuse

    @Test func eachModelHasItsOwnWindow() {
        #expect(EngineProductSlot.shipping.map(\.slidingWindow) == [1_024, nil, nil, nil, 2_048])
        #expect(LlamaRecurrentCheckpoint.limit(for: muse(), options: .standardApp) == 0)
    }

    /// Full local layers keep every key, so a rewind of any length is exact:
    /// an edited turn, dropped reasoning, or a new chat behind the same
    /// instructions and tools.
    @Test func fullLocalLayersReuseAnySharedPrefix() {
        let held = (0..<9_000).map { Int32($0) }
        for common in [1, 2_047, 2_048, 2_049, 6_000, 8_999, 9_000] {
            var cache = LlamaPromptCache()
            cache.append(held)
            cache.commit()
            var trimmed: Int?
            let reused = cache.begin(prompt: Array(held.prefix(common)) + [-1, -2],
                                     sliding: .init(first: 0, last: 8_999, window: LlamaKVCapacity.museWindow),
                                     trim: { trimmed = $0; return true },
                                     clear: { Issue.record("Cleared a complete cache") })
            #expect(reused == common && cache.tokens.count == common)
            #expect(trimmed == (common == 9_000 ? nil : common))
        }
    }

    /// If local keys are missing, the token after the prefix needs the 2,047
    /// before it. Gemma's window would accept a prefix Muse cannot continue.
    @Test func reuseNeedsMusesOwnWindowOfLocalKeys() {
        func state(_ window: Int) -> LlamaPromptCache.SlidingState {
            .init(first: 1_536, last: 4_095, window: window)
        }
        let muse = state(LlamaKVCapacity.museWindow), gemma = state(LlamaKVCapacity.gemmaWindow)
        for (prefix, permitted) in [(4_096, true), (3_583, true), (3_582, false), (2_559, false), (1, false)] {
            #expect(muse.permits(prefix: prefix, recorded: 4_096) == permitted)
        }
        #expect(gemma.permits(prefix: 2_559, recorded: 4_096))
        // A record and a context that disagree start cold.
        for (first, last) in [(-1, -1), (0, 31), (0, 33), (33, 32)] {
            let stale = LlamaPromptCache.SlidingState(first: first, last: last, window: LlamaKVCapacity.museWindow)
            #expect(!stale.permits(prefix: 33, recorded: 33))
        }
    }

    @Test func onlyAStopOrARefusedCallKeepsThePrefix() {
        let harmless: [any Error] = [CancellationError(), ToolCallParserError.malformed,
                                     ToolCallParserError.unknownTool("x"), ToolCallParserError.oversized]
        let failures: [any Error] = [LlamaBackendError.decodeFailed(-3), LlamaBackendError.memoryUnavailable,
                                     EngineError.modelUnloaded("m")]
        for product in EngineProductSlot.shipping {
            for error in harmless {
                #expect(LlamaModel.keepsDecodedPrefix(after: error, product: product) == (product == .museGlimmer30B))
            }
            for error in failures { #expect(!LlamaModel.keepsDecodedPrefix(after: error, product: product)) }
        }
        #expect(!LlamaModel.keepsDecodedPrefix(after: CancellationError(), product: nil))
    }

    /// Stopping an answer keeps the conversation read so far, and as much of
    /// the answer as was decoded. The interrupted batch goes.
    @Test func aStoppedAnswerKeepsWhatWasDecoded() {
        var cache = LlamaPromptCache()
        var events = [String]()
        let prompt: [Int32] = [1, 2, 3, 4]
        let cold = cache.begin(prompt: prompt, trim: { _ in true }, clear: {})
        #expect(cold == 0)
        cache.append(prompt)
        cache.append([50])
        cache.append([51])
        let kept = cache.commitAfterStop(synchronize: { events.append("drain") },
                                         trim: { events.append("trim \($0)"); return true })
        #expect(kept && cache.isTrusted && events == ["drain", "trim 6"])
        // The next message, with the partial answer replayed or dropped.
        for (next, reused) in [([1, 2, 3, 4, 50, 51, 9], 6), ([1, 2, 3, 4, 9, 9], 4)] as [([Int32], Int)] {
            var following = cache
            let hit = following.begin(prompt: next, sliding: .init(first: 0, last: 5, window: 2_048),
                                      trim: { $0 == reused }, clear: { Issue.record("Cleared a kept prefix") })
            #expect(hit == reused && following.tokens == Array(next.prefix(reused)))
        }
        // Ownership still decides first.
        var other = cache
        var checkpoint: LlamaRecurrentCheckpoint?
        var mtp = 0
        other.useScope(UUID(), checkpoint: &checkpoint, committedMTP: &mtp)
        let foreign = other.begin(prompt: prompt, trim: { _ in true }, clear: {})
        #expect(foreign == 0)
    }

    @Test func aStopThatCannotBeVerifiedStartsCold() {
        var cache = LlamaPromptCache()
        // Stopped before anything ran: a committed prefix is left alone.
        cache.append([1, 2, 3])
        cache.commit()
        let idle = cache.commitAfterStop(synchronize: { Issue.record("Drained an idle context") },
                                         trim: { _ in Issue.record("Trimmed an idle context"); return true })
        #expect(!idle && cache.isTrusted && cache.tokens == [1, 2, 3])
        // The memory does not end where the record does.
        let warm = cache.begin(prompt: [1, 2, 3, 4], trim: { _ in true }, clear: {})
        #expect(warm == 3)
        cache.append([4])
        let mismatched = cache.commitAfterStop(synchronize: {}, trim: { _ in false })
        #expect(!mismatched && !cache.isTrusted)
        let abandoned = cache.abandonIfUntrusted(synchronize: {})
        #expect(abandoned && cache.tokens.isEmpty)
        // Stopped before the first batch of a cold prompt finished.
        let cold = cache.begin(prompt: [1, 2], trim: { _ in true }, clear: {})
        #expect(cold == 0)
        let empty = cache.commitAfterStop(synchronize: { Issue.record("Nothing to drain") }, trim: { _ in true })
        #expect(!empty && !cache.isTrusted)
    }

    // MARK: Reasoning

    private func check(_ effort: QwenReasoningEffort?, _ dialect: ChatDialect, accepts: Bool = true) throws {
        try EngineRequest(messages: [.init(role: .user, content: "Hi")], maximumCompletionTokens: 1,
                          reasoningEffort: effort)
            .validateReasoning(EngineModelTraits(chatDialect: dialect, maxContext: 1_024, acceptsReasoningEffort: accepts))
    }

    private func refusal(_ message: String) -> EngineError {
        .invalidRequest(message: message, param: "reasoning_effort", code: "unsupported_value")
    }

    @Test func museTakesFourEffortsAndNeverOff() throws {
        for effort: QwenReasoningEffort? in [nil, .xhigh, .high, .medium, .low] { try check(effort, .museGlimmer) }
        #expect(throws: refusal("reasoning_effort must be xhigh, high, medium, or low; this model always reasons")) {
            try check(.off, .museGlimmer)
        }
    }

    @Test func otherModelsKeepTheirEffortRules() throws {
        for dialect: ChatDialect in [.chatml, .minicpm, .gemma, .k2Horizon] {
            for effort: QwenReasoningEffort? in [nil, .xhigh, .medium, .low, .off] { try check(effort, dialect) }
            #expect(throws: refusal("reasoning_effort must be xhigh, medium, low, or none")) {
                try check(.high, dialect)
            }
        }
        for dialect: ChatDialect in [.chatml, .museGlimmer] {
            try check(nil, dialect, accepts: false)
            #expect(throws: refusal("reasoning_effort is not supported by this model")) {
                try check(.low, dialect, accepts: false)
            }
        }
    }

    @Test func traitsKeepQwensDeveloperRuleOffMuse() throws {
        for (source, dialect, accepted, qwen) in [
            ("{{ reasoning_effort }}", ChatDialect.museGlimmer, true, false),
            ("{{ reasoning_effort }}", .chatml, true, true),
            ("{{ reasoning_effort }}", .k2Horizon, true, true),
            ("{{ enable_thinking }}", .minicpm, true, false),
            ("{{ messages }}", .chatml, false, false),
        ] {
            let template = try LlamaChatTemplate(source: source, bosToken: nil, eosToken: nil)
            let traits = LlamaModel.reasoningTraits(template, dialect: dialect)
            #expect(traits.accepted == accepted && traits.qwen == qwen, "\(source) \(dialect)")
        }
    }

    /// Muse's template reads only `reasoning_effort` and raises on any level
    /// it does not know, so each effort must arrive under its own name.
    @Test func effortsReachTheTemplateByName() {
        for (effort, name) in [(QwenReasoningEffort.xhigh, "xhigh"), (.high, "high"), (.medium, "medium"), (.low, "low")] {
            let named = LlamaChatTemplate.keywordArguments(
                reasoningEffort: effort, preserveThinking: false,
                readsEnableThinking: false, readsReasoningEffort: true)
            #expect(named.count == 1 && named["reasoning_effort"] as? String == name)
        }
        #expect(LlamaChatTemplate.keywordArguments(reasoningEffort: nil, preserveThinking: false,
                                                   readsEnableThinking: false, readsReasoningEffort: true).isEmpty)
    }

    @Test func directEngineRejectsReservedMuseToolNamesOnlyForMuse() async throws {
        func tool(_ name: String) -> MFTokenizer.FunctionDefinition {
            MFTokenizer.FunctionDefinition(name: name, description: "desc",
                                           parameters: .object(["type": .string("object"),
                                                                "properties": .object([:])]))
        }
        func history(_ name: String) -> [MFTokenizer.Message] {
            [
                .init(role: .user, content: "Hi"),
                .init(role: .assistant, content: nil,
                      toolCalls: [.init(id: "c1", name: name, arguments: .object([:]))]),
                .init(role: .tool, content: "ok", toolCallID: "c1"),
            ]
        }

        let museBackend = FakeEngineBackend(defaultScript: FakeEngineScript(
            traits: EngineModelTraits(chatDialect: .museGlimmer, maxContext: 4_096, acceptsReasoningEffort: true)))
        let museModel = try await museBackend.load(
            FakeEngineBackend.descriptor(id: EngineProductSlot.museGlimmer30B.modelID),
            options: EngineLoadOptions())

        for reserved in ["self", "user", "commentary"] {
            let expectedMessage =
                "tool name '\(reserved)' is reserved for this model's assistant destinations (self, user, commentary)"
            let toolError = EngineError.invalidRequest(
                message: expectedMessage, param: "tools", code: "invalid_tool_name")
            let callError = EngineError.invalidRequest(
                message: expectedMessage, param: "messages", code: "invalid_tool_call")

            await #expect(throws: toolError, "\(reserved) offered") {
                _ = try await museModel.prepare(EngineRequest(
                    messages: [.init(role: .user, content: "Hi")],
                    tools: [tool(reserved)],
                    maximumCompletionTokens: 16))
            }
            await #expect(throws: callError, "\(reserved) history") {
                _ = try await museModel.prepare(EngineRequest(
                    messages: history(reserved),
                    maximumCompletionTokens: 16))
            }
        }

        // Literal `tool`, quoted prose, and history argument values remain allowed on Muse.
        _ = try await museModel.prepare(EngineRequest(
            messages: [
                .init(role: .user, content: "Ask self, user, and commentary"),
                .init(role: .assistant, content: "self user commentary",
                      toolCalls: [.init(id: "c1", name: "tool",
                                        arguments: .object(["self": .string("commentary"), "user": .string("self")]))],
                      reasoningContent: "Consider self, user, commentary"),
                .init(role: .tool, content: "self user commentary", toolCallID: "c1"),
            ],
            tools: [tool("tool")],
            maximumCompletionTokens: 16))

        // Other dialects keep accepting self, user, and commentary.
        for dialect: ChatDialect in [.chatml, .minicpm, .gemma, .k2Horizon] {
            let backend = FakeEngineBackend(defaultScript: FakeEngineScript(
                traits: EngineModelTraits(chatDialect: dialect, maxContext: 4_096)))
            let model = try await backend.load(
                FakeEngineBackend.descriptor(id: "model-\(dialect.rawValue)"),
                options: EngineLoadOptions())
            for reserved in ["self", "user", "commentary"] {
                _ = try await model.prepare(EngineRequest(
                    messages: history(reserved),
                    tools: [tool(reserved)],
                    maximumCompletionTokens: 16))
            }
        }
    }
}
