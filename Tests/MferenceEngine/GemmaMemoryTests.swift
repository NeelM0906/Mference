import Foundation
import LlamaCpp
@testable import Mference
@testable import MferenceEngine
import Testing

struct GemmaMemoryTests {
    private func gemma(size: UInt64 = ProductWeights.gemmaR4.sizeBytes, hasDraft: Bool = false,
                       architecture: String = "gemma4",
                       fileName: String = ProductWeights.gemmaR4.fileName) -> EngineModelDescriptor {
        EngineModelDescriptor(
            id: EngineProductSlot.gemma4_12b.modelID, displayName: "fixture", engine: .llamaCpp,
            format: .gguf(.init(architecture: architecture, contextLength: 262_144,
                                tensorCount: 667, nextNTensorCount: hasDraft ? 1 : 0, embeddingLength: 3840)),
            location: URL(filePath: "/unused").appending(path: fileName), sizeBytes: size,
            contextLength: 262_144, product: .gemma4_12b)
    }

    @Test func residentEstimateIncludesFullGlobalAndBoundedLocalLayers() throws {
        let file = ProductWeights.gemmaR4.sizeBytes
        let slot = EngineProductSlot.gemma4_12b
        for (tokens, mib) in [(1, 84), (256, 84), (257, 168), (1_536, 504),
                              (4_096, 544), (8_192, 608), (32_768, 992), (65_536, 1_504)] {
            let resident = try #require(slot.estimatedResidentBytes(
                installBytes: file, contextTokens: tokens))
            #expect(resident == file + (UInt64(1_536 + mib) << 20))
            #expect(resident > 8 << 30)
        }
        #expect(slot.estimatedResidentBytes(installBytes: file + 1) == nil)
        for invalid in [Int.min, -1, 0, Int.max] {
            #expect(slot.estimatedResidentBytes(installBytes: file,
                                                 contextTokens: invalid) == nil)
        }
    }

    @Test func otherResidentEstimatesRequireThePinnedInstall() throws {
        let mini = ProductWeights.miniCPM15.sizeBytes
        let main = ProductWeights.swiftQwen4.sizeBytes
        let both = main + ProductWeights.swiftQwen4Table.sizeBytes
        #expect(EngineProductSlot.minicpm5_15b.estimatedResidentBytes(
            installBytes: mini) == mini + (2_432 << 20))
        #expect(EngineProductSlot.swiftQwen4.estimatedResidentBytes(
            installBytes: both) == main + (3_440 << 20))
        #expect(EngineProductSlot.swiftQwen4.estimatedResidentBytes(
            installBytes: main) == nil)
    }

    @Test func standardTextKeepsGemmaKVInFP16AndHonorsExplicitCaps() throws {
        let model = gemma()
        let options = LlamaKVCapacity.resolved(model, options: .standardApp, physical: 16 << 30)
        let capacity = try #require(LlamaKVCapacity.automatic(model, options: options))
        #expect(options.kvCacheType == .f16)
        #expect(capacity.precision == .f16)
        #expect(capacity.stateBytes(257) == 168 << 20)
        #expect(capacity.stateBytes(8_192) == 608 << 20)
        #expect(capacity.stateBytes(32_768) == 992 << 20)
        #expect(capacity.stateBytes(65_536) == 1_504 << 20)
        #expect(capacity.ceiling(physical: 16 << 30) == 65_536)
        #expect(model.textContextCeiling(options: .standardApp, physicalMemory: 8 << 30) == nil)
        var limited = options
        limited.ggufMaxContext = 8_192
        #expect(model.resolvedContext(options: limited) == 8_192)
        #expect(LlamaKVCapacity.automatic(model, options: limited) == nil)
        for other in [gemma(size: 1), gemma(hasDraft: true), gemma(architecture: "other")] {
            #expect(LlamaKVCapacity.automatic(other, options: options) == nil)
        }
    }

    @Test func compactGemmaParametersMatchTheMemoryPlanOnFixedAndGrowingContexts() throws {
        for tokens in [4_097, 8_192, 32_768, 65_536] {
            let (p, draft) = try LlamaBackend.contextParameters(
                gemma(), tokens: tokens, useDraft: false, adaptiveText: tokens > 32_768)
            #expect(p.n_ctx == tokens)
            #expect(p.n_ubatch == 512)
            #expect(p.n_seq_max == 1)
            #expect(p.n_outputs_max == 1)
            #expect(p.n_outputs_max_per_seq == 1)
            #expect(!p.swa_full)
            #expect(p.type_k == GGML_TYPE_F16 && p.type_v == GGML_TYPE_F16)
            #expect(!draft.compact_index)
        }
        #expect(throws: EngineError.self) {
            _ = try LlamaBackend.contextParameters(gemma(size: 12), tokens: 8_192, useDraft: false)
        }
        #expect(throws: EngineError.self) {
            _ = try LlamaBackend.contextParameters(gemma(), tokens: 0, useDraft: false)
        }
        #expect(throws: EngineError.self) {
            _ = try LlamaBackend.contextParameters(gemma(), tokens: 262_145, useDraft: false)
        }
    }

    private func budget(gib: UInt64, availableMiB: UInt64, metalMiB: UInt64 = 8_192) -> LiveMemoryBudget {
        LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: gib << 30, free: (4 << 30) + (availableMiB << 20),
                               inactive: 0, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: (metalMiB + 512) << 20, gpuCurrentAllocated: 0)
        })
    }

    /// Synthetic token IDs stand for a synchronized prefix only. No context,
    /// tokenizer or model is loaded. Ownership must be checked by the host.
    @Test func anUncommittedAttachmentCannotAppearAsAnOrdinaryHit() {
        let width = LlamaBackend.physicalBatch
        let ids = (0..<width).map { Int32($0) }
        let actual = ids + [71, 72]
        var staged = LlamaPromptCache()
        let cold = staged.begin(prompt: ids, sliding: .init(first: -1, last: -1, window: LlamaKVCapacity.gemmaWindow),
                                trim: { _ in false }, clear: {})
        #expect(cold == 0 && !staged.isTrusted)
        staged.append(ids)
        #expect(!staged.isTrusted)
        let state = LlamaPromptCache.SlidingState(first: 0, last: width - 1, window: LlamaKVCapacity.gemmaWindow)
        var unrelated = staged
        var cleared = false
        let miss = unrelated.begin(prompt: actual, sliding: state,
                                   trim: { _ in true }, clear: { cleared = true })
        #expect(miss == 0 && cleared && unrelated.tokens.isEmpty)
        var cancelled = staged
        var drains = 0
        let abandoned = cancelled.abandonIfUntrusted { drains += 1 }
        #expect(abandoned && drains == 1 && cancelled.tokens.isEmpty)
        // Only the matching admitted Send could perform this transition.
        // The cache alone has no concept of a draft or its permissions.
        #expect(actual.starts(with: staged.tokens))
        staged.commit()
        let hit = staged.begin(prompt: actual, sliding: state, trim: { _ in false }, clear: {})
        #expect(hit == width && !staged.isTrusted)
        #expect(hit < LlamaBackend.logicalBatch)
        #expect(EnginePrefixFile.boundary(LlamaBackend.logicalBatch + 1) == LlamaBackend.logicalBatch)
    }

    /// This isolates the additional context charge. A resident model and
    /// sufficient headroom for its mapped weights still need a separate check.
    @Test func aBackgroundContextMayNotRelyOnReclaimingFilePages() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 16 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        let bytes = layout.stateBytes(12_288) + (1_024 << 20)
        #expect(bytes == 1_696 << 20)
        let tight = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 16 << 30, free: (4 << 30) + (1_695 << 20),
                               inactive: 1_024 << 20, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: 8 << 30, gpuCurrentAllocated: 0)
        })
        #expect(tight.grantableBytes(basis: .includingFileCache, gpuResident: true) >= bytes)
        #expect(tight.reserve(bytes, for: .prefixCache, basis: .excludingFileCache, gpuResident: true) == nil)
        let narrow = budget(gib: 16, availableMiB: 1_696, metalMiB: 1_695)
        #expect(narrow.reserve(bytes, for: .prefixCache, basis: .excludingFileCache, gpuResident: true) == nil)
        let exact = budget(gib: 16, availableMiB: 1_696, metalMiB: 1_696)
        let hold = try #require(exact.reserve(bytes, for: .prefixCache, basis: .excludingFileCache, gpuResident: true))
        #expect(exact.grantableBytes(basis: .excludingFileCache, gpuResident: true) == 0)
        hold.release()
        exact.deliverPressure(.warning)
        #expect(exact.reserve(bytes, for: .prefixCache, basis: .excludingFileCache, gpuResident: true) == nil)
    }

    @Test func smallerAllocationsAccountForLocalLayersAndRejectPressure() throws {
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: .init(growTextContext: true)))
        let ordinary = budget(gib: 16, availableMiB: 1_632)
        let reserved = try #require(layout.reserve(65_536, minimum: 4_096, budget: ordinary,
                                                   normalPressure: { true }))
        #expect(reserved.positions == 8_192)
        #expect(reserved.reservation.bytes == 1_632 << 20)
        #expect(layout.reserve(4_096, budget: ordinary, normalPressure: { true }) == nil)
        reserved.reservation.release()
        #expect(layout.reserve(8_193, budget: ordinary, normalPressure: { true }) == nil)
        #expect(layout.reserve(8_192, budget: ordinary, normalPressure: { false }) == nil)
        #expect(layout.reserve(8_192, budget: budget(gib: 16, availableMiB: 4_096, metalMiB: 1_631),
                               normalPressure: { true }) == nil)
        #expect(layout.reserve(4_096, cold: true, budget: budget(gib: 8, availableMiB: 4_096),
                               normalPressure: { true }) == nil)
        ordinary.deliverPressure(.warning)
        #expect(layout.reserve(4_096, cold: true, budget: ordinary, normalPressure: { true }) == nil)
    }

    @Test func coldGemmaStartsWithACompactWindowAndCannotBypassPressure() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 16 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        for gib: UInt64 in [16, 32, 64] {
            let host = budget(gib: gib, availableMiB: 9_216)
            let small = try #require(layout.reserveGemmaStart(prompt: 800, completion: 4_096,
                                                              budget: host, normalPressure: { true }))
            #expect(small.positions == (gib >= 32 ? 12_288 : 8_192))
            #expect(small.reservation.bytes == (gib >= 32 ? 1_696 : 1_632) << 20)
            small.reservation.release()
            let large = try #require(layout.reserveGemmaStart(prompt: 17_000, completion: 4_096,
                                                              budget: host, normalPressure: { true }))
            #expect(large.positions == 24_576)
            large.reservation.release()
            #expect(layout.reserveGemmaStart(prompt: 65_536, completion: 1, budget: host,
                                             normalPressure: { true }) == nil)
            #expect(layout.reserveGemmaStart(prompt: 10, completion: 10, budget: host,
                                             normalPressure: { false }) == nil)
            host.deliverPressure(.critical)
            #expect(layout.reserveGemmaStart(prompt: 10, completion: 10, budget: host,
                                             normalPressure: { true }) == nil)
        }
        let constrained = budget(gib: 16, availableMiB: 4_096, metalMiB: 1_599)
        let narrow = try #require(layout.reserveGemmaStart(prompt: 200, completion: 512,
                                                          budget: constrained, normalPressure: { true }))
        #expect(narrow.positions == 4_096)
        narrow.reservation.release()
        #expect(layout.reserveGemmaStart(prompt: 4_096, completion: 512, budget: constrained,
                                         normalPressure: { true }) == nil)
    }

    @Test func coldGemmaCanUseTheBoundedMappedFileAllowanceForBothCapModes() throws {
        // Regression: compact R4 at 8K requests 1,632 MiB. This exceeds the
        // old 1,600 MiB cutoff even when the machine has ample file cache.
        func host(gib: UInt64 = 32, external: UInt64 = 6, metal: UInt64 = 25) -> LiveMemoryBudget {
            LiveMemoryBudget(snapshot: {
                LiveMemorySnapshot(physical: gib << 30, free: 128 << 20, inactive: 6 << 30,
                                   purgeable: 0, speculative: 0, active: 8 << 30, external: external << 30,
                                   wired: 1 << 30, compressed: 512 << 20,
                                   gpuRecommendedMaxWorkingSet: metal << 30, gpuCurrentAllocated: 8 << 30)
            })
        }
        let ordinary = host()
        #expect(ordinary.grantableBytes(basis: .includingFileCache) == 0)
        let layout = try #require(LlamaKVCapacity(gemma(), options: .init(ggufMaxContext: 8_192)))
        let adaptive = try #require(LlamaKVCapacity.automatic(gemma(),
            options: LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)))
        #expect(ordinary.reserveInitialContext(1_632 << 20, baseline: 2_016 << 20, mappedGGUF: true) == nil)
        let fixed = try #require(layout.reserve(8_192, cold: true, budget: ordinary, normalPressure: { true }))
        #expect(fixed.positions == 8_192)
        #expect(fixed.reservation.bytes == 1_632 << 20)
        #expect(adaptive.reserveGemmaStart(prompt: 25, completion: 4_096, budget: ordinary,
                                            normalPressure: { true }) == nil)
        fixed.reservation.release()
        let start = try #require(adaptive.reserveGemmaStart(prompt: 25, completion: 4_096, budget: ordinary,
                                                           normalPressure: { true }))
        #expect(start.positions == 12_288)
        #expect(start.reservation.bytes == 1_696 << 20)
        start.reservation.release()
        let followup = try #require(adaptive.reserveGemmaStart(prompt: 3_489, completion: 4_096, budget: ordinary,
                                                              normalPressure: { true }))
        #expect(followup.positions == 12_288)
        followup.reservation.release()
        #expect(layout.reserve(32_768, cold: true, budget: ordinary, normalPressure: { true }) != nil)
        #expect(layout.reserve(36_864, cold: true, budget: ordinary, normalPressure: { true }) == nil)
        #expect(layout.reserve(8_192, budget: ordinary, normalPressure: { true }) == nil)
        for constrained in [host(gib: 16), host(external: 2), host(metal: 9)] {
            #expect(layout.reserve(8_192, cold: true, budget: constrained, normalPressure: { true }) == nil)
        }
        ordinary.deliverPressure(.warning)
        #expect(layout.reserve(8_192, cold: true, budget: ordinary, normalPressure: { true }) == nil)
    }

    @Test func tinyFirstTurnDoesNotBlockTheNextAttachmentUnderMappedMemory() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        // A 25-token warm-up followed by 4,821 tokens including the CSV
        // and tools plus a 4,096-token reply. Reproduce the live refusal.
        let host = liveGemmaHost(external: 4_998_709_248, wired: 12_525_371_392,
                                 compressed: 6_530_564_096, allocated: 8_312_864_768)
        #expect(layout.reserve(16_384, minimum: 8_917, replacing: 4_096, budget: host,
                               normalPressure: { true }) == nil)
        let start = try #require(layout.reserveGemmaStart(prompt: 25, completion: 6,
                                                         budget: host, normalPressure: { true }))
        #expect(start.positions == 12_288)
        #expect(start.reservation.bytes == 1_696 << 20)
        #expect(layout.growth(prompt: 4_821, completion: 4_096, current: start.positions,
                              ceiling: 65_536) == nil)
        start.reservation.release()
        #expect(host.reservedBytes(for: .prefixCache) == 0)
        // Tight Metal headroom must admit the smaller windows without
        // dropping the prompt, lowering precision or bypassing the governor.
        for (space, target) in [(1_695, 8_192), (1_631, 4_096)] {
            let limited = liveGemmaHost(metal: 8_321_384_448 + UInt64(space + 512) * 1_048_576)
            let fallback = try #require(layout.reserveGemmaStart(prompt: 25, completion: 6,
                                                                 budget: limited, normalPressure: { true }))
            #expect(fallback.positions == target)
            fallback.reservation.release()
        }
        let tight = liveGemmaHost(metal: 8_321_384_448 + (2_143 << 20))
        #expect(layout.reserveGemmaStart(prompt: 25, completion: 4_096,
                                         budget: tight, normalPressure: { true }) == nil)
        #expect(layout.reserveGemmaStart(prompt: 25, completion: 6,
                                         budget: host, normalPressure: { false }) == nil)
    }

    @Test func gemmaHeadroomAvoidsReplayingADocumentForASmallFollowup() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        let host = budget(gib: 32, availableMiB: 9_216)
        let start = try #require(layout.reserveGemmaStart(prompt: 3_489, completion: 4_096,
                                                          budget: host, normalPressure: { true }))
        #expect(start.positions == 12_288)
        #expect(start.reservation.bytes == 1_696 << 20)
        #expect(layout.stateBytes(start.positions) - layout.stateBytes(8_192) == 64 << 20)
        start.reservation.release()
        // A resize discards the live prefix. This follow-up would previously
        // have needed a new context even with every prefix token still valid.
        #expect(layout.growth(prompt: 4_097, completion: 4_096, current: 8_192, ceiling: 65_536) == 16_384)
        #expect(layout.growth(prompt: 4_097, completion: 4_096, current: start.positions, ceiling: 65_536) == nil)
        for (prompt, target) in [(3_072, 12_288), (3_073, 12_288), (4_096, 12_288), (4_097, 12_288),
                                 (7_168, 12_288), (7_169, 16_384), (61_440, 65_536), (65_535, 65_536)] {
            let held = try #require(layout.reserveGemmaStart(prompt: prompt, completion: 4_096,
                                                             budget: host, normalPressure: { true }))
            #expect(held.positions == target)
            held.reservation.release()
        }
        let tight = budget(gib: 16, availableMiB: 1_632, metalMiB: 1_632)
        let original = try #require(layout.reserveGemmaStart(prompt: 3_489, completion: 4_096,
                                                             budget: tight, normalPressure: { true }))
        #expect(original.positions == 8_192)
        original.reservation.release()
        var fixed = options
        fixed.ggufMaxContext = 8_192
        #expect(LlamaKVCapacity.automatic(gemma(), options: fixed) == nil)
        #expect(gemma().resolvedContext(options: fixed) == 8_192)
    }

    // M1 Max at the eeb80ca6 mixed-image refusal. Reconstruct the unlogged
    // inactive and purgeable components to match the observed lower bounds.
    private func liveGemmaHost(gib: UInt64 = 32, external: UInt64 = 6_948_814_848,
                               wired: UInt64 = 11_968_610_304, compressed: UInt64 = 3_422_732_288,
                               metal: UInt64? = 26_800_603_136, allocated: UInt64? = 8_321_384_448,
                               pressure: MemoryPressureLevel = .normal) -> LiveMemoryBudget {
        LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: gib << 30, free: 71_696_384, inactive: 8 << 30,
                               purgeable: 232_685_568, speculative: 0, active: 9_011_347_456,
                               external: external, wired: wired, compressed: compressed, swapUsed: 924_581_888,
                               gpuRecommendedMaxWorkingSet: metal, gpuCurrentAllocated: allocated, pressure: pressure)
        })
    }

    @Test func recordedNormalPressureImageResizeCanHoldBothGemmaContexts() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let pin = ProductWeights.gemmaR4Vision
        let pair = gemma().pairing(.init(location: URL(filePath: "/unused").appending(path: pin.fileName),
                                          sizeBytes: pin.sizeBytes))
        let layout = try #require(LlamaKVCapacity.automatic(pair, options: options))
        let host = liveGemmaHost()
        let report = host.capacityReport(basis: .includingFileCache)
        #expect(report.ram == 0)
        #expect(report.metal == 17_942_347_776)
        #expect(report.snapshot.availableIncludingFileCache == 304_381_952)
        #expect(report.snapshot.inactiveFileBackedLowerBound == 0)
        var replacements = [Int]()
        for current in [4_096, 8_192] {
            try layout.growGemmaMedia(prompt: 8_800, completion: 48, current: current,
                                      budget: host, normalPressure: { true }) { next in
                replacements.append(next)
                #expect(host.reservedBytes(for: .prefixCache) == 1_696 << 20)
                #expect(host.capacityReport(basis: .includingFileCache).pending == 1_696 << 20)
            }
            #expect(host.reservedBytes(for: .prefixCache) == 0)
        }
        #expect(replacements == [12_288, 12_288])
    }

    @Test func mappedGemmaGrowthTakesTheSmallestSufficientWindowAndDebitsEveryByte() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        let host = liveGemmaHost()
        let next = try #require(layout.growth(prompt: 4_097, completion: 4_096, current: 8_192, ceiling: 65_536))
        #expect(next == 16_384)
        func resize() -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
            layout.reserve(next, minimum: 8_193, replacing: 8_192, budget: host, normalPressure: { true })
        }
        let accepted = try #require(resize())
        #expect(accepted.positions == 12_288)
        #expect(accepted.reservation.bytes == 1_696 << 20)
        let report = host.capacityReport(basis: .includingFileCache)
        #expect(report.pending == 1_696 << 20)
        #expect(report.metal == 17_942_347_776 - (1_696 << 20))
        #expect(resize() == nil)
        #expect(host.reserveInitialContext(1_632 << 20, baseline: 2_016 << 20,
                                           mappedGGUF: true, mappedLimit: 2_016 << 20) == nil)
        accepted.reservation.release()
        #expect(host.reservedBytes(for: .prefixCache) == 0)
        #expect(layout.reserve(32_768, replacing: 16_384, budget: host, normalPressure: { true }) != nil)
        #expect(layout.reserve(36_864, replacing: 32_768, budget: host, normalPressure: { true }) == nil)
        #expect(layout.reserve(12_288, budget: host, normalPressure: { true }) == nil)
        #expect(layout.reserve(12_288, replacing: 12_288, budget: host, normalPressure: { true }) == nil)
        // A large strict grant continues to permit windows beyond the substitution cap.
        let ample = budget(gib: 32, availableMiB: 8_192)
        #expect(layout.reserve(65_536, replacing: 32_768, budget: ample, normalPressure: { true }) != nil)
    }

    @Test func liveReplacementRequiresCurrentPressureFullMetalAndIdentifiableGemma() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        let metal = UInt64(8_321_384_448) + (2_208 << 20)
        for host in [
            liveGemmaHost(gib: 16), liveGemmaHost(gib: 24), liveGemmaHost(external: 5 << 30),
            liveGemmaHost(wired: 25 << 30), liveGemmaHost(compressed: 16 << 30),
            liveGemmaHost(metal: nil), liveGemmaHost(allocated: nil), liveGemmaHost(allocated: 607 << 20),
            liveGemmaHost(metal: metal - 1), liveGemmaHost(pressure: .warning)
        ] {
            #expect(layout.reserve(12_288, replacing: 8_192, budget: host, normalPressure: { true }) == nil)
            #expect(host.reservedBytes(for: .prefixCache) == 0)
        }
        let host = liveGemmaHost(metal: metal)
        var readings = 0
        #expect(layout.reserve(12_288, replacing: 8_192, budget: host, normalPressure: {
            readings += 1
            return readings == 1
        }) == nil)
        #expect(readings == 2)
        #expect(layout.reserve(12_288, replacing: 8_192, budget: host, normalPressure: { true }) != nil)
        let renamed = try #require(LlamaKVCapacity.automatic(gemma(fileName: "other.gguf"), options: options))
        let wrongPair = gemma().pairing(.init(location: URL(filePath: "/unused/mmproj.gguf"),
                                              sizeBytes: ProductWeights.gemmaR4Vision.sizeBytes))
        let incompatible = try #require(LlamaKVCapacity.automatic(wrongPair, options: options))
        let override = try #require(LlamaKVCapacity.automatic(gemma(), options: .init(growTextContext: true)))
        let otherPrecision = try #require(LlamaKVCapacity.automatic(gemma(), options: .standardApp))
        let fixed = try #require(LlamaKVCapacity(gemma(), options: .init(ggufMaxContext: 8_192)))
        for prohibited in [renamed, incompatible, override, otherPrecision, fixed] {
            #expect(prohibited.reserve(12_288, replacing: 8_192, budget: host, normalPressure: { true }) == nil)
        }
        host.deliverPressure(.critical)
        #expect(layout.reserve(12_288, replacing: 8_192, budget: host, normalPressure: { true }) == nil)
    }

    @Test func gemmaOverflowDistinguishesCapacityFromAConfiguredLimit() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        let fixed = try #require(LlamaKVCapacity(gemma(), options: .init(ggufMaxContext: 8_192)))
        for media in [true, false] {
            #expect(layout.overflowMessage(prompt: 8_800, media: media, ceiling: 65_536)
                == LlamaBackendError.memoryUnavailable.description)
            #expect(fixed.overflowMessage(prompt: 8_800, media: media, ceiling: 8_192)
                == "effective prompt exceeds the configured context")
        }
        #expect(layout.overflowMessage(prompt: 32_768, media: true, ceiling: 65_536)
            == "effective prompt exceeds the configured context")
        #expect(layout.overflowMessage(prompt: 65_536, media: false, ceiling: 65_536)
            == "effective prompt exceeds the configured context")
    }

    @Test func mixedGemmaTurnsGrowFromTheMeasuredTokenCountWithinTheMediaCap() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        let host = budget(gib: 32, availableMiB: 4_096)
        let media = LlamaMediaLayout(segments: [
            .text(Array(repeating: 42, count: 7_800)), .media(tokens: 512, positions: 32, hash: "0011")
        ])
        // Token cells, including placeholders, determine whether the prompt
        // fits. Rotary coordinates can advance less than the image token count.
        #expect(media.totalPositions < 8_192)
        #expect(media.promptTokens.count == 8_312)
        var installed: [Int] = []
        for (prompt, completion, current) in [
            (512, 4_096, 8_192), (4_096, 4_096, 8_192),
            (media.promptTokens.count, 48, 8_192), (6_145, 4_096, 8_192),
            (12_290, 16, 12_288), (30_000, 4_096, 16_384), (8_312, Int.max, 8_192),
            (32_768, 1, 8_192), (40_000, 256, 32_768), (32_000, Int.max, 65_536)
        ] {
            try layout.growGemmaMedia(prompt: prompt, completion: completion, current: current,
                                      budget: host, normalPressure: { true }) { next in
                #expect(host.reservedBytes(for: .prefixCache) == layout.stateBytes(next) + (1_024 << 20))
                installed.append(next)
            }
            #expect(host.reservedBytes(for: .prefixCache) == 0)
        }
        #expect(installed == [12_288, 12_288, 16_384, 32_768, 32_768])
        let fixed = try #require(LlamaKVCapacity(gemma(), options: .init(ggufMaxContext: 8_192)))
        try fixed.growGemmaMedia(prompt: 8_312, completion: 48, current: 8_192, budget: host,
                                  normalPressure: { true }) { _ in Issue.record("Fixed context was resized") }
    }

    @Test func mixedGemmaGrowthKeepsTheOldWindowOnDeclineOrFailureAndPropagatesCancellation() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        let host = budget(gib: 32, availableMiB: 1_696, metalMiB: 1_696)
        func grow(_ normal: Bool = true, install: (Int) throws -> Void) throws {
            try layout.growGemmaMedia(prompt: 8_312, completion: 48, current: 8_192, budget: host,
                                      normalPressure: { normal }, install: install)
        }
        let competing = try #require(host.reserve(1, for: .prefixCache, basis: .includingFileCache))
        try grow { _ in Issue.record("A live resize cannot use the cold file allowance") }
        competing.release()
        let constrained = budget(gib: 32, availableMiB: 4_096, metalMiB: 1_695)
        try layout.growGemmaMedia(prompt: 8_312, completion: 48, current: 8_192, budget: constrained,
                                  normalPressure: { true }) { _ in Issue.record("Resized without Metal room") }
        try grow(false) { _ in Issue.record("Resized under system pressure") }
        var attempts = 0
        try grow { _ in
            attempts += 1
            throw LlamaBackendError.contextCreationFailed("fixture")
        }
        #expect(attempts == 1)
        #expect(host.reservedBytes(for: .prefixCache) == 0)
        #expect(throws: CancellationError.self) { try grow { _ in throw CancellationError() } }
        #expect(host.reservedBytes(for: .prefixCache) == 0)
        host.deliverPressure(.warning)
        try grow { _ in Issue.record("Resized under budget pressure") }
    }

    @Test func firstImageRechecksPressureAndFreeMetalAfterTextContextAdmission() throws {
        let bytes = ProductWeights.gemmaR4Vision.sizeBytes
        func canLoad(_ host: LiveMemoryBudget, normal: Bool = true) -> Bool {
            LlamaKVCapacity.canLoadGemmaProjector(sizeBytes: bytes, budget: host, normalPressure: { normal })
        }
        let host = budget(gib: 32, availableMiB: 4_096, metalMiB: 117)
        #expect(canLoad(host))
        #expect(!canLoad(host, normal: false))
        // 117 MiB available after the 512 MiB margin. A concurrent 1 MiB
        // allocation leaves less than the R4 projector's 122,031,040 bytes.
        let pending = try #require(host.reserve(1 << 20, for: .prefixCache, basis: .includingFileCache, gpuResident: true))
        #expect(!canLoad(host))
        pending.release()
        #expect(canLoad(host))
        host.deliverPressure(.warning)
        #expect(!canLoad(host))
        let noDevice = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: 20 << 30, inactive: 0, purgeable: 0, speculative: 0)
        })
        #expect(!canLoad(noDevice))
    }

    @Test func firstImageReservesBeforeMediaTokenization() throws {
        let options = LlamaKVCapacity.resolved(gemma(), options: .standardApp, physical: 16 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(gemma(), options: options))
        for (capacity, positions) in [(2_016, 32_768), (1_632, 8_192)] {
            let host = budget(gib: 16, availableMiB: UInt64(capacity), metalMiB: UInt64(capacity))
            let held = try #require(layout.reserveGemmaStart(prompt: 0, completion: 0,
                                                             budget: host, normalPressure: { true }))
            #expect(held.positions == positions)
            #expect(held.reservation.bytes == UInt64(capacity) << 20)
            held.reservation.release()
        }
        let tooSmall = budget(gib: 16, availableMiB: 9_216, metalMiB: 1_631)
        #expect(layout.reserveGemmaStart(prompt: 0, completion: 0, budget: tooSmall, normalPressure: { true }) == nil)
    }

    @Test(arguments: [0, 6])
    func swiftQwenUsesTheSplitCheckpointAndAutomaticDraftPolicy(_ nextNTensors: Int) throws {
        let slot = EngineProductSlot.swiftQwen4
        let model = EngineModelDescriptor(
            id: slot.modelID, displayName: "fixture", engine: .llamaCpp,
            format: .gguf(.init(architecture: "qwen4exp", contextLength: 1_048_576,
                                tensorCount: 911, nextNTensorCount: nextNTensors)),
            location: URL(filePath: "/unused"), sizeBytes: ProductWeights.swiftQwen4.sizeBytes
                + ProductWeights.swiftQwen4Table.sizeBytes, contextLength: 1_048_576, product: slot)
        let options = LlamaKVCapacity.resolved(model, options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(model, options: options))
        #expect(options.draftDecoding == .off)
        #expect(layout.visits == 10)
        #expect(layout.compact)
        #expect(layout.stateBytes(65_536) == 776_601_600)
        #expect(layout.fixed == ProductWeights.swiftQwen4.sizeBytes + (2_560 << 20))
        #expect(model.textContextCeiling(options: .standardApp, physicalMemory: 32 << 30) == 65_536)
        #expect(model.textContextCeiling(options: .standardApp, physicalMemory: 24 << 30) == nil)
        let (target, mtp) = try LlamaBackend.contextParameters(
            model, tokens: 65_536, useDraft: false, precision: .q8_0, adaptiveText: true)
        #expect(target.n_outputs_max == 1)
        #expect(target.n_ubatch == 512)
        #expect(mtp.compact_index)
        let larger = LlamaKVCapacity.resolved(model, options: .standardApp, physical: 48 << 30)
        let largerLayout = try #require(LlamaKVCapacity.automatic(model, options: larger))
        #expect(largerLayout.visits == (nextNTensors > 0 ? 11 : 10))
        #expect(largerLayout.fixed == layout.fixed)
    }

    @Test func appendAndSmallEditsOnlyReuseWhenAllLocalKeysArePresent() {
        // After rolling a 1536-cell cache, 2560...4095 remain. To evaluate
        // token 3583, Gemma needs positions 2560...3582 and the token itself.
        for (common, expected) in [(4_096, 4_096), (4_095, 4_095), (3_583, 3_583), (3_582, 0), (1, 0)] {
            var cache = LlamaPromptCache()
            cache.append(Array(repeating: 1, count: 4_096))
            cache.commit()
            var trimmed: Int?
            var clears = 0
            let reuse = cache.begin(prompt: Array(repeating: 1, count: common) + [2],
                                    sliding: .init(first: 2_560, last: 4_095, window: LlamaKVCapacity.gemmaWindow),
                                    trim: { trimmed = $0; return true }, clear: { clears += 1 })
            #expect(reuse == expected)
            #expect(cache.tokens.count == expected)
            #expect(clears == (expected == 0 ? 1 : 0))
            #expect(trimmed == (expected > 0 && expected < 4_096 ? expected : nil))
            #expect(!cache.isTrusted)
        }
    }

    @Test func staleSlidingStateForcesColdReplayEvenOnPureAppend() {
        for (first, last) in [(-1, -1), (0, 31), (0, 33), (1, 32), (33, 32)] {
            var cache = LlamaPromptCache()
            cache.append(Array(repeating: 7, count: 33))
            cache.commit()
            var cleared = false
            let reuse = cache.begin(prompt: Array(repeating: 7, count: 34),
                                    sliding: .init(first: first, last: last, window: LlamaKVCapacity.gemmaWindow),
                                    trim: { _ in true }, clear: { cleared = true })
            #expect(cleared && cache.tokens.isEmpty && !cache.isTrusted)
            #expect(reuse == 0)
        }
    }

    @Test func cancellationCannotAuthorizeReuseWithMatchingSlidingState() {
        var cache = LlamaPromptCache()
        cache.append([1, 2, 3])
        cache.commit()
        let reused = cache.begin(prompt: [1, 2, 3, 4], sliding: .init(first: 0, last: 2, window: LlamaKVCapacity.gemmaWindow),
                                 trim: { _ in true }, clear: {})
        #expect(reused == 3)
        cache.append([4])
        // A generation aborted before commit().
        var cleared = false
        let retry = cache.begin(prompt: [1, 2, 3, 4, 5], sliding: .init(first: 0, last: 3, window: LlamaKVCapacity.gemmaWindow),
                                trim: { _ in true }, clear: { cleared = true })
        #expect(retry == 0)
        #expect(cleared && cache.tokens.isEmpty)
    }
}
