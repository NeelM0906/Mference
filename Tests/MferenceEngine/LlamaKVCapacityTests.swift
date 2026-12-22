import Foundation
import LlamaCpp
@testable import Mference
@testable import MferenceEngine
import Testing

@Suite("Adaptive GGUF context")
struct LlamaKVCapacityTests {
    @Test func miniPreservesSmallReferenceBatchesAfterWidePrefill() {
        // Each count is the remaining span from the live prefix to the
        // next boundary, e.g. 4096..<5121 for a restored document.
        for width in [512, 1_024, 2_048] {
            var mismatches = [Int]()
            for count in 1...LlamaBackend.logicalBatch {
                let first = LlamaBackend.miniPrefillCount(count, width: width)
                let tail = count % 512
                let split = (1...31).contains(tail) && count % width > tail
                let expected = split ? count - tail : count
                if first != expected || (split && LlamaBackend.miniPrefillCount(tail, width: width) != tail) {
                    mismatches.append(count)
                }
            }
            #expect(mismatches.isEmpty)
        }
    }

    @Test func miniAppPreservesTheFirstAdmittedWindowAndRollsBackUnderPressure() throws {
        let mini = model(.minicpm5_15b)
        let plan = try #require(LlamaKVCapacity.automatic(mini, options: .standardApp))
        let full = budget(32, free: 8, metal: 24)
        let ceiling = plan.ceiling(physical: 32 << 30)
        #expect(ceiling == 65_536)
        let start = try #require(plan.reserve(ceiling, minimum: 32_769, cold: true,
                                              budget: full, normalPressure: { true }))
        #expect(start.positions == ceiling)
        #expect(start.reservation.bytes == 1_976 << 20)
        #expect(plan.growth(prompt: 32_769, completion: 4_096, current: start.positions, ceiling: ceiling) == nil)
        start.reservation.release()
        #expect(full.reservedBytes(for: .prefixCache) == 0)

        // The mapped cold allowance can fund a 32K fallback, never the 64K plan
        // or a simultaneous replacement on this constrained snapshot.
        let tight = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: 96 << 20, inactive: 0, purgeable: 0, speculative: 0,
                               active: 7 << 30, external: 6 << 30, wired: 12 << 30, compressed: 3 << 30,
                               gpuRecommendedMaxWorkingSet: 24 << 30, gpuCurrentAllocated: 12 << 30)
        })
        #expect(plan.reserve(ceiling, minimum: 32_769, cold: true, budget: tight, normalPressure: { true }) == nil)
        let initial = try #require(LlamaKVCapacity.reserveBaseline(
            mini, positions: 32_768, prompt: 512, completion: 4_096, precision: .q8_0, useDraft: false,
            budget: tight, normalPressure: { true }))
        #expect(initial.positions == 32_768)
        #expect(initial.reservation.bytes == 1_500 << 20)
        initial.reservation.release()
        #expect(plan.reserve(ceiling, replacing: initial.positions, budget: tight, normalPressure: { true }) == nil)
        #expect(tight.reservedBytes(for: .prefixCache) == 0)
    }

    @Test func miniAppBatchPreservesPrecisionAndHardwareGuards() {
        func batch(_ context: Int, ram: UInt64 = 32, metal: UInt64 = 20, adaptive: Bool = true,
                   precision: EngineKVCacheType = .q8_0) -> Int {
            LlamaBackend.miniBatch(physicalMemory: ram << 30, workingSet: metal << 30,
                                   context: context, adaptiveText: adaptive, precision: precision)
        }
        #expect(batch(32_768) == 2_048)
        #expect(batch(32_769) == 1_024)
        #expect(batch(45_056) == 1_024)
        #expect(batch(65_536) == 1_024)
        #expect(batch(65_537) == 512)
        #expect(batch(65_536, ram: 24) == 512)
        #expect(batch(65_536, metal: 19) == 512)
        #expect(batch(65_536, adaptive: false) == 512)
        #expect(batch(65_536, precision: .f16) == 512)
        #expect(batch(65_536, precision: .q4_0) == 512)
    }

    private func shortMini(_ positions: Int = 32_768, precision: EngineKVCacheType = .q8_0) throws -> llama_context_params {
        var params = try LlamaBackend.contextParameters(
            model(.minicpm5_15b), tokens: positions, useDraft: false, precision: precision, adaptiveText: true).0
        // Exercise the eligible machine's physical width even on a smaller test host.
        params.n_ubatch = UInt32(LlamaBackend.miniBatch(
            physicalMemory: 32 << 30, workingSet: 20 << 30, context: positions,
            adaptiveText: true, precision: precision))
        return params
    }

    @Test func shortMiniRetriesOnlyThePhysicalWidthInsideTheBaselineHold() throws {
        let host = budget(32, free: 8, metal: 24)
        let hold = try #require(LlamaKVCapacity.reserveBaseline(
            model(.minicpm5_15b), positions: 32_768, prompt: 512, completion: 4_096,
            precision: .q8_0, useDraft: false, budget: host, normalPressure: { true }))
        defer {
            hold.reservation.release()
            #expect(host.reservedBytes(for: .prefixCache) == 0)
        }
        #expect(hold.positions == 32_768)
        let params = try shortMini(hold.positions)
        var events = [String]()
        let result = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: {
            events.append("pressure")
            return true
        }) { p -> UInt32? in
            events.append(String(p.n_ubatch))
            #expect(host.reservedBytes(for: .prefixCache) == hold.reservation.bytes)
            #expect(p.n_ctx == 32_768 && p.n_batch == 2_048)
            #expect(p.n_outputs_max == 1 && p.n_outputs_max_per_seq == 1)
            #expect(p.type_k == GGML_TYPE_Q8_0 && p.type_v == GGML_TYPE_Q8_0)
            #expect(p.flash_attn_type == params.flash_attn_type)
            return p.n_ubatch == 512 ? p.n_ctx : nil
        }
        #expect(events == ["2048", "pressure", "512"])
        #expect(result == 32_768)
        #expect(host.reservedBytes(for: .prefixCache) == hold.reservation.bytes)
    }

    @Test func shortMiniSkipsPressureOnSuccessAndStopsAfterOneRetry() throws {
        let host = budget(32, free: 8, metal: 24)
        let params = try shortMini(2_048, precision: .f16)
        var widths = [UInt32]()
        let first = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: {
            Issue.record("Successful wide creation must not sample pressure again")
            return false
        }) { p in
            widths.append(p.n_ubatch)
            return p.n_ubatch
        }
        #expect(first == 2_048 && widths == [2_048])
        widths.removeAll()
        let failed = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: { true }) { p -> Int? in
            widths.append(p.n_ubatch)
            #expect(p.type_k == GGML_TYPE_F16 && p.type_v == GGML_TYPE_F16)
            return nil
        }
        #expect(failed == nil && widths == [2_048, 512])
        #expect(host.reservedBytes(for: .prefixCache) == 0)
    }

    @Test func shortMiniStopsOnEitherPressureSignal() throws {
        let params = try shortMini()
        for systemNormal in [false, true] {
            let host = budget(32, free: 8, metal: 24)
            var widths = [UInt32]()
            #expect(throws: LlamaBackendError.memoryUnavailable) {
                _ = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: { systemNormal }) { p -> Int? in
                    widths.append(p.n_ubatch)
                    if systemNormal { host.deliverPressure(.warning) }
                    return nil
                }
            }
            #expect(widths == [2_048])
            #expect(host.reservedBytes(for: .prefixCache) == 0)
        }
    }

    @Test func shortMiniCancellationPreventsRetry() async {
        for duringPressure in [false, true] {
            let attempt = Task {
                let params = try shortMini()
                let host = budget(32, free: 8, metal: 24)
                var widths = [UInt32]()
                defer { #expect(widths == [2_048]) }
                _ = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: {
                    #expect(duringPressure)
                    withUnsafeCurrentTask { $0?.cancel() }
                    return true
                }) { p -> Int? in
                    widths.append(p.n_ubatch)
                    if !duringPressure { withUnsafeCurrentTask { $0?.cancel() } }
                    return nil
                }
            }
            await #expect(throws: CancellationError.self) { try await attempt.value }
        }
    }

    @Test func cancelledMiniAllocationDoesNotStartAnotherContext() async {
        for (positions, cancelAt) in [(65_536, 1), (32_768, 2)] {
            let attempt = Task {
                let params = try shortMini(positions)
                let host = budget(32, free: 8, metal: 24)
                let plan = try #require(LlamaKVCapacity.automatic(model(.minicpm5_15b), options: .standardApp))
                let hold = try #require(plan.reserve(positions, cold: true, budget: host, normalPressure: { true }))
                var widths = [UInt32]()
                defer {
                    let expected: [UInt32] = cancelAt == 1 ? [2_048] : [2_048, 512]
                    #expect(widths == expected)
                    #expect(host.reservedBytes(for: .prefixCache) == hold.reservation.bytes)
                    hold.reservation.release()
                }
                _ = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: { true }) { p -> Int? in
                    widths.append(p.n_ubatch)
                    if widths.count == cancelAt { withUnsafeCurrentTask { $0?.cancel() } }
                    return nil
                }
            }
            await #expect(throws: CancellationError.self) { try await attempt.value }
        }
    }

    @Test func shortMiniRetryRequiresAnEligibleWideContext() throws {
        let host = budget(32, free: 8, metal: 24)
        var outside = try shortMini()
        outside.n_ctx = 32_769
        for params in [try shortMini(2_047), outside] {
            var widths = [UInt32]()
            _ = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: { false }) { p -> Int? in
                widths.append(p.n_ubatch)
                return nil
            }
            #expect(widths == [params.n_ubatch])
        }
    }

    @Test func aWiderMiniGraphMustFitAlongsideTheOrdinaryContext() throws {
        let plan = try #require(LlamaKVCapacity.automatic(model(.minicpm5_15b), options: .standardApp))
        var params = llama_context_default_params()
        params.n_ctx = 65_536
        params.n_batch = 2_048
        params.n_ubatch = 1_024
        params.n_outputs_max = 1
        params.type_k = GGML_TYPE_Q8_0
        params.type_v = GGML_TYPE_Q8_0
        let metalTight = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: 8 << 30, inactive: 0, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: 24 << 30,
                               gpuCurrentAllocated: (24 << 30) - (2_712 << 20))
        })
        for (host, expected) in [(budget(32, free: 8, metal: 24), UInt32(2_048)),
                                 (budget(32, free: 6, metal: 24), 1_024),
                                 (metalTight, 1_024)] {
            let hold = try #require(plan.reserve(65_536, cold: true, budget: host, normalPressure: { true }))
            let created = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: { true }) { p in
                #expect(p.n_ctx == 65_536 && p.n_batch == 2_048 && p.n_ubatch == expected)
                #expect(p.type_k == GGML_TYPE_Q8_0 && p.type_v == GGML_TYPE_Q8_0)
                let mib: UInt64 = expected == 2_048 ? 2_488 : 1_976
                #expect(host.reservedBytes(for: .prefixCache) == mib << 20)
                return p.n_ubatch
            }
            #expect(created == expected)
            #expect(host.reservedBytes(for: .prefixCache) == 1_976 << 20)
            hold.reservation.release()
            #expect(host.reservedBytes(for: .prefixCache) == 0)
        }
    }

    @Test func miniRetryReleasesExtraBytesBeforeAConservativeRetry() throws {
        let plan = try #require(LlamaKVCapacity.automatic(model(.minicpm5_15b), options: .standardApp))
        let host = budget(32, free: 8, metal: 24)
        let hold = try #require(plan.reserve(65_536, replacing: 32_768, budget: host, normalPressure: { true }))
        defer { hold.reservation.release() }
        var params = llama_context_default_params()
        params.n_ctx = 65_536
        params.n_batch = 2_048
        params.n_ubatch = 1_024
        params.n_outputs_max = 1
        params.type_k = GGML_TYPE_Q8_0
        params.type_v = GGML_TYPE_Q8_0
        var widths = [UInt32]()
        var mibHeld = [UInt64]()
        let result = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: { true }) { p -> UInt32? in
            widths.append(p.n_ubatch)
            mibHeld.append(host.reservedBytes(for: .prefixCache) >> 20)
            return p.n_ubatch == 1_024 ? p.n_ctx : nil
        }
        #expect(widths == [2_048, 1_024])
        #expect(mibHeld == [2_488, 1_976])
        #expect(result == 65_536)

        // A change in pressure during the failed allocation must not be
        // treated as permission to retry.
        var calls = 0
        #expect(throws: LlamaBackendError.memoryUnavailable) {
            _ = try LlamaBackend.makeAdaptiveMiniContext(params, budget: host, normalPressure: { true }) { _ -> Int? in
                calls += 1
                host.deliverPressure(.warning)
                return nil
            }
        }
        #expect(calls == 1)
        #expect(host.reservedBytes(for: .prefixCache) == 1_976 << 20)
    }

    @Test func theLargeMiniBatchRequiresMetalHeadroom() {
        let standard = LlamaBackend.physicalBatch
        func batch(_ ram: Int, _ workingSet: Int, _ tokens: Int = 8_192) -> Int {
            LlamaBackend.miniBatch(physicalMemory: UInt64(ram) << 30,
                                   workingSet: UInt64(workingSet) << 30, context: tokens)
        }
        #expect(batch(16, 12) == standard)
        #expect(batch(24, 20) == standard)
        #expect(batch(32, 0) == standard)
        #expect(batch(32, 19) == standard)
        #expect(batch(32, 20, 1_024) == standard)
        #expect(batch(32, 20, 2_048) == 2_048)
        #expect(batch(32, 21, 32_768) == 2_048)
        #expect(batch(64, 48, 32_769) == standard)
        #expect(batch(32, 21, 65_536) == standard)
    }

    private func model(_ slot: EngineProductSlot, native: Int = 1_048_576,
                       size: UInt64? = nil) -> EngineModelDescriptor {
        let quick = slot == .quick
        let mini = slot == .minicpm5_15b
        let architecture = quick ? "qwen35" : (mini ? "minicpm5_moe" : "qwen4exp")
        let bytes: UInt64 = quick ? 2_912_109_728 : (mini ? 9_775_936_800 : 29_809_193_248)
        return EngineModelDescriptor(
            id: slot.modelID, displayName: "fixture", engine: .llamaCpp,
            format: .gguf(.init(architecture: architecture, contextLength: native,
                                tensorCount: 911, nextNTensorCount: quick || mini ? 0 : 6)),
            location: URL(filePath: "/unused"), sizeBytes: size ?? bytes,
            contextLength: native, product: slot)
    }

    private func budget(_ gib: UInt64, free: UInt64? = nil, metal: UInt64? = nil,
                        device: Bool = true) -> LiveMemoryBudget {
        LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: gib << 30, free: (free ?? gib) << 30,
                               inactive: 0, purgeable: 0, speculative: 0,
                               gpuRecommendedMaxWorkingSet: device ? ((metal ?? gib) << 30) : nil,
                               gpuCurrentAllocated: 0)
        })
    }

    @Test func swiftStartsWithHeadroomForColdEmbeddingPages() throws {
        let swift = model(.swiftQwen4, size: ProductWeights.swiftQwen4.sizeBytes + ProductWeights.swiftQwen4Table.sizeBytes)
        let resolved = LlamaKVCapacity.resolved(swift, options: .standardApp, physical: 32 << 30)
        let layout = try #require(LlamaKVCapacity.automatic(swift, options: resolved))
        let ceiling = layout.ceiling(physical: 32 << 30)
        #expect(ceiling == 65_536)
        func initial(_ prompt: Int, _ completion: Int) -> Int? {
            layout.swiftStart(prompt: prompt, completion: completion, ceiling: ceiling, physical: 32 << 30)
        }
        #expect(initial(41, 8) == 8_192)
        #expect(initial(3_584, 512) == 8_192)
        #expect(initial(8_190, 8) == 12_288)
        #expect(initial(34_000, 4_096) == 40_960)
        #expect(initial(65_535, Int.max) == 65_536)
        #expect(initial(0, 12) == nil)
        #expect(initial(65_536, 1) == nil)
        #expect(layout.swiftStart(prompt: 50, completion: 80, ceiling: ceiling, physical: 64 << 30) == nil)
        let mini = try #require(LlamaKVCapacity.automatic(model(.minicpm5_15b), options: .standardApp))
        #expect(mini.swiftStart(prompt: 50, completion: 80, ceiling: ceiling, physical: 32 << 30) == nil)
        #expect(layout.growth(prompt: 8_189, completion: 10, current: 8_192, ceiling: ceiling) == 16_384)
    }

    @Test func gemmaMediaGrowthLeavesOtherModelsAlone() throws {
        let swift = model(.swiftQwen4, size: ProductWeights.swiftQwen4.sizeBytes + ProductWeights.swiftQwen4Table.sizeBytes)
        let available = budget(32)
        for descriptor in [model(.minicpm5_15b), swift, model(.quick)] {
            let adaptive = try #require(LlamaKVCapacity.automatic(descriptor, options: .standardApp))
            try adaptive.growGemmaMedia(prompt: 8_312, completion: 48, current: 8_192, budget: available,
                                        normalPressure: { true }) { _ in Issue.record("Non-Gemma media resized") }
        }
    }

    @Test func fallbackChargesTheActualBaselineAndCannotSkipAdmission() throws {
        let mini = model(.minicpm5_15b)
        let swift = model(.swiftQwen4, size: ProductWeights.swiftQwen4.sizeBytes + ProductWeights.swiftQwen4Table.sizeBytes)
        let available = budget(32)
        for (descriptor, draft, precision, mib) in [
            (mini, false, EngineKVCacheType.q8_0, UInt64(1_500)),
            (mini, false, .f16, 1_920),
            (swift, false, .q8_0, 916),
            (swift, true, .q8_0, 1_190),
            (swift, false, .f16, 2_848),
        ] {
            let hold = try #require(LlamaKVCapacity.reserveBaseline(
                descriptor, positions: 32_768, prompt: 512, completion: 4_096, precision: precision, useDraft: draft,
                budget: available, normalPressure: { true }))
            #expect(hold.positions == 32_768)
            #expect(hold.reservation.bytes == mib << 20)
            #expect(available.reservedBytes(for: .prefixCache) == mib << 20)
            hold.reservation.release()
            #expect(available.reservedBytes(for: .prefixCache) == 0)
            for constrained in [budget(8), budget(32, metal: 0), budget(32, free: 0), budget(32, device: false)] {
                #expect(LlamaKVCapacity.reserveBaseline(
                    descriptor, positions: 32_768, prompt: 512, completion: 4_096, precision: precision, useDraft: draft,
                    budget: constrained, normalPressure: { true }) == nil)
            }
            #expect(LlamaKVCapacity.reserveBaseline(
                descriptor, positions: 32_768, prompt: 512, completion: 4_096, precision: precision, useDraft: draft,
                budget: available, normalPressure: { false }) == nil)
        }
    }

    @Test func fallbackCanRetainASmallWindowWithoutOvercommitting() throws {
        // Less than the regular RAM margin is available. Even the cold
        // allowance fits 8K but cannot cover the whole 32K baseline.
        for (descriptor, mib) in [
            (model(.minicpm5_15b), UInt64(1_143)),
            (model(.swiftQwen4, size: ProductWeights.swiftQwen4.sizeBytes + ProductWeights.swiftQwen4Table.sizeBytes), 541),
        ] {
            let host = LiveMemoryBudget(snapshot: {
                LiveMemorySnapshot(physical: 32 << 30, free: (mib + 512) << 20,
                                   inactive: 0, purgeable: 0, speculative: 0,
                                   gpuRecommendedMaxWorkingSet: 24 << 30, gpuCurrentAllocated: 12 << 30)
            })
            func start(_ prompt: Int) -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
                LlamaKVCapacity.reserveBaseline(
                    descriptor, positions: 32_768, prompt: prompt, completion: 4_096,
                    precision: .q8_0, useDraft: false, budget: host, normalPressure: { true })
            }
            let held = try #require(start(4_096))
            #expect(held.positions == 8_192)
            #expect(held.reservation.bytes == mib << 20)
            #expect(start(1) == nil)
            held.reservation.release()
            #expect(start(4_097) == nil)
            #expect(start(32_768) == nil)
            host.deliverPressure(.warning)
            #expect(start(1) == nil)
        }
    }

    @Test func targetOnlyOn32GiBQwen4AdaptiveLoads() throws {
        let descriptor = model(.qwen4)
        let options = EngineLoadOptions(growTextContext: true, kvCacheType: .q8_0)
        let resolved = LlamaKVCapacity.resolved(descriptor, options: options, physical: 32 << 30)
        #expect(resolved.draftDecoding == .off)
        let layout = try #require(LlamaKVCapacity.automatic(descriptor, options: resolved))
        #expect(layout.visits == 10)
        #expect(layout.stateBytes(65_536) == 776_601_600)
        #expect(layout.ceiling(physical: 32 << 30) == descriptor.textContextCeiling(options: options, physicalMemory: 32 << 30))
        for other in [model(.qwen4, size: 123), model(.quick), model(.minicpm5_15b)] {
            #expect(LlamaKVCapacity.resolved(other, options: options, physical: 32 << 30) == options)
        }
        #expect(LlamaKVCapacity.resolved(descriptor, options: .init(), physical: 32 << 30) == .init())
        #expect(LlamaKVCapacity.resolved(descriptor, options: options, physical: 48 << 30) == options)
    }

    @Test func automaticGrowthStaysWithinNativeAndAccountsForBothContexts() throws {
        let quick = try #require(LlamaKVCapacity.automatic(model(.quick, native: 262_144), options: .init(growTextContext: true)))
        let qwen = try #require(LlamaKVCapacity.automatic(model(.qwen4), options: .init(growTextContext: true)))
        let mini = try #require(LlamaKVCapacity.automatic(model(.minicpm5_15b, native: 524_288), options: .init(growTextContext: true)))
        #expect(quick.ceiling(physical: 8 << 30) == 32_768)
        #expect(quick.ceiling(physical: 16 << 30) == 131_072)
        #expect(quick.ceiling(physical: 32 << 30) == 65_536)
        #expect(qwen.ceiling(physical: 32 << 30) == 65_536)
        #expect(qwen.ceiling(physical: 128 << 30) == 1_048_576)
        #expect(mini.ceiling(physical: 32 << 30) == 262_144)
        #expect(mini.ceiling(physical: 64 << 30) == 524_288)
        for layout in [quick, qwen, mini] {
            for gib in [8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512] {
                let physical = UInt64(gib) << 30
                let max = layout.ceiling(physical: physical)
                #expect(max <= layout.native && max >= 32_768)
                var current = 32_768
                while let next = layout.growth(prompt: current - 1, completion: 2, current: current, ceiling: max) {
                    #expect(next > current && next <= max)
                    #expect(layout.fixed + UInt64(current + next) * layout.row <= physical * 3 / 4)
                    current = next
                }
                #expect(current == max)
            }
        }
    }

    @Test func standardQwenReadBudgetAppliesToEveryCacheFormat() throws {
        for product in [EngineProductSlot.quick, .qwen4] {
            for precision in EngineKVCacheType.allCases {
                let descriptor = model(product, native: product == .quick ? 262_144 : 1_048_576)
                let options = EngineLoadOptions(growTextContext: true, kvCacheType: precision)
                let host = UInt64(32) << 30
                #expect(descriptor.textContextCeiling(options: options, physicalMemory: host) == 65_536)
                let layout = try #require(LlamaKVCapacity.automatic(descriptor, options: options))
                #expect(layout.rollingPlans(minimum: 65_537, physical: host).isEmpty)
                #expect(layout.reserve(69_632, budget: budget(32), normalPressure: { true }) == nil)
                #expect(layout.ceiling(physical: 64 << 30) > 65_536)
            }
        }
    }

    @Test func growthIsLazyAndRespectsActualPressureAndOverrides() throws {
        let descriptor = model(.minicpm5_15b, native: 524_288)
        let layout = try #require(LlamaKVCapacity.automatic(descriptor, options: .init(growTextContext: true)))
        #expect(layout.growth(prompt: 28_672, completion: 4_096, current: 32_768, ceiling: 262_144) == nil)
        #expect(layout.growth(prompt: 28_673, completion: 4_096, current: 32_768, ceiling: 262_144) == 65_536)
        #expect(layout.growth(prompt: 150_000, completion: 8_192, current: 32_768, ceiling: 262_144) == 262_144)
        #expect(layout.growth(prompt: .max, completion: 1, current: 32_768, ceiling: 262_144) == nil)
        #expect(layout.growth(prompt: 262_144, completion: 1, current: 32_768, ceiling: 262_144) == nil)
        #expect(layout.growth(prompt: 1, completion: .max, current: 32_768, ceiling: 262_144) == 262_144)
        let host = budget(32)
        #expect(layout.reserve(65_536, budget: host, normalPressure: { true }) != nil)
        #expect(layout.reserve(65_536, budget: budget(32, metal: 3), normalPressure: { true }) == nil)
        #expect(layout.reserve(65_536, budget: budget(32, free: 5), normalPressure: { true }) == nil)
        #expect(layout.reserve(65_536, budget: host, normalPressure: { false }) == nil)
        host.deliverPressure(.warning)
        #expect(layout.reserve(65_536, budget: host, normalPressure: { true }) == nil)
        #expect(descriptor.resolvedContext(options: .init(ggufMaxContext: 4_096)) == 4_096)
        #expect(LlamaKVCapacity.automatic(descriptor, options: .init(ggufMaxContext: 65_536, growTextContext: true)) == nil)
        #expect(LlamaKVCapacity.automatic(model(.quick, size: 123), options: .init(growTextContext: true)) == nil)
        #expect(LlamaKVCapacity.automatic(model(.deep), options: .init(growTextContext: true)) == nil)
        #expect(descriptor.textContextCeiling(options: .init(), physicalMemory: 32 << 30) == nil)
        #expect(layout.reserve(65_536, minimum: 40_000, budget: budget(32, metal: 2), normalPressure: { true }) == nil)
    }

    @Test func cachePrecisionTracksActualTargetDraftAndIndex() throws {
        for (precision, ggml, block) in [(EngineKVCacheType.f16, GGML_TYPE_F16, UInt64(64)),
                                         (.q8_0, GGML_TYPE_Q8_0, 34), (.q4_0, GGML_TYPE_Q4_0, 18)] {
            var target = llama_context_default_params()
            var draft = mference_mtp_default_params()
            let original = target.flash_attn_type
            precision.apply(target: &target, draft: &draft)
            #expect(target.type_k == ggml)
            #expect(target.type_v == ggml)
            #expect(draft.kv_type == ggml)
            #expect(target.flash_attn_type == (precision == .f16 ? original : LLAMA_FLASH_ATTN_TYPE_ENABLED))
            for mtp in [true, false] {
                let qwen = LlamaKVCapacity.bytesPerPosition(product: .qwen4, draft: mtp, precision: precision)
                let visits: UInt64 = mtp ? 11 : 10
                #expect(qwen == visits * (32 * block + 512))
                let deep = LlamaKVCapacity.bytesPerPosition(product: .deep, draft: mtp, precision: precision)
                let layers: UInt64 = mtp ? 17 : 16
                #expect(deep == layers * 64 * block)
            }
        }
        #expect(EngineLoadOptions().kvCacheType == .f16)
        let quick = try #require(LlamaKVCapacity(model(.quick), options: .init(kvCacheType: .q8_0)))
        #expect(quick.row == 17_408)
        let mini = try #require(LlamaKVCapacity(model(.minicpm5_15b), options: .init(kvCacheType: .q4_0)))
        #expect(mini.row == 8_064)
        #expect(mini.initialSize(minimum: 33_060, preferred: 65_536) == 36_864)
        #expect(mini.initialSize(minimum: 65_536, preferred: 65_536) == 65_536)
    }

    @Test func onlyExplicitQ8StartsTextQuantized() throws {
        for product in [EngineProductSlot.quick, .minicpm5_15b, .qwen4] {
            for precision in EngineKVCacheType.allCases {
                let layout = try #require(LlamaKVCapacity.automatic(model(product),
                    options: .init(growTextContext: true, kvCacheType: precision)))
                #expect(layout.startupPrecision(text: false) == .f16)
                #expect(layout.startupPrecision(text: true) == (precision == .q8_0 ? .q8_0 : .f16))
                if precision == .q8_0 {
                    let savings = (layout.initialRow - layout.row) * 32_768
                    let expectedMiB: UInt64 = product == .quick ? 480 : (product == .qwen4 ? 330 : 420)
                    #expect(savings == expectedMiB << 20)
                }
            }
        }
    }

    @Test func initialSubstitutionOnlyWithinBaseline() throws {
        let layout = try #require(LlamaKVCapacity(model(.quick), options: .init(kvCacheType: .q8_0)))
        let host = budget(32, free: 3)
        let cold = try #require(layout.reserve(36_864, cold: true, budget: host, normalPressure: { true }))
        #expect(host.reservedBytes(for: .prefixCache) > 0)
        #expect(layout.reserve(36_864, cold: true, budget: host, normalPressure: { true }) == nil)
        #expect(LlamaRecurrentCheckpoint.initialSlot(limit: 52 << 20, savings: 51 << 20, budget: host) == nil)
        do {
            let slot = try #require(LlamaRecurrentCheckpoint.initialSlot(
                limit: 52 << 20, savings: 52 << 20, budget: host))
            withExtendedLifetime(slot) {
                #expect(host.reservedBytes(for: .prefixCache) == cold.reservation.bytes + (52 << 20))
            }
        }
        cold.reservation.release()
        #expect(host.reservedBytes(for: .prefixCache) == 0)
        #expect(layout.reserve(36_864, budget: host, normalPressure: { true }) == nil)
        #expect(layout.reserve(65_536, cold: true, budget: host, normalPressure: { true }) == nil)
        #expect(layout.reserve(36_864, cold: true, budget: host, normalPressure: { false }) == nil)
        #expect(layout.reserve(36_864, cold: true, budget: budget(32, metal: 1), normalPressure: { true }) == nil)
        host.deliverPressure(.warning)
        #expect(layout.reserve(36_864, cold: true, budget: host, normalPressure: { true }) == nil)
    }

    @Test func declinesIdentifyTheBindingResource() throws {
        let layout = try #require(LlamaKVCapacity(model(.quick), options: .init()))
        for (host, normal, reason) in [(budget(32, metal: 2), true, "metal"), (budget(32, free: 4), true, "ram"),
                                       (budget(32), false, "pressure"), (budget(32, device: false), true, "no-metal-budget")] {
            var message = ""
            let result = layout.reserve(65_536, budget: host, normalPressure: { normal }, declined: { message = $0 })
            #expect(result == nil)
            #expect(message.hasPrefix("reason=" + reason))
        }
    }

    @Test func compactQwenRowsScaleByBudgetAndNativeLimit() throws {
        let packed = try #require(LlamaKVCapacity(model(.qwen4), options: .init(kvCacheType: .q4_0)))
        #expect(packed.packedRow == 7040)
        #expect(packed.stateBytes(32_768) == 32_768 * 11968)
        #expect(packed.stateBytes(131_072) == (880 << 20) + 11 * 8448 * 256)
        #expect(packed.ceiling(physical: 32 << 30) >= 303_104)
        var last = 0
        for gib in [8, 12, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512] {
            let physical = UInt64(gib) << 30
            let n = packed.ceiling(physical: physical)
            #expect(n >= last && n <= packed.native)
            if gib < 32 { #expect(n == 32_768) }
            else {
                let plan = try #require(packed.rollingPlans(minimum: n, physical: physical).last)
                #expect(plan.bytes + packed.fixed <= physical * 3 / 4)
            }
            last = n
        }
        #expect(last == packed.native)
    }

    @Test func rollingPlansStayInsideLogicalHistory() throws {
        for format: EngineKVCacheType in [.q4_0, .q8_0] {
            let layout = try #require(LlamaKVCapacity(model(.qwen4), options: .init(kvCacheType: format)))
            for gib in [8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512] {
                let physical = UInt64(gib) << 30
                for n in [32_768, 33_001, 131_072, 304_096, 548_000, 1_048_576, 1_048_577] {
                    let plans = layout.rollingPlans(minimum: n, physical: physical)
                    #expect(plans.isEmpty == (n <= 32_768 || n > layout.ceiling(physical: physical)))
                    for plan in plans {
                        #expect(plan.limit >= n && plan.limit <= layout.native)
                        #expect(plan.batch >= 8 && plan.batch > LlamaBackend.draftLimit + 1)
                        #expect(plan.hot % 64 == 0 && plan.hot >= 8192)
                        #expect(plan.hot + plan.batch * 2048 < plan.limit)
                        let slots = UInt64(plan.hot + plan.batch * 2048)
                        let kv = slots * 11 * (format == .q4_0 ? 576 : 1088)
                        #expect(plan.bytes >= layout.qwenStartup + layout.compactOverhead + UInt64(plan.limit) * 704 + kv)
                    }
                }
            }
        }
    }

    @Test func coldMappedDocumentFitsInsideTheOriginalAllocationOnly() throws {
        for slot in [EngineProductSlot.quick, .minicpm5_15b] {
            let layout = try #require(LlamaKVCapacity(model(slot), options: .init(kvCacheType: .q4_0)))
            let host = LiveMemoryBudget(snapshot: {
                LiveMemorySnapshot(physical: 32 << 30, free: 1 << 30, inactive: 9 << 30,
                                   purgeable: 0, speculative: 0, active: 10 << 30, external: 9 << 30,
                                   wired: 8 << 30, compressed: 3 << 30,
                                   gpuRecommendedMaxWorkingSet: 25 << 30, gpuCurrentAllocated: 10 << 30)
            })
            #expect(layout.reserve(53_248, budget: host, normalPressure: { true }) == nil)
            let grant = try #require(layout.reserve(53_248, cold: true, budget: host, normalPressure: { true }))
            #expect(grant.reservation.bytes < UInt64(32_768) * layout.initialRow + (1 << 30))
            grant.reservation.release()
            #expect(layout.reserve(131_072, cold: true, budget: host, normalPressure: { true }) == nil)
            host.deliverPressure(.warning)
            #expect(layout.reserve(53_248, cold: true, budget: host, normalPressure: { true }) == nil)
        }
    }

    @Test func qwenMappedBudgetIsColdAndBounded() throws {
        let layout = try #require(LlamaKVCapacity(model(.qwen4), options: .init(kvCacheType: .q4_0)))
        let host = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: 80_199_680, inactive: 4 << 30, purgeable: 0,
                               speculative: 0, active: 3_331_391_488, external: 4_518_854_656,
                               wired: 22_337_273_856, compressed: 4_432_625_664, swapUsed: 1_182_990_336,
                               gpuRecommendedMaxWorkingSet: 26 << 30, gpuCurrentAllocated: 17_928_716_288)
        })
        #expect(host.grantableBytes(basis: .includingFileCache) == 0)
        #expect(layout.reserve(36_864, budget: host, normalPressure: { true }) == nil)
        let grant = try #require(layout.reserve(36_864, cold: true, budget: host, normalPressure: { true }))
        #expect(layout.reserve(36_864, cold: true, budget: host, normalPressure: { true }) == nil)
        grant.reservation.release()
        #expect(layout.reserve(131_072, cold: true, budget: host, normalPressure: { true }) == nil)
        #expect(layout.reserve(36_864, cold: true, budget: host, normalPressure: { false }) == nil)
        host.deliverPressure(.warning)
        #expect(layout.reserve(36_864, cold: true, budget: host, normalPressure: { true }) == nil)
        for n in [32_768, 65_536, 131_072, 303_104, 524_288, 1_048_576] {
            #expect(n * LlamaKVCapacity.qwenBatch(n) <= 32 << 20)
        }
    }

    @Test func standardBudgetsAndPrecisionFollowTheActualBackend() throws {
        let options = EngineLoadOptions.standardApp
        let host = UInt64(32) << 30
        #expect(EngineLoadOptions().kvCacheType == .f16)
        #expect(EngineLoadOptions().nativeMaxContext == 16_384)
        for product in [EngineProductSlot.quick, .qwen4, .minicpm5_15b] {
            let descriptor = model(product)
            let effective = LlamaKVCapacity.resolved(descriptor, options: options, physical: host)
            let plan = try #require(LlamaKVCapacity.automatic(descriptor, options: effective))
            #expect(plan.startupPrecision(text: true) == .q8_0)
            #expect(plan.startupPrecision(text: false) == .f16)
            #expect(plan.precision == .q8_0)
            #expect(plan.ceiling(physical: host) == 65_536)
            #expect(plan.ceiling(physical: 128 << 30) == 65_536)
            #expect(plan.reserve(69_632, budget: budget(32), normalPressure: { true }) == nil)
        }
        let native: [(EngineProductSlot, ModelFamily)] = [
            (.maple, .maple), (.minicpm5, .minicpm5), (.minicpm5_1b, .minicpm5_1b), (.inkling2Mini, .inkling2Loop)
        ]
        for (slot, family) in native {
            for physical in [host, UInt64(64) << 30] {
                let descriptor = EngineModelDescriptor(id: slot.modelID, displayName: "test", engine: slot.engine,
                    format: .gturbo(family: family, checkpointID: nil), location: URL(filePath: "/unused"),
                    sizeBytes: 1, contextLength: family.maximumContext, product: slot,
                    hostContextCap: family.memoryContextCap(physicalMemory: physical))
                let expected = slot == .inkling2Mini && physical == host ? 16_384 : 65_536
                #expect(descriptor.textContextCeiling(options: options, physicalMemory: physical) == expected)
                #expect(descriptor.resolvedContext(options: options) == expected)
            }
        }
    }

    @Test func otherDraftModelsUse64KOnlyInStandard() throws {
        for (slot, bytes) in [(EngineProductSlot.deep, UInt64(12_120_016_960)), (.bonsai27b, 7_912_178_944)] {
            let descriptor = EngineModelDescriptor(
                id: slot.modelID, displayName: "fixture", engine: .llamaCpp,
                format: .gguf(.init(architecture: "qwen35", contextLength: 262_144,
                                    tensorCount: 911, nextNTensorCount: 6)),
                location: URL(filePath: "/unused"), sizeBytes: bytes,
                contextLength: 262_144, product: slot)
            let plan = try #require(LlamaKVCapacity.automatic(descriptor, options: .standardApp))
            #expect(plan.ceiling(physical: 32 << 30) == 65_536)
            #expect(plan.row == 17 * 4 * 256 * 2 * 2 * 34 / 64)
            #expect(LlamaKVCapacity.automatic(descriptor, options: .init(growTextContext: true)) == nil)
        }
    }
}
