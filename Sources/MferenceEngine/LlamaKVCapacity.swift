import Foundation
import Mference

extension EngineProductSlot {
    /// Conservative picker estimate using FP16 KV and, on Swift-Qwen, the
    /// draft head. Its second file is a lazily indexed table on disk.
    func ggufResidentBytes(installBytes: UInt64, contextTokens: Int) -> UInt64? {
        guard contextTokens > 0, contextTokens <= Int(Int32.max),
              let fixed = LlamaKVCapacity.residentBase(self, installBytes: installBytes)
        else { return nil }
        let precision: EngineKVCacheType = self == .k2Horizon_3_7b ? .q8_0 : .f16
        let row = LlamaKVCapacity.bytesPerPosition(product: self, draft: true, precision: precision)
        let padded = LlamaKVCapacity.padded(contextTokens)
        let local = self == .gemma4_12b ? LlamaKVCapacity.gemmaLocalBytes(padded, precision: .f16) : 0
        let rotation = self == .museGlimmer30B ? LlamaKVCapacity.museRotationBytes(precision: precision) : 0
        return fixed + local + rotation + UInt64(padded) * row
    }

    /// How many positions the model's local layers attend to, the newest
    /// token included. Nil when every layer reads the whole context.
    var slidingWindow: Int? {
        switch self {
        case .gemma4_12b: LlamaKVCapacity.gemmaWindow
        case .museGlimmer30B: LlamaKVCapacity.museWindow
        case .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b: nil
        }
    }
}

/// Exact GGUF growth. The model stays mapped. A new context can replace the
/// current one between requests only if both fit during the handoff.
struct LlamaKVCapacity: Sendable {
    let product: EngineProductSlot
    let precision: EngineKVCacheType
    let row: UInt64
    let initialRow: UInt64
    let visits: UInt64
    var compact: Bool { product == .swiftQwen4 && precision != .f16 }

    /// Include a graph/scratch allowance alongside the resident checkpoint.
    static func residentBase(_ slot: EngineProductSlot, installBytes: UInt64) -> UInt64? {
        switch slot {
        case .gemma4_12b where installBytes == ProductWeights.gemmaR4.sizeBytes,
             .minicpm5_15b where installBytes == ProductWeights.miniCPM15.sizeBytes,
             .museGlimmer30B where installBytes == ProductWeights.museGlimmerExactQAD.sizeBytes:
            return installBytes + (1_536 << 20)
        // Either table is read from disk on demand, so neither is charged.
        case .swiftQwen4 where installBytes == ProductWeights.swiftQwen4.sizeBytes + ProductWeights.swiftQwen4Table.sizeBytes,
             .swiftQwen4 where installBytes == SwiftCompactTable.installBytes:
            return ProductWeights.swiftQwen4.sizeBytes + (2_560 << 20)
        case .k2Horizon_3_7b where installBytes == ProductWeights.k2HorizonPareto.sizeBytes:
            return installBytes + (384 << 20)
        default:
            return nil
        }
    }

    // llama-context pads its token capacity to 256. llama-kv-cache-iswa
    // retains one sliding window plus one physical batch for one sequence.
    static let gemmaWindow = 1_024
    static let museWindow = 2_048
    static func padded(_ positions: Int) -> Int { (positions + 255) / 256 * 256 }
    static func gemmaLocalBytes(_ positions: Int, precision: EngineKVCacheType) -> UInt64 {
        let cells = padded(min(positions, gemmaWindow + LlamaBackend.physicalBatch))
        return UInt64(cells) * precision.bytes(f16Bytes: 40 * 8 * 256 * 2 * 2)
    }
    /// Quantized KV layers keep per-layer F32 Walsh-Hadamard rotation matrices
    /// in `llama-kv-cache.cpp` (128x128 for K and 64x64 for V on all 52 Muse
    /// layers), counted in `llama_context::memory_breakdown`.
    static func museRotationBytes(precision: EngineKVCacheType) -> UInt64 {
        precision == .f16 ? 0 : 52 * (128 * 128 + 64 * 64) * 4
    }

    // Q8 is a text-start option. Q4 remains reserved for expanded windows.
    func startupPrecision(text: Bool) -> EngineKVCacheType {
        text && precision == .q8_0 ? .q8_0 : .f16
    }

    // One 128-wide FP16 key per four positions. The extra rows cover
    // the raw append/rewind ring and distinct scatter destinations for padding.
    var compactOverhead: UInt64 { compact ? visits * (8_192 + 256) * 256 : 0 }
    var packedRow: UInt64 { compact ? row - visits * (512 - 64) : row }

    private var localOverhead: UInt64 {
        product == .gemma4_12b ? Self.gemmaLocalBytes(native, precision: precision) : 0
    }

    private var rotationOverhead: UInt64 {
        product == .museGlimmer30B ? Self.museRotationBytes(precision: precision) : 0
    }

    private var fixedStateOverhead: UInt64 {
        localOverhead + rotationOverhead
    }

    func stateBytes(_ positions: Int) -> UInt64 {
        guard positions > 0, positions <= Int(Int32.max) else { return 0 }
        if product == .gemma4_12b {
            return UInt64(Self.padded(positions)) * row + Self.gemmaLocalBytes(positions, precision: precision)
        }
        if product == .museGlimmer30B {
            return UInt64(Self.padded(positions)) * row + Self.museRotationBytes(precision: precision)
        }
        if compact && positions > EngineModelDescriptor.defaultGGUFContext {
            return UInt64(positions) * packedRow + compactOverhead
        }
        return UInt64(positions) * row
    }
    let fixed: UInt64
    let native: Int
    private let adaptive: Bool
    private let permitsMappedReplacement: Bool
    let preferredTextWindow: Int?

    init?(_ descriptor: EngineModelDescriptor, options: EngineLoadOptions) {
        guard let product = descriptor.product, case .gguf(let meta) = descriptor.format else { return nil }
        let draft = meta.hasMTP && options.draftDecoding != .off
        switch (product, meta.architecture, descriptor.sizeBytes) {
        case (.gemma4_12b, "gemma4", _) where !meta.hasMTP,
             (.minicpm5_15b, "minicpm5_moe", _) where !meta.hasMTP,
             (.swiftQwen4, "qwen4exp", _),
             (.k2Horizon_3_7b, "k2-horizon", _) where !meta.hasMTP,
             (.museGlimmer30B, "muse-glimmer", _) where !meta.hasMTP:
            guard let bytes = Self.residentBase(product, installBytes: descriptor.sizeBytes) else { return nil }
            fixed = bytes
        default:
            return nil
        }
        preferredTextWindow = options.preferredTextWindow
        adaptive = options.growTextContext && options.ggufMaxContext == nil
        // The product profile above checks architecture, exact weight size
        // and absence of draft tensors. Only the app's pinned R4 load can
        // use the bounded replacement policy.
        let projector = ProductWeights.gemmaR4Vision
        permitsMappedReplacement = adaptive && options.preferredTextWindow != nil
            && options.kvCacheType == .f16 && product == .gemma4_12b
            && descriptor.engine == .llamaCpp && descriptor.id == product.modelID
            && descriptor.location.lastPathComponent == ProductWeights.gemmaR4.fileName
            && meta.embeddingLength == 3_840
            && (descriptor.visionProjector.map {
                $0.location.lastPathComponent == projector.fileName && $0.sizeBytes == projector.sizeBytes
            } ?? true)
        visits = draft ? 11 : 10
        self.product = product
        row = Self.bytesPerPosition(product: product, draft: draft, precision: options.kvCacheType)
        initialRow = Self.bytesPerPosition(product: product, draft: draft)
        precision = options.kvCacheType
        native = min(descriptor.contextLength, meta.contextLength ?? descriptor.contextLength)
    }

    /// On the 32 GiB Mac the additional Qwen 4 draft weights and second
    /// context compete with the long prompt. Use one target for both phases.
    static func resolved(_ descriptor: EngineModelDescriptor, options: EngineLoadOptions,
                         physical: UInt64) -> EngineLoadOptions {
        var result = options
        if descriptor.product == .gemma4_12b && options.preferredTextWindow != nil {
            // Keep the precision of the R4 reference. Limiting local attention
            // storage does not require quantizing any key or value.
            result.kvCacheType = .f16
        }
        if physical == 32 << 30, descriptor.product == .swiftQwen4,
           options.draftDecoding == .automatic, automatic(descriptor, options: options) != nil {
            result.draftDecoding = .off
        }
        return result
    }

    static func automatic(_ descriptor: EngineModelDescriptor, options: EngineLoadOptions) -> Self? {
        guard options.growTextContext, options.ggufMaxContext == nil,
              let layout = Self(descriptor, options: options),
              layout.native > EngineModelDescriptor.defaultGGUFContext else { return nil }
        return layout
    }

    /// Qualification envelope only. A second check uses current free RAM,
    /// pressure and Metal allocation when an actual request needs the space.
    func ceiling(physical: UInt64) -> Int {
        let capacity = memoryCeiling(physical: physical)
        if let preferredTextWindow { return min(capacity, preferredTextWindow) }
        // The 32 GiB Mac met the first-read budget at 64K. Apply the
        // same ceiling to planning, live growth and optional disk paging.
        if adaptive && physical == 32 << 30 && product == .swiftQwen4 {
            return min(capacity, 65_536)
        }
        return capacity
    }

    private func memoryCeiling(physical: UInt64) -> Int {
        let base = min(native, EngineModelDescriptor.defaultGGUFContext)
        guard physical >= (product.minimumPhysicalMemory ?? 0) else { return base }
        let headroom = max(physical / 4, LiveMemoryBudget.defaultHeadroom(physical: physical))
        guard physical > headroom, physical - headroom > fixed else { return base }
        if compact {
            // A cold first request allocates a single pair. A subsequent
            // handoff is checked again with the live allocation still charged.
            let room = physical - headroom - fixed
            guard room > compactOverhead else { return base }
            // The smallest rolling set pins 8K rows and stages up to
            // eight queries. Its index and logical metadata still grow.
            let minimumKV = UInt64(24_576) * (packedRow - visits * 64)
            let usable = room - compactOverhead
            let rolling = usable > minimumKV ? (usable - minimumKV) / (visits * 64 + 128) : 0
            return min(native, max(base, Int(max(usable / packedRow, rolling)) / 4096 * 4096))
        }
        // The first request in Mference needs only one context. Subsequent
        // resizing is admitted separately with the old allocation charged.
        let room = physical - headroom - fixed
        if let preferredTextWindow {
            guard room >= fixedStateOverhead else { return base }
            let maxRows = Int((room - fixedStateOverhead) / row)
            return max(base, min(native, preferredTextWindow, maxRows / 4_096 * 4_096))
        }
        guard room >= 2 * fixedStateOverhead else { return base }
        let cells = Int((room - 2 * fixedStateOverhead) / row)
        var positions = base
        while positions < native {
            let next = min(positions * 2, native)
            let needed = product == .museGlimmer30B ? Self.padded(positions) + Self.padded(next) : positions + next
            if needed > cells {
                // The last step can be smaller than a doubling, e.g. 64K to 96K.
                let used = product == .museGlimmer30B ? Self.padded(positions) : positions
                let partial = max(0, cells - used) / 16_384 * 16_384
                return max(positions, min(next, partial))
            }
            positions = next
        }
        return positions
    }

    func growth(prompt: Int, completion: Int, current: Int, ceiling: Int) -> Int? {
        let limit = min(ceiling, native)
        guard prompt > 0, completion > 0, current > 0, current < limit, prompt < limit else { return nil }
        let needed = prompt + min(completion, limit - prompt)
        guard needed > current else { return nil }
        var next = current
        while next < needed { next = min(2 * next, limit) }
        return next
    }

    /// Bound the largest history-by-query intermediate without changing
    /// the 2,048-token logical chunk or ordinary short prompt kernels.
    static func qwenBatch(_ positions: Int) -> Int {
        var batch = LlamaBackend.physicalBatch
        while batch > 32 && positions > (32 << 20) / batch { batch /= 2 }
        return batch
    }

    /// At 32K on M1 Max, the target and draft reported 359 MiB of graph
    /// buffers and 73 MiB of non-row state. Allow for transient allocations
    /// and allocator differences. Use a larger bound outside that shape.
    var qwenStartup: UInt64 { (visits == 10 ? 416 : 640) << 20 }

    /// The vision weights are part of the model's planning allowance, but
    /// may be mapped long after that context was admitted. Recheck the
    /// device margin and pending allocations immediately before loading.
    static func canLoadGemmaProjector(sizeBytes: UInt64, budget: LiveMemoryBudget = .shared,
                                      normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal) -> Bool {
        let report = budget.capacityReport(basis: .includingFileCache)
        guard sizeBytes > 0, normalPressure(), report.snapshot.pressure == .normal,
              let available = report.metal else { return false }
        return sizeBytes <= available
    }

    /// Resizing discards the prefix and temporarily needs two contexts.
    /// Leave room for a file after a short turn on larger Macs. The
    /// reservation may still choose a smaller window. Media is sized later.
    func reserveGemmaStart(prompt: Int, completion: Int, budget: LiveMemoryBudget = .shared,
                           normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal)
        -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
        let physical = budget.snapshot().physical
        let limit = ceiling(physical: physical)
        guard product == .gemma4_12b, prompt >= 0, prompt < limit else { return nil }
        let first = permitsMappedReplacement && physical >= 32 << 30 ? 12_288 : 8_192
        let minimum = prompt == 0 ? min(8_192, limit) : prompt + min(max(completion, 1), limit - prompt)
        let target = prompt == 0 ? min(limit, EngineModelDescriptor.defaultGGUFContext)
            : initialSize(minimum: max(first, minimum + 1_024), preferred: limit)
        return reserve(target, minimum: minimum, cold: true, budget: budget, normalPressure: normalPressure,
                       declined: { fputs("[kv] declined gemma-start \($0)\n", stderr) })
    }

    /// A text session may be smaller than a later image prompt. Count the
    /// actual token cells after mtmd tokenization. Keep the old context live
    /// and charged, with the same 32K ceiling used for a first image.
    func growGemmaMedia(prompt: Int, completion: Int, current: Int, budget: LiveMemoryBudget = .shared,
                        normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal,
                        install: (Int) throws -> Void) throws {
        let limit = min(native, EngineModelDescriptor.defaultGGUFContext)
        guard adaptive, product == .gemma4_12b, current > 0, current < limit,
              prompt > 0, prompt < limit else { return }
        let needed = prompt + min(max(completion, 1), limit - prompt)
        guard needed > current else { return }
        let target = initialSize(minimum: needed, preferred: limit)
        guard let (size, hold) = reserve(target, replacing: current, budget: budget, normalPressure: normalPressure,
                                         declined: { fputs("[kv] declined gemma-media \($0)\n", stderr) })
        else { return }
        defer { hold.release() }
        try Task.checkCancellation()
        do {
            try install(size)
        } catch LlamaBackendError.contextCreationFailed {
            // The old allocation can still answer a shorter request. The
            // caller validates the prompt against the live window below.
            fputs("[kv] gemma-media allocation failed positions=\(size)\n", stderr)
        }
    }

    /// The app can shorten the prompt after either failure. Distinguish
    /// a failed handoff from a request exceeding the configured ceiling.
    func overflowMessage(prompt: Int, media: Bool, ceiling: Int) -> String {
        let limit = media ? min(ceiling, EngineModelDescriptor.defaultGGUFContext) : ceiling
        if adaptive, product == .gemma4_12b, prompt < limit {
            return LlamaBackendError.memoryUnavailable.description
        }
        return "effective prompt exceeds the configured context"
    }

    /// A cold adaptive load may fall back from 64K. Charge the actual
    /// initial precision and draft, including a possible switch to FP16 for
    /// media. A failed larger request never grants this one. Gemma has its
    /// own first window (`reserveGemmaStart`).
    static func reserveBaseline(_ descriptor: EngineModelDescriptor, positions: Int, prompt: Int,
                                completion: Int, precision: EngineKVCacheType, useDraft: Bool,
                                budget: LiveMemoryBudget = .shared,
                                normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal)
        -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
        guard let product = descriptor.product, product != .gemma4_12b,
              positions <= EngineModelDescriptor.defaultGGUFContext, prompt >= 0, prompt < positions,
              case .gguf(let metadata) = descriptor.format, !useDraft || metadata.hasMTP else { return nil }
        let options = EngineLoadOptions(kvCacheType: precision, draftDecoding: useDraft ? .automatic : .off)
        guard let layout = Self(descriptor, options: options) else { return nil }
        let minimum = prompt == 0 ? min(8_192, positions) : prompt + min(max(completion, 1), positions - prompt)
        if let allocation = layout.reserve(positions, minimum: minimum, cold: true,
                                           budget: budget, normalPressure: normalPressure) {
            return allocation
        }
        // The cold mapped allowance can fit a small request even if the
        // normal RAM lower bound and the full baseline both failed.
        let small = layout.initialSize(minimum: minimum, preferred: positions)
        guard small < positions, precision != .f16 else { return nil }
        return layout.reserve(small, cold: true, budget: budget, normalPressure: normalPressure)
    }

    /// A pending Swift-Qwen4 checkpoint is optional. After mapping the
    /// weights, admit the entire first window or release the slot before
    /// trying a smaller window. No change to live context replacement.
    func reserveText(_ preferred: Int, minimum: Int, replacing current: Int?,
                     checkpoint: inout LlamaRecurrentCheckpoint?,
                     budget: LiveMemoryBudget = .shared,
                     normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal,
                     declined: (String) -> Void = { _ in })
        -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
        if current == nil, product == .swiftQwen4, checkpoint != nil {
            if let full = reserve(preferred, cold: true, budget: budget, normalPressure: normalPressure) {
                return full
            }
            checkpoint = nil
        }
        return reserve(preferred, minimum: minimum, cold: current == nil, replacing: current,
                       budget: budget, normalPressure: normalPressure, declined: declined)
    }

    /// The one window of a load that never grows, charged before it is
    /// allocated. A requested size is admitted whole or refused. Muse's
    /// default one may halve, down to 8K, where memory requires it: the
    /// loaded model reports what it got (`EngineModelTraits.maxContext`).
    func reserveFixed(_ positions: Int, requested: Bool, budget: LiveMemoryBudget = .shared,
                      normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal,
                      declined: (String) -> Void = { _ in })
        -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
        var size = positions
        while true {
            if let allocation = reserve(size, cold: true, budget: budget, normalPressure: normalPressure,
                                        declined: declined) {
                return allocation
            }
            guard product == .museGlimmer30B, !requested, size > 8_192 else { return nil }
            size = max(8_192, size / 2)
        }
    }

    /// The existing KV and resident model already appear in both readings.
    /// Also reserve scratch, recurrent state, and the MTP graph where present.
    /// A machine may have room for the request but not the next doubling.
    /// Pick a smaller aligned context in that case. The actual draw is still atomic.
    func reserve(_ preferred: Int, minimum: Int? = nil, cold: Bool = false, replacing: Int? = nil,
                 budget: LiveMemoryBudget = .shared,
                 normalPressure: () -> Bool = LlamaKVCapacity.pressureIsNormal,
                 declined: (String) -> Void = { _ in })
        -> (positions: Int, reservation: LiveMemoryBudget.Reservation)? {
        let report = budget.capacityReport(basis: .includingFileCache)
        let qwen = compact
        let scratch: UInt64 = qwen ? (preferred <= 65_536 ? qwenStartup : 1_024 << 20)
            : (product == .swiftQwen4 ? 2_048 << 20 : 1_024 << 20)
        let required = minimum ?? preferred
        func reject(_ reason: String) -> (Int, LiveMemoryBudget.Reservation)? {
            let snap = report.snapshot
            declined("reason=\(reason) format=\(precision.rawValue) minimum=\(required) preferred=\(preferred)"
                     + " row=\(compact ? packedRow : row) storage=\(stateBytes(preferred)) scratch=\(scratch) ram=\(report.ram) metal=\(report.metal ?? 0)"
                     + " pending=\(report.pending) pressure=\(snap.pressure) swap=\(snap.swapUsed)"
                     + " compressed=\(snap.compressed) allocated=\(snap.gpuCurrentAllocated ?? 0)"
                     + " free=\(snap.free) fileLower=\(snap.inactiveFileBackedLowerBound)"
                     + " reclaimable=\(snap.availableIncludingFileCache) external=\(snap.external)"
                     + " active=\(snap.active) wired=\(snap.wired) cold=\(cold)")
            return nil
        }
        guard report.snapshot.physical >= (product.minimumPhysicalMemory ?? 0),
              required > 0, preferred >= required, preferred <= ceiling(physical: report.snapshot.physical)
            else { return reject("ceiling") }
        guard normalPressure(), report.snapshot.pressure == .normal else { return reject("pressure") }
        guard let metal = report.metal else { return reject("no-metal-budget") }
        let available = min(report.ram, metal)
        if cold, product != .gemma4_12b, precision != .f16 || product == .museGlimmer30B,
           stateBytes(preferred) + scratch > available {
            let baseline = UInt64(EngineModelDescriptor.defaultGGUFContext) * initialRow + (qwen ? qwenStartup : scratch)
            let request = stateBytes(preferred) + scratch
            // Muse keeps all 52 layers at full length, so 32K at Q8 needs
            // 1,912 MiB + 64 KiB (with rotation matrices) and 16K at FP16
            // 1,856 MiB, above the generic mapped allowance. The budget still
            // caps the estimate at 2 GiB.
            let mappedLimit: UInt64 = product == .museGlimmer30B ? baseline : 1_600 << 20
            if let reservation = budget.reserveInitialContext(request, baseline: baseline, mappedGGUF: true,
                                                              mappedLimit: mappedLimit) {
                return (preferred, reservation)
            }
        }
        let fixedCost = scratch + compactOverhead + fixedStateOverhead
        let aligned = available > fixedCost ? Int((available - fixedCost) / packedRow) / 4_096 * 4_096 : 0
        let positions = stateBytes(preferred) + scratch <= available ? preferred : min(preferred, aligned)
        if positions < required, cold, product == .gemma4_12b {
            // On a cold mmap active file pages can hide all reclaimable
            // memory. Re-use the governor's bounded startup allowance.
            // Never apply it during a resize.
            let size = initialSize(minimum: required, preferred: preferred)
            let baseline = UInt64(EngineModelDescriptor.defaultGGUFContext) * initialRow
                + Self.gemmaLocalBytes(native, precision: .f16) + scratch
            // R4 needs 1,632 MiB at 8K, above the generic mapped allowance.
            // Keep this provision inside its compact 32K (2,016 MiB) budget.
            // A tiny first turn can otherwise fall straight to 4K even
            // though either 12K or 8K fits the same cold allocation checks.
            let fileRoom = permitsMappedReplacement && report.snapshot.physical >= 32 << 30
                && preferred == 12_288 && size < preferred
            if fileRoom || (size >= 8_192 && preferred == size + 4_096) {
                for choice in stride(from: preferred, to: size, by: -4_096) {
                    if let hold = budget.reserveInitialContext(stateBytes(choice) + scratch, baseline: baseline,
                                                               mappedGGUF: true, mappedLimit: baseline) {
                        return (choice, hold)
                    }
                }
            }
            if let hold = budget.reserveInitialContext(stateBytes(size) + scratch, baseline: baseline,
                                                       mappedGGUF: true, mappedLimit: baseline) {
                return (size, hold)
            }
        }
        if positions < required, !cold, permitsMappedReplacement,
           let current = replacing, current > 0, current < required,
           required <= EngineModelDescriptor.defaultGGUFContext {
            let size = initialSize(minimum: required, preferred: preferred)
            let baseline = stateBytes(EngineModelDescriptor.defaultGGUFContext) + scratch
            // fixed includes a full graph allowance for the old context.
            // The new context needs its own KV and scratch during handoff.
            if let hold = budget.reserveMappedReplacement(
                stateBytes(size) + scratch, baseline: baseline, currentKV: stateBytes(current),
                residentBase: fixed + ProductWeights.gemmaR4Vision.sizeBytes,
                mappedBytes: ProductWeights.gemmaR4.sizeBytes, normalPressure: normalPressure) {
                return (size, hold)
            }
        }
        guard positions >= required else { return reject(report.ram <= metal ? "ram" : "metal") }
        guard let reservation = budget.reserve(stateBytes(positions) + scratch, for: .prefixCache,
                                               basis: .includingFileCache, gpuResident: true)
            else { return reject("reservation-changed") }
        return (positions, reservation)
    }

    struct RollingPlan {
        let limit: Int
        let hot: Int
        let batch: Int
        let bytes: UInt64
    }

    func rollingPlans(minimum: Int, physical: UInt64) -> [RollingPlan] {
        let cap = ceiling(physical: physical)
        guard compact, minimum > 32_768, minimum <= cap else { return [] }
        let limit = min(cap, max(65_536, (minimum + 32_767) / 32_768 * 32_768))
        let key = visits * 64
        // Graph buffers for the pair grew from 176 MiB at 131K to
        // 422 MiB at 320K. Beyond that allow 1536 bytes per extra row.
        let graphGrowth = UInt64(max(0, limit - 327_680)) * 1_536
        let overhead = compactOverhead + UInt64(limit) * (key + 128) + qwenStartup + graphGrowth
        // The split must leave the rollback tail (draft limit + 1)
        // together. A four-token microbatch can abort inside llama.cpp.
        return [(32_768, 32), (24_576, 16), (8_192, 16), (16_384, 8), (8_192, 8)].compactMap { hot, batch in
            let rows = hot + batch * 2_048
            guard batch > LlamaBackend.draftLimit + 1, rows < limit else { return nil }
            return RollingPlan(limit: limit, hot: hot, batch: batch,
                               bytes: overhead + UInt64(rows) * (packedRow - key))
        }
    }

    func rolling(minimum: Int, cold: Bool, scope: UUID, budget: LiveMemoryBudget = .shared)
        -> (QwenRollingStore, LiveMemoryBudget.Reservation)? {
        guard compact, Self.pressureIsNormal() else { return nil }
        let baseline = UInt64(EngineModelDescriptor.defaultGGUFContext) * initialRow + qwenStartup
        for plan in rollingPlans(minimum: minimum, physical: budget.snapshot().physical) {
            let ordinary = budget.reserve(plan.bytes, for: .prefixCache, basis: .includingFileCache, gpuResident: true)
            guard let hold = ordinary ?? (cold ? budget.reserveInitialContext(plan.bytes, baseline: baseline, mappedGGUF: true) : nil)
            else { continue }
            if let store = QwenRollingStore(scope: scope, hot: plan.hot, batch: plan.batch,
                                            positions: plan.limit, precision: precision) {
                return (store, hold)
            }
            hold.release()
        }
        return nil
    }

    /// On the smallest supported Swift-Qwen4 Mac leave room for demand-paged
    /// embeddings. Keep the 64K chat ceiling and grow between turns.
    func swiftStart(prompt: Int, completion: Int, ceiling: Int, physical: UInt64) -> Int? {
        if product == .k2Horizon_3_7b, adaptive, prompt > 0, prompt < ceiling {
            let minimum = prompt + min(max(1, completion), ceiling - prompt)
            return initialSize(minimum: max(8_192, minimum), preferred: ceiling)
        }
        guard product == .swiftQwen4, adaptive, preferredTextWindow != nil,
              physical == 32 << 30, visits == 10, precision == .q8_0,
              prompt > 0, prompt < ceiling else { return nil }
        let minimum = prompt + min(max(1, completion), ceiling - prompt)
        return initialSize(minimum: max(8_192, minimum), preferred: ceiling)
    }

    /// Reserve just the requested window on the first turn. Later growth
    /// keeps slack to avoid repeatedly replaying the same long prefix.
    func initialSize(minimum: Int, preferred: Int) -> Int {
        min(preferred, ((minimum - 1) / 4_096 + 1) * 4_096)
    }

    static func bytesPerPosition(product: EngineProductSlot, draft: Bool,
                                 precision: EngineKVCacheType = .f16) -> UInt64 {
        switch product {
        case .minicpm5_15b:
            // Every layer stores K and V with two 128-wide heads.
            return precision.bytes(f16Bytes: 28 * 2 * 128 * 2 * 2)
        case .gemma4_12b:
            // Eight global layers have one 512-wide KV head. The forty
            // local layers stop growing after gemmaWindow + physicalBatch.
            return precision.bytes(f16Bytes: 8 * 512 * 2 * 2)
        case .swiftQwen4:
            // Ten full-attention layers plus the optional MTP layer. Each
            // also caches a raw and a pooled f16 index key, with no index V.
            let attention: UInt64 = 2 * 256 * 2 * 2
            let index: UInt64 = 2 * 128 * 2
            return (draft ? 11 : 10) * (precision.bytes(f16Bytes: attention) + index)
        case .k2Horizon_3_7b:
            // 36 full-attention layers, 8 KV heads, 128 head_dim.
            return precision.bytes(f16Bytes: 36 * 8 * 128 * 2 * 2)
        case .museGlimmer30B:
            // Two 128-wide KV heads on all 52 layers. The context keeps
            // every position of the 39 sliding-window layers as well as the
            // 13 global ones (`swa_full`), so none of them stops growing.
            return precision.bytes(f16Bytes: 52 * 2 * 128 * 2 * 2)
        }
    }

    /// At first load the budget may not have received a dispatch pressure
    /// event yet. Require a fresh normal reading as well as budget admission.
    static func pressureIsNormal() -> Bool {
        var level: Int32 = 0
        var size = MemoryLayout.size(ofValue: level)
        return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0
            && size == MemoryLayout.size(ofValue: level) && level == 1
    }
}

extension EngineModelDescriptor {
    /// Planning only. The actor must still admit each growth using live memory.
    public func textContextCeiling(options: EngineLoadOptions, physicalMemory: UInt64) -> Int? {
        if let product, let floor = product.minimumPhysicalMemory, physicalMemory < floor { return nil }
        let resolved = LlamaKVCapacity.resolved(self, options: options, physical: physicalMemory)
        return LlamaKVCapacity.automatic(self, options: resolved)?.ceiling(physical: physicalMemory)
    }
}
