import Darwin
import Foundation

/// Whether a model fits this Mac's memory (spec 4.3, 4.3.2; decision L4).
///
/// The estimate is the runtime's own where it can size a model before
/// loading it (Inkling 2 Mini, `EngineService.runtimeResidentEstimate`);
/// for the others the engine has no footprint API yet (asked in
/// engine-asks.md), so it is the size on disk times the share that stays
/// resident, plus headroom for the KV cache and runtime. Either is checked
/// against three quarters of physical memory (the rest is the system's and
/// the app's). The margins are provisional until checkpoint C4 records
/// measured ones.
public struct MemoryFit: Sendable, Hashable {
    public enum Verdict: String, Sendable, Hashable {
        /// Runs comfortably next to the system and other apps.
        case fits
        /// Runs, but other apps may be pushed to swap; say so.
        case tight
        /// Do not offer or load it on this Mac.
        case tooLarge
    }

    public let physicalMemory: UInt64

    /// Deep is offered only on Macs with more than 16 GB (L4).
    public static let deepMinimumMemoryExclusive: UInt64 = 16 << 30

    public init(physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) {
        self.physicalMemory = physicalMemory
    }

    /// Whether the app offers `model` on this Mac at all.
    public func isOffered(_ model: AppModel) -> Bool {
        notOfferedReason(model) == nil
    }

    /// Why it is not offered, for the library row; the engine applies the
    /// same rule at load (`EngineService.memoryGateReason`).
    public func notOfferedReason(_ model: AppModel) -> String? {
        EngineService.memoryGateReason(model, physicalMemory: physicalMemory)
    }

    /// What a row says for a model too large for this Mac's memory.
    public static let tooLargeReason = "Needs more memory than this Mac has."

    /// Why Settings > Models does not offer a model that is not on this Mac:
    /// its memory floor, or its download or install too large for this
    /// Mac's memory (the row is then hidden). nil when it is offered.
    public func missingModelReason(_ model: AppModel) -> String? {
        if let reason = notOfferedReason(model) { return reason }
        guard let size = DownloadSource.product[model]?.totalBytes
                ?? NativeInstallSource.product[model]?.installedBytes else { return nil }
        return verdict(for: model, sizeBytes: size) == .tooLarge ? Self.tooLargeReason : nil
    }

    /// The share of the install that stays resident, and the headroom for
    /// KV cache and runtime, for the models the runtime does not size itself.
    /// Inkling 2 Mini's figure comes from the
    /// runtime (`EngineService.runtimeResidentEstimate`, following its expert
    /// residency plan); its row here is only a fallback.
    static func profile(_ model: AppModel) -> (residentShare: Double, headroom: UInt64) {
        switch model {
        // The engine sizes pinned installs directly. These conservative
        // fallbacks apply to incomplete descriptors.
        case .gemma4_12b: (1.0, 2_048 << 20)
        case .swiftQwen4: (1.0, 2_560 << 20)
        case .quick: (1.0, 1_536 << 20)
        case .deep: (1.0, 2_560 << 20)
        case .bonsai27b: (1.0, 2_560 << 20)
        case .inkling2Mini: (1.0, 2_048 << 20)
        // Part 1 of the two-part GGUF (the trunk and the MTP head, 61% of
        // the install) stays resident; part 2 holds only the per-layer token
        // embeddings, read a row per token.
        case .qwen4: (0.62, 2_560 << 20)
        // Fully resident; 28 layers with 2 KV heads of 128, about 0.9 GB of
        // KV at 32K, plus llama.cpp's compute buffers.
        case .minicpm5_15b: (1.0, 1_536 << 20)
        case .minicpm5: (1.0, 1_024 << 20)
        // Fully resident like the 2B; 24 layers of the same KV width, so a
        // little over half the 2B's KV at the same context.
        case .minicpm5_1b: (1.0, 768 << 20)
        case .maple: (1.0, 1_536 << 20)
        case .apple: (0, 0)
        }
    }

    /// Estimated resident bytes for `model` with `sizeBytes` on disk.
    public func estimatedResidentBytes(_ model: AppModel, sizeBytes: UInt64) -> UInt64 {
        if let runtime = EngineService.runtimeResidentEstimate(model, sizeBytes: sizeBytes,
                                                               physicalMemory: physicalMemory) {
            return runtime
        }
        let profile = Self.profile(model)
        return UInt64(Double(sizeBytes) * profile.residentShare) + profile.headroom
    }

    public func verdict(for model: AppModel, sizeBytes: UInt64, additionalBytes: UInt64 = 0) -> Verdict {
        guard isOffered(model) else { return .tooLarge }
        let need = Double(estimatedResidentBytes(model, sizeBytes: sizeBytes)) + Double(additionalBytes)
        let memory = Double(physicalMemory)
        if need <= memory * 0.75 { return .fits }
        if need <= memory * 0.9 { return .tight }
        return .tooLarge
    }

    /// Memory as the Mac's spec sheet says it ("32 GB").
    public var memoryText: String {
        "\(Int((Double(physicalMemory) / Double(1 << 30)).rounded())) GB"
    }

    /// The chip ("Apple M1 Max"), from the kernel; nil when unknown.
    public static var chipName: String? {
        var size = 0
        guard sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0) == 0 else { return nil }
        let name = String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        return name.isEmpty ? nil : name
    }
}
