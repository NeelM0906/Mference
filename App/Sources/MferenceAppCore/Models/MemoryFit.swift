import Darwin
import Foundation

/// Whether a model fits this Mac's memory (spec 4.3, 4.3.2; decision L4).
///
/// The estimate is the engine's own for the pinned files
/// (`EngineService.runtimeResidentEstimate`), and otherwise the size on disk
/// plus headroom for the KV cache and runtime. It is checked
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
    /// its memory floor, or its download too large for this
    /// Mac's memory (the row is then hidden). nil when it is offered.
    public func missingModelReason(_ model: AppModel) -> String? {
        if let reason = notOfferedReason(model) { return reason }
        guard let size = DownloadSource.product[model]?.totalBytes else { return nil }
        return verdict(for: model, sizeBytes: size) == .tooLarge ? Self.tooLargeReason : nil
    }

    /// Headroom for KV cache and runtime over files the engine does not size.
    static func headroom(_ model: AppModel) -> UInt64 {
        switch model {
        case .gemma4_12b: 2_048 << 20
        case .minicpm5_15b: 1_536 << 20
        case .k2Horizon_3_7b: 1_024 << 20
        case .museGlimmer30B: 3_200 << 20
        default: 2_560 << 20
        }
    }

    /// Estimated resident bytes for `model` with `sizeBytes` on disk.
    public func estimatedResidentBytes(_ model: AppModel, sizeBytes: UInt64) -> UInt64 {
        if let runtime = EngineService.runtimeResidentEstimate(model, sizeBytes: sizeBytes) {
            return runtime
        }
        return sizeBytes + Self.headroom(model)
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
