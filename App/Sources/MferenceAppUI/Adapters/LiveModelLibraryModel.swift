import Foundation
import MferenceAppCore
import Observation

/// `ModelLibraryModel` over U2's `ModelLibrary`, `DownloadManager`,
/// `MemoryFit` and `AppSettings`. Views see values only.
///
/// A download or install starts only through `download(_:)` or `resume(_:)`,
/// which the library view calls from its approval dialog; each one carries a
/// `DownloadApproval` (GGUF models) or `NativeInstallApproval` (native
/// models) for the pinned source. Offline mode and the memory gate still
/// refuse inside `DownloadManager` and `NativeInstallManager`.
@Observable
public final class LiveModelLibraryModel: ModelLibraryModel {
    @ObservationIgnored private let library: ModelLibrary
    @ObservationIgnored private let settings: AppSettings
    @ObservationIgnored private let downloads: DownloadManager?
    @ObservationIgnored private let freeDisk: () -> Int64?

    public init(library: ModelLibrary, settings: AppSettings, downloads: DownloadManager?,
                freeDisk: (() -> Int64?)? = nil) {
        self.library = library
        self.settings = settings
        self.downloads = downloads
        // Free space where downloads go; unknown without a download manager
        // (nothing else is probed).
        let destination = downloads?.destination
        self.freeDisk = freeDisk ?? {
            destination.flatMap(DownloadManager.availableCapacity).map { Int64(clamping: $0) }
        }
    }

    public var machine: MachineSummary {
        MachineSummary(chipName: library.chipName ?? "",
                       physicalMemoryBytes: library.memoryFit.physicalMemory,
                       freeDiskBytes: freeDisk())
    }

    public var entries: [ModelEntry] {
        library.rows.map(Self.entry)
    }

    public var defaultModelID: String {
        get { settings.defaultModel.modelID }
        set {
            guard let model = AppModel(modelID: newValue), model.isCurrent,
                  library.memoryFit.isOffered(model) else { return }
            settings.defaultModel = model
        }
    }

    public var idleUnloadMinutes: Int {
        get { settings.idleUnloadMinutes }
        set { settings.idleUnloadMinutes = newValue }
    }

    /// Called by the approval dialog only: downloads a GGUF model, or
    /// installs a native one.
    public func download(_ id: String) {
        guard let model = AppModel(modelID: id) else { return }
        if let source = library.downloadSource(for: model) {
            library.startDownload(DownloadApproval(confirming: source))
        } else if let source = library.installSource(for: model) {
            library.startInstall(NativeInstallApproval(confirming: source))
        }
    }

    public func pause(_ id: String) {
        guard let model = AppModel(modelID: id) else { return }
        library.pauseDownload(model)
    }

    /// Continues a paused download the person approved earlier.
    public func resume(_ id: String) {
        download(id)
    }

    /// Retry after a load failure. Never starts or continues a download.
    public func retryLoad(_ id: String) {
        guard let model = AppModel(modelID: id) else { return }
        library.retryLoad(model)
    }

    /// Called by the approval dialog (the library's or the chat's offer) only.
    public func downloadImageUnderstanding(_ id: String) {
        guard let model = AppModel(modelID: id), let source = library.imageUnderstandingSource(for: model) else {
            return
        }
        library.startImageUnderstandingDownload(DownloadApproval(confirming: source))
    }

    public func pauseImageUnderstanding(_ id: String) {
        guard let model = AppModel(modelID: id) else { return }
        library.pauseImageUnderstanding(model)
    }

    public func removeImageUnderstanding(_ id: String) {
        guard let model = AppModel(modelID: id) else { return }
        library.removeImageUnderstanding(model)
    }

    public func cancelDownload(_ id: String) {
        guard let model = AppModel(modelID: id) else { return }
        library.discardDownload(model)
    }

    /// "Add a model file": validates the GGUF against the pinned files of
    /// every model the app downloads (either part of a split one such as
    /// Qwen 4's), copies it into ~/llm-models/gguf (atomic rename; the
    /// original stays where it is) and refreshes the catalog.
    public func addModelFile(at url: URL) async throws {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        try await library.importModelFile(at: url)
    }

    // MARK: Mapping

    static func entry(_ row: ModelLibraryRow) -> ModelEntry {
        ModelEntry(id: row.model.modelID,
                   productName: row.model.name,
                   variantName: variantName(row.model),
                   summary: row.model.summary,
                   engineName: row.model.engineLabel,
                   formatDetail: formatDetail(row.model),
                   licence: row.licence,
                   sizeBytes: row.sizeBytes > 0 ? Int64(clamping: row.sizeBytes) : nil,
                   location: row.location?.path,
                   isRecommended: row.model.group == .recommended,
                   state: state(row),
                   fit: fit(row),
                   imageUnderstanding: row.imageUnderstanding.map(imageUnderstanding),
                   downloadBytes: row.downloadBytes.map { Int64(clamping: $0) },
                   checkingSplit: row.model == .swiftQwen4 && row.state == .verifying,
                   hasSplitTransfer: row.hasSplitTransfer,
                   installsNatively: row.isNativeInstall,
                   hasSavedInstall: row.hasSavedInstall,
                   unusableReason: unusableReason(row))
    }

    /// The reason an install the engine found cannot be used (`UnusableInstall`).
    static func unusableReason(_ row: ModelLibraryRow) -> String? {
        guard case .notInstalled(let reason) = row.state, UnusableInstall.isUnusable(reason) else { return nil }
        return reason
    }

    static func imageUnderstanding(_ addOn: ImageUnderstandingRow) -> ImageUnderstandingEntry {
        let row = ModelLibraryRow(model: .gemma4_12b, state: addOn.state, sizeBytes: addOn.sizeBytes,
                                  isDefault: false, fit: .fits)
        return ImageUnderstandingEntry(state: state(row), sizeBytes: Int64(clamping: addOn.sizeBytes),
                                       externalLocation: addOn.isRemovable ? nil : addOn.location?.path)
    }

    static func state(_ row: ModelLibraryRow) -> ModelEntryState {
        switch row.state {
        case .installed:
            switch row.availability {
            case .loaded?: .loaded
            case .loading?: .loading
            default: row.loadFailure.map(ModelEntryState.loadFailed) ?? .ready
            }
        case .downloading(_, let received, let total):
            .downloading(TransferProgress(completedBytes: Int64(clamping: received), totalBytes: Int64(clamping: total)))
        case .paused(_, let received, let total):
            .paused(TransferProgress(completedBytes: Int64(clamping: received), totalBytes: Int64(clamping: total)))
        case .verifying:
            .downloading(TransferProgress(completedBytes: Int64(clamping: row.sizeBytes),
                                          totalBytes: Int64(clamping: row.sizeBytes)))
        case .failed(let message):
            .downloadFailed(message)
        case .downloadable, .notInstalled, .notOffered:
            .notInstalled
        }
    }

    static func fit(_ row: ModelLibraryRow) -> MemoryFitVerdict {
        if case .notOffered(let reason) = row.state { return .tooLarge(reason) }
        // Neither downloadable nor installable here (an install the engine
        // found but skipped): not offered, so no row shows a Download button
        // that could not start anything. The chat picker keeps the reason.
        // One it cannot use but may install again keeps the usual offer.
        if case .notInstalled(let reason) = row.state, !row.model.isCurrent,
           !(UnusableInstall.isUnusable(reason) && row.isNativeInstall) {
            return .tooLarge(reason)
        }
        switch row.fit {
        case .tooLarge: return .tooLarge(MemoryFit.tooLargeReason)
        case .fits, .tight:
            return row.model.isCurrent && row.model != .gemma4_12b && row.state != .installed
                ? .offerWithApproval : .fits
        }
    }

    static func variantName(_ model: AppModel) -> String {
        switch model {
        case .quick: "Qwen3.5 4B"
        case .deep: "Qwen3.8 27B"
        case .bonsai27b: "Ternary Qwen3.8 27B"
        case .inkling2Mini: "Looped MoE"
        case .gemma4_12b: "12B"
        case .qwen4, .swiftQwen4: "35B-A3B"
        case .minicpm5: "2B"
        case .minicpm5_1b: "1B"
        case .minicpm5_15b: "15B-A2.5B"
        case .maple, .apple: ""
        }
    }

    static func formatDetail(_ model: AppModel) -> String {
        switch model {
        case .quick: "Unsloth UD-Q4_K_XL"
        case .deep: "ISTA GSQ-RCO IQ3_S with MTP"
        case .bonsai27b: "PrismML ternary Q2_0 with MTP"
        case .inkling2Mini: "Mference install of Unsloth UD-Q4_K_XL"
        case .gemma4_12b: "Mference v2 R4 · Q4_K_M"
        case .swiftQwen4: "Swift IQ2_S, two files"
        case .qwen4: "Unsloth UD-IQ3_S with MTP, two files"
        case .minicpm5: "Mference install, 4-bit"
        case .minicpm5_1b: "Mference install, 4-bit"
        case .minicpm5_15b: "bartowski imatrix Q4_K_M"
        case .maple: "Mference install, 2-bit"
        case .apple: "Built into macOS"
        }
    }
}
