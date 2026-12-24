import Foundation
import MferenceAppCore
import Observation

// The values U1's Model library, Onboarding and Settings > Models views
// read. U2's ModelLibrary / DownloadManager / MemoryFit provide them through
// `ModelLibraryModel` (adapter owned by U2); views never see engine types.
// Proposal recorded in $APP/notes/shell.md.

/// Memory and disk capacity for the Mac hosting the library.
nonisolated public struct MachineSummary: Sendable, Hashable {
    /// "Apple M1 Max". Empty when unknown (the line then omits it).
    public var chipName: String
    public var physicalMemoryBytes: UInt64
    /// Free space on the volume that holds `~/llm-models`; nil when unknown.
    public var freeDiskBytes: Int64?

    public init(chipName: String, physicalMemoryBytes: UInt64, freeDiskBytes: Int64?) {
        self.chipName = chipName
        self.physicalMemoryBytes = physicalMemoryBytes
        self.freeDiskBytes = freeDiskBytes
    }

    /// Head room kept free beyond a download's size.
    public static let diskMarginBytes: Int64 = 2_000_000_000

    /// Whether a download of `bytes` fits with the margin. Unknown free space
    /// or an unknown size does not block (the download reports its own error).
    public func hasRoom(for bytes: Int64?) -> Bool {
        guard let free = freeDiskBytes, let bytes else { return true }
        return free >= bytes + Self.diskMarginBytes
    }
}

/// Progress of a download, in bytes.
nonisolated public struct TransferProgress: Sendable, Hashable {
    public var completedBytes: Int64
    public var totalBytes: Int64?

    public init(completedBytes: Int64, totalBytes: Int64?) {
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
    }

    public var fraction: Double? {
        guard let totalBytes, totalBytes > 0 else { return nil }
        return min(max(Double(completedBytes) / Double(totalBytes), 0), 1)
    }
}

/// Where a model stands on this Mac.
nonisolated public enum ModelEntryState: Sendable, Hashable {
    /// Resident in memory now.
    case loaded
    /// Installed, not resident.
    case ready
    /// Being loaded; loads cannot be interrupted (spec 4.3.1).
    case loading
    case downloading(TransferProgress)
    case paused(TransferProgress)
    case notInstalled
    /// Installed, but the last load failed; the message is shown as is.
    case loadFailed(String)
    /// The download failed; the message is shown as is. Not installed.
    case downloadFailed(String)

    public var isInstalled: Bool {
        switch self {
        case .loaded, .ready, .loading, .loadFailed: true
        case .downloading, .paused, .notInstalled, .downloadFailed: false
        }
    }

    public var transfer: TransferProgress? {
        switch self {
        case .downloading(let progress), .paused(let progress): progress
        default: nil
        }
    }
}

/// Whether a model fits this Mac (MemoryFit).
nonisolated public enum MemoryFitVerdict: Sendable, Hashable {
    case fits
    /// Offer the model for download after approval.
    case offerWithApproval
    /// Do not offer; the reason is shown.
    case tooLarge(String)
}

/// The state of the model's image encoder. Installed is `.ready`.
nonisolated public struct ImageUnderstandingEntry: Sendable, Hashable {
    public var state: ModelEntryState
    /// Installed size, or the download size before install.
    public var sizeBytes: Int64
    /// Where an installed projector the person added outside Mference's
    /// models folder is; the library shows it instead of Remove.
    public var externalLocation: String?

    public init(state: ModelEntryState, sizeBytes: Int64, externalLocation: String? = nil) {
        self.state = state
        self.sizeBytes = sizeBytes
        self.externalLocation = externalLocation
    }

    public static let title = "Image understanding"
    /// What it does, under the title.
    public static let summary = "Lets the model see pictures you attach. Until then it reads the text in them."
}

/// One model: a row of the library, a choice in onboarding.
nonisolated public struct ModelEntry: Sendable, Hashable, Identifiable {
    /// The exact engine catalog ID.
    public var id: String
    /// The model family name.
    public var productName: String
    /// The size or variant, if separate from the product name.
    public var variantName: String
    /// One line on what it is for.
    public var summary: String
    /// "llama.cpp" or "Mference". Shown only under Details (L2).
    public var engineName: String
    /// The format and quantization in this build.
    public var formatDetail: String
    public var licence: String?
    /// Installed size, or the download size before install.
    public var sizeBytes: Int64?
    /// Where the files are; nil before install.
    public var location: String?
    /// In the recommended group.
    public var isRecommended: Bool
    public var state: ModelEntryState
    public var fit: MemoryFitVerdict
    /// Image support for this model, when available on the current Mac.
    public var imageUnderstanding: ImageUnderstandingEntry?
    /// Expected transfer for a split download or native install.
    /// The size on disk after installation stays in sizeBytes.
    public var downloadBytes: Int64?
    public var checkingSplit: Bool
    public var hasSplitTransfer: Bool
    /// Installed by Mference's installer (a native model): a failed install
    /// resumes from what it saved, and the install checks the space it needs.
    public var installsNatively: Bool
    /// A failed native install left bytes it resumes from.
    public var hasSavedInstall: Bool
    /// An install on this Mac the app cannot use, and why ("Can’t use: it
    /// was installed at ..., then moved to ..."); nil otherwise (issue #9).
    public var unusableReason: String?

    public init(id: String, productName: String, variantName: String, summary: String,
                engineName: String, formatDetail: String, licence: String? = nil,
                sizeBytes: Int64?, location: String? = nil, isRecommended: Bool,
                state: ModelEntryState, fit: MemoryFitVerdict,
                imageUnderstanding: ImageUnderstandingEntry? = nil, downloadBytes: Int64? = nil,
                checkingSplit: Bool = false, hasSplitTransfer: Bool = false,
                installsNatively: Bool = false, hasSavedInstall: Bool = false, unusableReason: String? = nil) {
        self.id = id
        self.productName = productName
        self.variantName = variantName
        self.summary = summary
        self.engineName = engineName
        self.formatDetail = formatDetail
        self.licence = licence
        self.sizeBytes = sizeBytes
        self.location = location
        self.isRecommended = isRecommended
        self.state = state
        self.fit = fit
        self.imageUnderstanding = imageUnderstanding
        self.downloadBytes = downloadBytes
        self.checkingSplit = checkingSplit
        self.hasSplitTransfer = hasSplitTransfer
        self.installsNatively = installsNatively
        self.hasSavedInstall = hasSavedInstall
        self.unusableReason = unusableReason
    }

    /// The row offers "Reinstall…": the install it found cannot be used, and
    /// a fresh one can be made (`ModelLibrary.installSource`).
    public var offersReinstall: Bool { unusableReason != nil && installsNatively && state == .notInstalled }

    /// The product name with its optional variant.
    public var title: String {
        variantName.isEmpty ? productName : "\(productName) · \(variantName)"
    }

    /// Gemma and its image encoder are provided by the signed installer.
    public var isIncluded: Bool { id == AppModel.gemma4_12b.modelID }

    static let restoreGemmaInstructions = "To restore Gemma, quit Mference and open “Install Mference” from the disk image."

    /// An installed row counts files in use. Recovery counts only the files
    /// still needed. Optional models keep their own download sizes.
    var displayedFileBytes: Int64? {
        if !state.isInstalled, !isIncluded, !installsNatively, let downloadBytes { return downloadBytes }
        guard isIncluded, let sizeBytes else { return sizeBytes }
        let imageInstalled = imageUnderstanding?.state.isInstalled == true
        guard state.isInstalled == imageInstalled else { return sizeBytes }
        return sizeBytes + (imageUnderstanding?.sizeBytes ?? Int64(DownloadSource.gemmaImageUnderstanding.sizeBytes))
    }

    var includedImageStatus: String? {
        guard isIncluded, state.isInstalled else { return nil }
        let image = imageUnderstanding?.state
        return image == .ready || image == .loaded
            ? "Image support installed" : "Text only. " + ImageUnderstandingRow.restoreInstructions
    }

    var isSplit: Bool { id == AppModel.swiftQwen4.modelID && !installsNatively && downloadBytes != nil }

    var canDiscardSplit: Bool {
        guard isSplit, !checkingSplit else { return false }
        switch state {
        case .downloading, .paused: return true
        case .downloadFailed: return hasSplitTransfer
        default: return false
        }
    }

    /// A lone file reduces the quote. It still needs a full hash check.
    var splitStatus: String? {
        if checkingSplit { return "Checking local files…" }
        guard isSplit, let remaining = downloadBytes, !state.isInstalled, state.transfer == nil else { return nil }
        if remaining == 0 { return "Local files need verification." }
        if case .downloadFailed = state { return "Download incomplete." }
        guard state == .notInstalled, let source = DownloadSource.product[.swiftQwen4],
              let companion = source.parts.first else { return nil }
        if remaining == Int64(companion.sizeBytes) { return "Main file found. The companion file is missing." }
        if remaining == Int64(source.sizeBytes) { return "Companion file found. The main file is missing." }
        return nil
    }

    /// Every optional model still requires an explicit confirmation.
    public var installsWithoutApproval: Bool { false }

    /// Old IDs can still identify past replies in saved conversations.
    var isCurrent: Bool { AppModel(modelID: id)?.isCurrent == true }

    public func isOffered(on machine: MachineSummary) -> Bool {
        guard let model = AppModel(modelID: id), model.isCurrent else { return false }
        if case .tooLarge = fit { return false }
        return MemoryFit(physicalMemory: machine.physicalMemoryBytes).isOffered(model)
    }
}

/// An `addModelFile` error that points at a file the person can look at
/// ("Show in Finder"). U2's `ModelImportError` conforms in its adapter.
nonisolated public protocol FileRevealingError: Error {
    var fileToShow: URL? { get }
}

/// The model library as the views see it. U2 provides the live one.
@MainActor
public protocol ModelLibraryModel: AnyObject, Observable {
    var machine: MachineSummary { get }
    var entries: [ModelEntry] { get }
    /// Used for mail drafts and scanning, and as the next new chat's model.
    var defaultModelID: String { get set }
    /// Idle unload after this many minutes (L13: 10).
    var idleUnloadMinutes: Int { get set }
    /// Starts an optional download after the person approves it.
    func download(_ id: String)
    func pause(_ id: String)
    func resume(_ id: String)
    func cancelDownload(_ id: String)
    /// Loads an installed model again after a load failed.
    func retryLoad(_ id: String)
    /// Adds a model file the person picked (a GGUF on this Mac).
    func addModelFile(at url: URL) async throws
    /// Starts or continues the image-understanding download of model `id`,
    /// after the person approved it.
    func downloadImageUnderstanding(_ id: String)
    func pauseImageUnderstanding(_ id: String)
    /// Removes the add-on, or its partial download.
    func removeImageUnderstanding(_ id: String)
}

public extension ModelLibraryModel {
    func downloadImageUnderstanding(_ id: String) {}
    func pauseImageUnderstanding(_ id: String) {}
    func removeImageUnderstanding(_ id: String) {}
}

enum ModelFormat {
    static func bytes(_ value: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowedUnits = [.useGB, .useMB]
        return formatter.string(fromByteCount: value)
    }

    static func memory(_ value: UInt64) -> String {
        "\(Int((Double(value) / 1_073_741_824).rounded())) GB"
    }

    /// "This Mac: Apple M1 Max, 32 GB memory, 582 GB free."
    static func machineLine(_ machine: MachineSummary) -> String {
        var parts: [String] = []
        if !machine.chipName.isEmpty { parts.append(machine.chipName) }
        parts.append("\(memory(machine.physicalMemoryBytes)) memory")
        if let free = machine.freeDiskBytes { parts.append("\(bytes(free)) free") }
        return "This Mac: " + parts.joined(separator: ", ") + "."
    }

    /// "4.6 of 12.1 GB"
    static func transfer(_ progress: TransferProgress) -> String {
        guard let total = progress.totalBytes else { return bytes(progress.completedBytes) }
        return "\(bytes(progress.completedBytes)) of \(bytes(total))"
    }
}
