import Foundation
import Observation

/// One row of the model library and of Settings > Models (mockups 08, 08b).
public struct ModelLibraryRow: Sendable, Hashable, Identifiable {
    public enum State: Sendable, Hashable {
        /// On this Mac and runnable.
        case installed
        /// Can be downloaded after the person approves.
        case downloadable
        case downloading(fraction: Double, receivedBytes: UInt64, totalBytes: UInt64)
        case paused(fraction: Double, receivedBytes: UInt64, totalBytes: UInt64)
        case verifying
        case failed(message: String)
        /// Not on this Mac and not downloadable from the app.
        case notInstalled(reason: String)
        /// Not offered on this Mac (its memory floor, L4).
        case notOffered(reason: String)
    }

    public let model: AppModel
    public var state: State
    /// On disk when installed, the download's size otherwise; 0 when unknown.
    public var sizeBytes: UInt64
    /// Expected remaining transfer for split files. The installed footprint stays in sizeBytes.
    public var downloadBytes: UInt64?
    public var hasSplitTransfer = false
    public var isDefault: Bool
    public var fit: MemoryFit.Verdict
    /// Licence of a downloadable model ("Apache 2.0"); nil when unknown.
    public var licence: String?
    /// The engine's state for an installed model (loaded, ready, loading,
    /// unloading); nil when not installed.
    public var availability: ModelAvailability?
    /// Install location; nil when not installed.
    public var location: URL?
    /// The engine's message when the last load of this installed model
    /// failed; cleared by the next successful load.
    public var loadFailure: String?
    /// Gemma’s image support. Nil for text-only products and on Macs
    /// where the corresponding model is unavailable due to memory.
    public var imageUnderstanding: ImageUnderstandingRow?

    public var id: String { model.modelID }

    /// "Mezzo · 12B".
    public var title: String {
        switch model {
        case .gemma4_12b: "\(model.name) · 12B"
        case .swiftQwen4: "Swift-Qwen4 · 35B-A3B"
        case .minicpm5_15b: "MiniCPM5 · 15B-A2.5B"
        case .k2Horizon_3_7b: "\(model.name) · 3.7B"
        case .museGlimmer30B: "\(model.name) · 30B"
        default: model.name
        }
    }

    /// The badge ("Installed · default", "Downloading · 62%", ...).
    public var badge: String {
        switch state {
        case .installed: isDefault ? "Installed · default" : "Installed"
        case .downloadable: "Not installed"
        case .downloading(let fraction, _, _): "Downloading · \(Int((fraction * 100).rounded(.down)))%"
        case .paused(let fraction, _, _): "Paused · \(Int((fraction * 100).rounded(.down)))%"
        case .verifying: "Checking"
        case .failed: "Download failed"
        case .notInstalled: "Not installed"
        case .notOffered: "Needs more memory"
        }
    }

    public init(model: AppModel, state: State, sizeBytes: UInt64, isDefault: Bool,
                fit: MemoryFit.Verdict, licence: String? = nil,
                availability: ModelAvailability? = nil, location: URL? = nil) {
        self.model = model
        self.state = state
        self.sizeBytes = sizeBytes
        self.isDefault = isDefault
        self.fit = fit
        self.licence = licence
        self.availability = availability
        self.location = location
    }
}

/// The encoder lets the model see pictures. Without it, the model receives
/// only the text recognized in each picture.
public struct ImageUnderstandingRow: Sendable, Hashable {
    /// `.installed`, `.downloadable`, a download's progress, or `.failed`.
    public var state: ModelLibraryRow.State
    /// On disk when installed, the download's size otherwise.
    public var sizeBytes: UInt64
    /// The installed projector the engine paired, when installed.
    public var location: URL?
    /// Only an optional download in the models folder is removable.
    public var isRemovable: Bool

    public init(state: ModelLibraryRow.State, sizeBytes: UInt64, location: URL? = nil, isRemovable: Bool = true) {
        self.state = state
        self.sizeBytes = sizeBytes
        self.location = location
        self.isRemovable = isRemovable
    }

    public static let title = "Image understanding"

    public var isInstalled: Bool { state == .installed }
}

/// The model library: installed or missing from the engine's catalog, sizes,
/// memory fit, and downloads through `DownloadManager` (spec 4.3, A3).
/// Downloads need the person's approval; this model never
/// starts one on its own.
@MainActor
@Observable
public final class ModelLibrary {
    public private(set) var rows: [ModelLibraryRow] = []
    public let memoryFit: MemoryFit
    /// "Apple M1 Max", when known.
    public let chipName: String?

    @ObservationIgnored private let engine: any EngineServicing
    @ObservationIgnored private let downloads: DownloadManager?
    @ObservationIgnored private let imageDownloads: DownloadManager?
    @ObservationIgnored private let settings: AppSettings
    @ObservationIgnored private var options: [ModelOption] = []
    @ObservationIgnored private var engineStatus = EngineServiceStatus.empty
    @ObservationIgnored private var disconnectedGemma: URL?
    @ObservationIgnored private var splitTransfers: [AppModel: Bool] = [:]
    @ObservationIgnored private var splitBytes: [AppModel: UInt64] = [:]
    /// The files `splitBytes` was quoted for; an approval names exactly these.
    @ObservationIgnored private var splitSources: [AppModel: DownloadSource] = [:]
    @ObservationIgnored private var downloadStates: [AppModel: DownloadState] = [:]
    @ObservationIgnored private var imageDownloadStates: [AppModel: DownloadState] = [:]

    public init(engine: any EngineServicing, downloads: DownloadManager?, imageDownloads: DownloadManager? = nil,
                settings: AppSettings,
                memoryFit: MemoryFit = MemoryFit(), chipName: String? = MemoryFit.chipName) {
        self.engine = engine
        self.downloads = downloads
        self.imageDownloads = imageDownloads
        self.settings = settings
        self.memoryFit = memoryFit
        self.chipName = chipName
    }

    public func row(for model: AppModel) -> ModelLibraryRow? { rows.first { $0.model == model } }

    /// "This Mac: Apple M1 Max, 32 GB memory."
    public var machineSummary: String {
        if let chipName { return "This Mac: \(chipName), \(memoryFit.memoryText) memory." }
        return "This Mac: \(memoryFit.memoryText) memory."
    }

    /// Follows the engine and the downloads; call from the
    /// view's `.task`.
    public func run() async {
        await refresh()
        let engine = self.engine
        let downloads = self.downloads
        let imageDownloads = self.imageDownloads
        // Three followers; all stop when the caller's task is cancelled.
        async let engineDone: Void = followEngine(engine.statusUpdates())
        async let downloadsDone: Void = followDownloads(await downloads?.updates())
        async let imagesDone: Void = followImageDownloads(await imageDownloads?.updates())
        _ = await (engineDone, downloadsDone, imagesDone)
    }

    private func followImageDownloads(_ updates: AsyncStream<[AppModel: DownloadState]>?) async {
        guard let updates else { return }
        for await states in updates {
            let changedInstall = states.contains { model, state in
                let installed: Bool = if case .installed = state { true } else { false }
                return installed != (row(for: model)?.imageUnderstanding?.isInstalled ?? false)
            }
            imageDownloadStates = states
            // Installed or removed: the engine's catalog pairs it now.
            if changedInstall { await refreshOptions() } else { rebuild() }
        }
    }

    private func followEngine(_ updates: AsyncStream<EngineServiceStatus>) async {
        for await _ in updates { await refreshOptions() }
    }

    private func followDownloads(_ updates: AsyncStream<[AppModel: DownloadState]>?) async {
        guard let updates else { return }
        for await states in updates {
            for (model, state) in states where downloads?.source(for: model)?.parts.isEmpty == false {
                switch state {
                case .downloading(let received, let total), .paused(let received, let total):
                    splitBytes[model] = total - min(received, total)
                case .verifying: break
                case .installed: splitBytes[model] = nil
                case .notStarted, .failed:
                    await quoteSplit(model)
                    splitTransfers[model] = await downloads?.hasSplitTransfer(model)
                }
            }
            downloadStates = states
            // A finished download: the engine's catalog has it now.
            let newlyInstalled = states.contains { model, state in
                if case .installed = state { return row(for: model)?.state != .installed }
                return false
            }
            if newlyInstalled { await refreshOptions() } else { rebuild() }
        }
    }

    public func refresh() async {
        if let downloads {
            for model in AppModel.engineModels where downloads.source(for: model) != nil {
                downloadStates[model] = await downloads.state(of: model)
                await quoteSplit(model)
                splitTransfers[model] = await downloads.hasSplitTransfer(model)
            }
        }
        if let imageDownloads {
            for model in AppModel.engineModels where imageDownloads.source(for: model) != nil {
                imageDownloadStates[model] = await imageDownloads.state(of: model)
            }
        }
        await refreshOptions()
    }

    private func quoteSplit(_ model: AppModel) async {
        let quote = await downloads?.splitQuote(for: model)
        splitBytes[model] = quote?.remaining
        splitSources[model] = quote?.source
    }

    private func refreshOptions() async {
        options = await engine.models()
        engineStatus = engine.status
        rebuild()
    }

    private func rebuild() {
        rows = AppModel.engineModels.map { model in
            let option = options.first { $0.model == model }
            let source = splitSources[model] ?? downloads?.source(for: model)
            let isInstalled: Bool = if case .notInstalled? = option?.availability { false } else { option != nil }
            let size = isInstalled ? (option?.sizeBytes ?? 0) : (source?.totalBytes ?? 0)
            let state: ModelLibraryRow.State
            if isInstalled {
                state = .installed
            } else if let reason = memoryFit.notOfferedReason(model) {
                state = .notOffered(reason: reason)
            } else if source != nil {
                state = Self.state(downloadStates[model] ?? .notStarted)
            } else if case .notInstalled(let reason)? = option?.availability {
                state = .notInstalled(reason: reason)
            } else {
                state = .notInstalled(reason: "Not installed on this Mac.")
            }
            let imageRow = imageUnderstandingRow(model, option: option)
            // The projector stays resident beside the model once it is used.
            let projector = (imageRow?.isInstalled ?? false) ? (imageRow?.sizeBytes ?? 0) : 0
            var row = ModelLibraryRow(model: model, state: state, sizeBytes: size,
                                   isDefault: settings.defaultModel == model,
                                   fit: memoryFit.verdict(for: model, sizeBytes: size, additionalBytes: projector),
                                   licence: source?.licence,
                                   availability: isInstalled ? option?.availability : nil,
                                   location: isInstalled ? option?.location : nil)
            if !isInstalled, let remaining = splitBytes[model] {
                row.downloadBytes = remaining
                row.hasSplitTransfer = splitTransfers[model] == true
            }
            if isInstalled, engineStatus.lastLoadFailureModel == model, option?.availability == .ready {
                row.loadFailure = engineStatus.lastLoadFailure
                if model == .gemma4_12b, let disconnectedGemma, option?.location == disconnectedGemma {
                    row.loadFailure = "\(model.name)’s files are unavailable. Reconnect the drive or restore \(model.name), then retry."
                }
            } else if model == .gemma4_12b {
                disconnectedGemma = nil
            }
            row.imageUnderstanding = imageRow
            return row
        }
    }

    /// Installed when the engine paired a projector with the model (or the
    /// download just finished); otherwise the add-on's download state.
    private func imageUnderstandingRow(_ model: AppModel, option: ModelOption?) -> ImageUnderstandingRow? {
        guard model.supportsImageUnderstanding, memoryFit.isOffered(model),
              let source = imageDownloads?.source(for: model) else { return nil }
        if option?.seesImages == true {
            let location = option?.imageUnderstandingLocation
            let inDestination = location.map { imageDownloads?.isInDestination($0) ?? false } ?? false
            return ImageUnderstandingRow(state: .installed,
                                         sizeBytes: option?.imageUnderstandingBytes ?? source.sizeBytes,
                                         location: location,
                                         isRemovable: inDestination)
        }
        let download = imageDownloadStates[model] ?? .notStarted
        if case .installed = download {
            return ImageUnderstandingRow(state: .installed, sizeBytes: source.sizeBytes)
        }
        return ImageUnderstandingRow(state: Self.state(download), sizeBytes: source.sizeBytes)
    }

    static func state(_ download: DownloadState) -> ModelLibraryRow.State {
        switch download {
        case .notStarted, .installed: .downloadable
        case .downloading(let received, let total):
            .downloading(fraction: download.fraction ?? 0, receivedBytes: received, totalBytes: total)
        case .paused(let received, let total):
            .paused(fraction: download.fraction ?? 0, receivedBytes: received, totalBytes: total)
        case .verifying: .verifying
        case .failed(let message): .failed(message: message)
        }
    }

    // MARK: Actions

    /// The approval dialog's facts for `model`: nil when it cannot download.
    public func downloadSource(for model: AppModel) -> DownloadSource? {
        guard memoryFit.isOffered(model) else { return nil }
        return splitSources[model] ?? downloads?.source(for: model)
    }

    /// Starts or continues an approved download; errors land in the row.
    /// Gemma's approval names the size of both its files, so its image
    /// encoder comes along unless it is here already.
    public func startDownload(_ approval: DownloadApproval) {
        guard let downloads else { return }
        let quote = splitBytes[approval.source.model]
        let resuming: Bool
        if case .paused? = downloadStates[approval.source.model] { resuming = true } else { resuming = false }
        Task { try? await downloads.download(approval, quotedBytes: quote, resuming: resuming) }
        let model = approval.source.model
        if let encoder = imageUnderstandingSource(for: model), row(for: model)?.imageUnderstanding?.isInstalled != true {
            startImageUnderstandingDownload(DownloadApproval(confirming: encoder))
        }
    }

    /// Adds a model file the person picked: validated against the pinned
    /// product files, copied into the downloads folder, then the engine's
    /// catalog is refreshed so the row shows it installed. The original is
    /// never moved or deleted.
    @discardableResult
    public func importModelFile(at url: URL) async throws -> AppModel {
        // The download manager's folder: ~/llm-models/gguf in the app, a
        // temporary directory in tests and previews.
        guard let downloads else { throw ModelImportError.file("model files cannot be added here") }
        let destination = downloads.destination
        let sources = AppModel.engineModels.compactMap { downloads.source(for: $0) }
            + AppModel.engineModels.compactMap { imageDownloads?.source(for: $0) }
        // A model Settings > Models does not offer here is refused before
        // anything is copied: no row would show the file, or remove it.
        let fit = memoryFit
        let model = try await ModelFileImporter(destination: destination, sources: sources,
                                                notOffered: { fit.missingModelReason($0) }).importFile(at: url)
        await downloads.refreshAfterSplitImport(model)
        await engine.refreshCatalog()
        if downloads.source(for: model)?.parts.isEmpty == false {
            splitTransfers[model] = await downloads.hasSplitTransfer(model)
            downloadStates[model] = await downloads.state(of: model)
            await quoteSplit(model)
        }
        await refreshOptions()
        return model
    }

    /// Retry after a failed load: loads an installed model again (the memory
    /// gate still applies; a local load needs no network, so offline mode
    /// does not block it). It never starts or continues a download: those
    /// go only through the approval paths (`startDownload`), so this is not a
    /// second way to fetch a model (L4). For anything not installed it does
    /// nothing.
    public func retryLoad(_ model: AppModel) {
        guard memoryFit.isOffered(model), let target = row(for: model), target.state == .installed else { return }
        let engine = self.engine
        if model == .gemma4_12b, target.loadFailure != nil, let file = target.location,
           let service = engine as? EngineService {
            let retry = Task {
                switch await service.retryGemma(at: file) {
                case .ready:
                    disconnectedGemma = nil
                case .missing:
                    disconnectedGemma = file
                    rebuild()
                    return
                case .superseded:
                    break
                }
                await refreshOptions()
            }
            // Watch only a later model choice. The requested load may legitimately
            // differ from the preference or the model that is already resident.
            withObservationTracking { _ = settings.lastChatModel } onChange: { retry.cancel() }
            return
        }
        Task {
            try? await engine.load(model)
            await refreshOptions()
        }
    }

    // MARK: Image understanding

    /// The approval dialog's facts for `model`'s image understanding: nil
    /// when it has none on this Mac.
    public func imageUnderstandingSource(for model: AppModel) -> DownloadSource? {
        guard model.supportsImageUnderstanding, memoryFit.isOffered(model) else { return nil }
        return imageDownloads?.source(for: model)
    }

    /// Starts or continues an approved image-understanding download.
    public func startImageUnderstandingDownload(_ approval: DownloadApproval) {
        guard let imageDownloads else { return }
        Task { try? await imageDownloads.download(approval) }
    }

    public func pauseImageUnderstanding(_ model: AppModel) {
        guard let imageDownloads else { return }
        Task { await imageDownloads.pause(model) }
    }

    /// Removes the add-on the engine paired (or the partial download).
    /// Pictures then reach the model as text again. A model already loaded
    /// keeps seeing until it is unloaded. A projector outside the Mference
    /// models folder is never deleted (`isRemovable` is false).
    public func removeImageUnderstanding(_ model: AppModel) {
        guard let imageDownloads,
              let addOn = row(for: model)?.imageUnderstanding, addOn.isRemovable else { return }
        let paired = addOn.location
        Task { try? await imageDownloads.remove(model, file: paired) }
    }

    /// Pauses a download, keeping what it saved.
    public func pauseDownload(_ model: AppModel) {
        guard let downloads else { return }
        Task { await downloads.pause(model) }
        pauseImageUnderstanding(model)
    }

    /// Stops a download and removes what it saved.
    public func discardDownload(_ model: AppModel) {
        guard let downloads else { return }
        let imageDownloads = self.imageDownloads
        Task {
            await downloads.discard(model)
            await imageDownloads?.discard(model)
        }
    }
}
