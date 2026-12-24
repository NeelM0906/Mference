import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import Observation

/// Use the live catalog metadata and pinned sizes with scripted UI states.
@Observable
final class FixtureModelLibrary: ModelLibraryModel {
    var machine: MachineSummary
    var entries: [ModelEntry]
    var defaultModelID = AppModel.gemma4_12b.modelID
    var idleUnloadMinutes = 10
    private(set) var downloads: [String] = []
    private(set) var paused: [String] = []

    static let gigabyte: Int64 = 1_000_000_000

    static let swiftBytes = Int64(DownloadSource.product[.swiftQwen4]!.totalBytes)
    static let miniBytes = Int64(DownloadSource.product[.minicpm5_15b]!.totalBytes)

    init(memoryGB: UInt64 = 32, freeDiskGB: Int64 = 582, gemma: ModelEntryState = .loaded,
         mini: ModelEntryState = .ready,
         swift: ModelEntryState = .downloading(TransferProgress(completedBytes: 4_600_000_000,
                                                               totalBytes: FixtureModelLibrary.swiftBytes))) {
        let bytes = memoryGB << 30
        machine = MachineSummary(chipName: "Apple M1 Max", physicalMemoryBytes: bytes,
                                 freeDiskBytes: freeDiskGB * Self.gigabyte)
        let memory = MemoryFit(physicalMemory: bytes)
        func row(_ model: AppModel, state: ModelEntryState) -> ModelEntry {
            let size = DownloadSource.product[model]!.totalBytes
            var row = LiveModelLibraryModel.entry(ModelLibraryRow(
                model: model, state: .downloadable, sizeBytes: size,
                isDefault: model == .gemma4_12b, fit: memory.verdict(for: model, sizeBytes: size)))
            row.state = state
            if model == .gemma4_12b, state.isInstalled {
                row.imageUnderstanding = ImageUnderstandingEntry(state: .ready,
                    sizeBytes: Int64(DownloadSource.gemmaImageUnderstanding.sizeBytes))
            }
            return row
        }
        entries = [row(.gemma4_12b, state: gemma), row(.minicpm5_15b, state: mini), row(.swiftQwen4, state: swift)]
    }

    private(set) var imageDownloads: [String] = []
    private(set) var imageRemovals: [String] = []

    func downloadImageUnderstanding(_ id: String) { imageDownloads.append(id) }
    func removeImageUnderstanding(_ id: String) { imageRemovals.append(id) }

    func download(_ id: String) {
        downloads.append(id)
        update(id) { $0.state = .downloading(TransferProgress(completedBytes: 0, totalBytes: $0.sizeBytes)) }
    }

    func pause(_ id: String) {
        paused.append(id)
        update(id) { if let progress = $0.state.transfer { $0.state = .paused(progress) } }
    }

    func resume(_ id: String) {
        update(id) { if let progress = $0.state.transfer { $0.state = .downloading(progress) } }
    }

    func cancelDownload(_ id: String) {
        update(id) { $0.state = .notInstalled }
    }

    private(set) var loadRetries: [String] = []
    func retryLoad(_ id: String) { loadRetries.append(id) }

    private(set) var addedFiles: [URL] = []
    func addModelFile(at url: URL) async throws { addedFiles.append(url) }

    private func update(_ id: String, _ change: (inout ModelEntry) -> Void) {
        guard let index = entries.firstIndex(where: { $0.id == id }) else { return }
        change(&entries[index])
    }
}

@Observable
final class FixtureMemory: MemoryListModel {
    var lastError: String?
    func setEnabled(_ id: UUID, _ enabled: Bool) {
        if let index = memories.firstIndex(where: { $0.id == id }) { memories[index].isEnabled = enabled }
    }
    var memories: [MemoryEntry] = [
        MemoryEntry(id: UUID(), text: "Prefers short, friendly replies at work", source: "Learned from 14 sent emails"),
        MemoryEntry(id: UUID(), text: "Dentist is Northside Dental", source: "From Mail, Sep 14"),
        MemoryEntry(id: UUID(), text: "Partner: Lena · planning Lisbon in October", source: "From chat, Sep 10"),
    ] + (1...9).map { MemoryEntry(id: UUID(), text: "Fixture memory \($0)", source: "From chat") }

    func add(_ text: String) { memories.insert(MemoryEntry(id: UUID(), text: text, source: "Added by you"), at: 0) }
    func update(_ id: UUID, text: String) {
        if let index = memories.firstIndex(where: { $0.id == id }) { memories[index].text = text }
    }
    func delete(_ id: UUID) { memories.removeAll { $0.id == id } }
}

@Observable
final class FixtureSettings: AppSettingsModel {
    var webSearchEnabled = false
    var offlineMode = false
    var blockRemoteMailContent = true
    var remindersSyncEnabled = false
    var useAppleModel = true
    var states: [ConnectionKind: ConnectionState] = [.appleMail: .connected, .appleCalendar: .notConnected]
    private(set) var connectRequests: [ConnectionKind] = []

    func connectionState(_ kind: ConnectionKind) -> ConnectionState { states[kind] ?? .notConnected }
    func connect(_ kind: ConnectionKind) { connectRequests.append(kind) }
}
