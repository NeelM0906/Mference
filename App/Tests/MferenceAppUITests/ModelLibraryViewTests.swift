import Foundation
import MferenceAppCore
import MferenceDesign
@testable import MferenceAppUI
import SwiftUI
import Testing

@Suite struct ModelLibraryViewTests {
    @Test func memoryLimitedLibraryWithNoDownloads() throws {
        let library = FixtureModelLibrary(memoryGB: 8, gemma: .notInstalled, mini: .notInstalled, swift: .notInstalled)
        library.machine.chipName = "Apple M1"
        #expect(!ModelLibraryView.canRunChat(on: library.machine))
        #expect(ModelLibraryView.catalog(library.entries, on: library.machine).isEmpty)
        #expect(ModelLibraryView.downloadable(library.entries, on: library.machine).isEmpty)
        try Snapshot.render(ModelLibraryView(library: library), name: "library-limited",
                            canvas: CGSize(width: 960, height: 360))
        #expect(library.downloads.isEmpty)

        // Already installed files stay visible for management and removal.
        let installed = FixtureModelLibrary(memoryGB: 8, gemma: .ready, mini: .notInstalled, swift: .notInstalled)
        #expect(ModelLibraryView.catalog(installed.entries, on: installed.machine).map(\.id)
                == [AppModel.gemma4_12b.modelID])
        let supported = FixtureModelLibrary(memoryGB: 16, gemma: .notInstalled, mini: .notInstalled, swift: .notInstalled)
        #expect(ModelLibraryView.canRunChat(on: supported.machine))
    }

    @Test func retiredAndUnknownProviderRowsCannotAppearOrDownload() throws {
        let library = FixtureModelLibrary()
        var row = try #require(library.entries.first)
        row.fit = .fits
        let retired = [AppModel.quick, .deep, .qwen4, .minicpm5, .minicpm5_1b, .maple,
                       .inkling2Mini, .bonsai27b, .apple].map(\.modelID)
        for id in retired + ["provider-unknown", ""] {
            row.id = id
            row.state = .notInstalled
            row.unusableReason = nil
            library.entries = [row]
            #expect(!row.isOffered(on: library.machine), "offered \(id)")
            #expect(ModelLibraryView.downloadable([row], on: library.machine).isEmpty)
            #expect(!ModelLibraryView.canRetry(row, on: library.machine, downloadsAllowed: true))
            #expect(!ModelLibraryView.approveDownload(row, in: library))
            row.unusableReason = "Stale provider record"
            for state in [ModelEntryState.ready, .loaded, .downloadFailed("offline"), .notInstalled] {
                row.state = state
                #expect(ModelLibraryView.catalog([row], on: library.machine).isEmpty, "listed \(id)")
            }
        }
        #expect(library.downloads.isEmpty)
    }

    @Test func catalogKeepsInstalledModelsAndRecoveryWithoutOfferingIncompatibleDownloads() throws {
        let library = FixtureModelLibrary(memoryGB: 16, gemma: .ready, swift: .notInstalled)
        var swiftQwen = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        #expect(ModelLibraryView.catalog([swiftQwen], on: library.machine).isEmpty)
        swiftQwen.unusableReason = "Move the model back."
        #expect(ModelLibraryView.catalog([swiftQwen], on: library.machine) == [swiftQwen])
        swiftQwen.unusableReason = nil
        swiftQwen.state = .ready
        #expect(ModelLibraryView.catalog([swiftQwen], on: library.machine) == [swiftQwen])
        #expect(library.downloads.isEmpty)
    }

    @Test func machineLineAndTransferText() {
        let machine = MachineSummary(chipName: "Apple M1 Max", physicalMemoryBytes: 32 * 1_073_741_824,
                                     freeDiskBytes: 582_000_000_000)
        #expect(ModelFormat.machineLine(machine) == "This Mac: Apple M1 Max, 32 GB memory, 582 GB free.")
        let unknown = MachineSummary(chipName: "", physicalMemoryBytes: 16 * 1_073_741_824, freeDiskBytes: nil)
        #expect(ModelFormat.machineLine(unknown) == "This Mac: 16 GB memory.")
        #expect(ModelFormat.transfer(TransferProgress(completedBytes: 4_600_000_000, totalBytes: FixtureModelLibrary.swiftBytes))
                == "4.6 GB of " + ModelFormat.bytes(FixtureModelLibrary.swiftBytes))
    }

    @Test(arguments: [UInt64(8), 16, 24, 32])
    func onlyCompatibleModelsCanDownload(memoryGB: UInt64) {
        let library = FixtureModelLibrary(memoryGB: memoryGB, gemma: .notInstalled, mini: .notInstalled, swift: .notInstalled)
        let models = ModelLibraryView.downloadable(library.entries, on: library.machine).map(\.id)
        let expected: [AppModel] = memoryGB >= 32 ? [.gemma4_12b, .minicpm5_15b, .swiftQwen4]
            : memoryGB >= 16 ? [.gemma4_12b, .minicpm5_15b] : []
        #expect(models == expected.map(\.modelID))
        var huge = library.entries[1]
        huge.fit = .tooLarge("Needs more memory")
        #expect(!huge.isOffered(on: library.machine))
    }

    /// A stale provider cannot override the current memory floor.
    @Test func swiftQwenIsNotOfferedAt16GBEvenWhenItFits() throws {
        let library = FixtureModelLibrary(memoryGB: 16, swift: .notInstalled)
        var swiftQwen = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        swiftQwen.fit = .fits
        #expect(!swiftQwen.isOffered(on: library.machine))
    }

    @Test func swiftQwenNeverDownloadsWithoutApproval() throws {
        let library = FixtureModelLibrary(swift: .downloadFailed("Network"))
        let swiftQwen = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        try Snapshot.render(ModelLibraryView(library: library), name: "library-swiftQwen-failed-check")
        #expect(library.downloads.isEmpty, "rendering and retry never download SwiftQwen")
        #expect(ModelLibraryView.approveDownload(swiftQwen, in: library), "the dialog's Download restarts it")
        #expect(library.downloads == [AppModel.swiftQwen4.modelID])

        let full = FixtureModelLibrary(freeDiskGB: 5, swift: .downloadFailed("Network"))
        let fullSwiftQwen = try #require(full.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        #expect(!ModelLibraryView.approveDownload(fullSwiftQwen, in: full), "the optional download does not fit in 5 GB")
        #expect(full.downloads.isEmpty)
    }

    /// On a 32 GB Mac, Swift-Qwen4 waits for explicit approval.
    @Test func firstSwiftQwenDownloadFromTheLibraryNeedsApproval() throws {
        let library = FixtureModelLibrary(swift: .notInstalled)
        let swiftQwen = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        try Snapshot.render(ModelLibraryView(library: library), name: "library-swiftQwen-offered-check")
        #expect(library.downloads.isEmpty)
        #expect(ModelLibraryView.approveDownload(swiftQwen, in: library))
        #expect(library.downloads == [AppModel.swiftQwen4.modelID])
    }

    @Test func gemmaDownloadsWithRoomForBothItsFilesAndNeverOffline() throws {
        let library = FixtureModelLibrary(gemma: .downloadFailed("Network"))
        var gemma = try #require(library.entries.first)
        #expect(gemma.id == AppModel.gemma4_12b.modelID)
        gemma.imageUnderstanding = ImageUnderstandingEntry(
            state: .notInstalled, sizeBytes: Int64(DownloadSource.gemmaImageUnderstanding.sizeBytes))
        #expect(!ModelLibraryView.canRetry(gemma, on: library.machine, downloadsAllowed: false))
        let both = Int64(DownloadSource.gemma4_12b.sizeBytes + DownloadSource.gemmaImageUnderstanding.sizeBytes)
        library.machine.freeDiskBytes = both + MachineSummary.diskMarginBytes - 1
        #expect(!ModelLibraryView.approveDownload(gemma, in: library))
        #expect(library.downloads.isEmpty)
        library.machine.freeDiskBytes = both + MachineSummary.diskMarginBytes
        #expect(ModelLibraryView.canRetry(gemma, on: library.machine, downloadsAllowed: true))
        #expect(ModelLibraryView.approveDownload(gemma, in: library))
        #expect(library.downloads == [gemma.id])
    }

    /// Simulate a resumable installer using a current ID. The provider can
    /// check its remaining space. Ordinary GGUF retries need the whole file.
    @Test func aFailedNativeInstallRetriesWithoutTheWholeSizeFree() throws {
        let library = FixtureModelLibrary(freeDiskGB: 3)
        let index = try #require(library.entries.firstIndex { $0.id == AppModel.minicpm5_15b.modelID })
        library.entries[index].state = .downloadFailed("The download stopped.")
        library.entries[index].installsNatively = true
        library.entries[index].hasSavedInstall = true
        let saved = library.entries[index]
        #expect(ModelLibraryView.canRetry(saved, on: library.machine, downloadsAllowed: true))
        #expect(!ModelLibraryView.canRetry(saved, on: library.machine, downloadsAllowed: false))
        #expect(ModelLibraryView.approveDownload(saved, in: library))
        #expect(library.downloads == [AppModel.minicpm5_15b.modelID])

        var fresh = saved
        fresh.state = .notInstalled
        #expect(!ModelLibraryView.canRetry(fresh, on: library.machine, downloadsAllowed: true))
        var nothingSaved = saved
        nothingSaved.hasSavedInstall = false
        #expect(!ModelLibraryView.canRetry(nothingSaved, on: library.machine, downloadsAllowed: true))
        #expect(!ModelLibraryView.approveDownload(nothingSaved, in: library))
        let swiftQwen = FixtureModelLibrary(freeDiskGB: 3, swift: .downloadFailed("Network"))
        let failedSwiftQwen = try #require(swiftQwen.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        #expect(!ModelLibraryView.canRetry(failedSwiftQwen, on: swiftQwen.machine, downloadsAllowed: true))
        #expect(!ModelLibraryView.approveDownload(failedSwiftQwen, in: swiftQwen))
    }

    /// Cancel removes what was saved, which can be many gigabytes: it asks
    /// first and says what is lost.
    @Test func cancellingAsksFirstAndSaysWhatIsLost() throws {
        let library = FixtureModelLibrary()
        let swiftQwen = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        let downloading = ModelLibraryView.discardPrompt(for: swiftQwen)
        #expect(downloading.title == "Cancel downloading Swift-Qwen4?")
        #expect(downloading.message.contains(ModelFormat.bytes(4_600_000_000)))
        #expect(downloading.message.contains("starts over"))
        var failed = swiftQwen
        failed.state = .downloadFailed("Network")
        let prompt = ModelLibraryView.discardPrompt(for: failed)
        #expect(prompt.message.contains("starts over"))
        #expect(!prompt.message.contains(ModelFormat.bytes(4_600_000_000)))
        // A native install says installing, in the dialog and in its banner.
        var native = swiftQwen
        native.installsNatively = true
        #expect(ModelLibraryView.discardPrompt(for: native).title == "Cancel installing Swift-Qwen4?")
        #expect(DownloadBanner(entry: native, library: library).title == "Installing \(native.title)")
        #expect(DownloadBanner(entry: swiftQwen, library: library).title == "Downloading \(swiftQwen.title)")
    }

    @Test func diskRoomKeepsAMargin() {
        let machine = MachineSummary(chipName: "", physicalMemoryBytes: 1, freeDiskBytes: 4_000_000_000)
        #expect(machine.hasRoom(for: 1_900_000_000))
        #expect(!machine.hasRoom(for: 2_900_000_000))
        #expect(MachineSummary(chipName: "", physicalMemoryBytes: 1, freeDiskBytes: nil).hasRoom(for: 9_999_999_999))
    }

    @Test func loadFailureStaysInstalledAndDownloadFailureDoesNot() {
        #expect(ModelEntryState.loadFailed("Metal error").isInstalled)
        #expect(!ModelEntryState.downloadFailed("Network").isInstalled)
        #expect(ModelLibraryView.downloadable(
            FixtureModelLibrary(swift: .downloadFailed("Network")).entries,
            on: FixtureModelLibrary().machine).map(\.id) == [AppModel.swiftQwen4.modelID])
    }

    nonisolated struct MissingFile: FileRevealingError, LocalizedError {
        let fileToShow: URL?
        var errorDescription: String? { "That file is not a GGUF model." }
    }

    @Test func importFailureOffersShowInFinderOnlyForAFile() {
        let file = URL(fileURLWithPath: "/tmp/model.gguf")
        let withFile = ImportFailure(MissingFile(fileToShow: file))
        #expect(withFile.fileToShow == file)
        #expect(withFile.message == "That file is not a GGUF model.")
        #expect(ImportFailure(CocoaError(.fileReadNoPermission)).fileToShow == nil)
    }

    @Test func approvalIsTheDownloadPath() throws {
        let library = FixtureModelLibrary(swift: .notInstalled)
        let swiftQwen = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        try Snapshot.render(ModelLibraryView(library: library), name: "library-check")
        #expect(library.downloads.isEmpty, "rendering the library starts nothing")
        ModelLibraryView.approveDownload(swiftQwen, in: library)
        #expect(library.downloads == [AppModel.swiftQwen4.modelID])
    }

    @Test func bannerSaysTheDownloadWasApproved() throws {
        let library = FixtureModelLibrary(gemma: .downloading(TransferProgress(completedBytes: 0, totalBytes: 1)))
        let gemma = try #require(library.entries.first)
        let swiftQwen = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        #expect(DownloadBanner(entry: gemma, library: library).detail.contains("approved by you"))
        #expect(DownloadBanner(entry: swiftQwen, library: library).detail.contains("approved by you"))
    }

    @Test func statusBadges() {
        #expect(ModelStatusBadge.kind(for: .loaded) == .loaded)
        #expect(ModelStatusBadge.kind(for: .ready) == .ready)
        #expect(ModelStatusBadge.kind(for: .downloading(TransferProgress(completedBytes: 1, totalBytes: 2))).title == "Downloading")
        #expect(ModelStatusBadge.kind(for: .notInstalled).title == "Not installed")
        #expect(ModelStatusBadge.kind(for: .loadFailed("x")).title == "Didn't load")
        #expect(ModelStatusBadge.kind(for: .downloadFailed("x")).title == "Download failed")
    }

    /// A failed download or install may have left bytes it cannot resume
    /// (a saved native install from another version): its row offers Cancel,
    /// which removes them, next to Retry.
    @Test func aFailedRowOffersCancel() {
        #expect(ModelTableRow.offersCancel(.downloadFailed("A saved install of this model can't be continued.")))
        #expect(!ModelTableRow.offersCancel(.notInstalled))
        #expect(!ModelTableRow.offersCancel(.ready))
        #expect(!ModelTableRow.offersCancel(.loadFailed("Metal error")))
    }

    @Test func failureReasonsAreShown() {
        #expect(ModelTableRow.failureLine(.downloadFailed("Not enough free space")) == "Download failed: Not enough free space")
        #expect(ModelTableRow.failureLine(.loadFailed("Metal error")) == "Didn't load: Metal error")
        #expect(ModelTableRow.failureLine(.ready) == nil)
        #expect(ModelDetailsSheet.failure(.loadFailed("Metal error")) == "Metal error")
    }

    @Test func idleText() {
        #expect(ModelLibraryView.idleText(10) == "10 minutes")
        #expect(ModelLibraryView.idleText(60) == "1 hour")
        #expect(ModelLibraryView.idleShort(10) == "10 min")
    }

    @Test(arguments: [Int64(11_520_258_240), Int64(14_020_075_488)])
    func swiftRepairShowsRemainingBytesAndKeepsTheMargin(remaining: Int64) throws {
        let library = FixtureModelLibrary(memoryGB: 32, swift: .notInstalled)
        var entry = try #require(library.entries.first { $0.id == AppModel.swiftQwen4.modelID })
        let free = remaining + MachineSummary.diskMarginBytes
        var machine = MachineSummary(chipName: "", physicalMemoryBytes: 32 << 30, freeDiskBytes: free)
        #expect(!ModelLibraryView.canRetry(entry, on: machine, downloadsAllowed: true))
        entry.downloadBytes = remaining
        #expect(entry.displayedFileBytes == remaining)
        let subtitle = SettingsView.modelRowSubtitle(entry).replacingOccurrences(of: "\u{00A0}", with: " ")
        #expect(subtitle.contains(ModelFormat.bytes(remaining)))
        #expect(!ModelLibraryView.approveDownload(entry, in: library), "the live row no longer matches the quote")
        #expect(library.downloads.isEmpty)
        let index = try #require(library.entries.firstIndex { $0.id == entry.id })
        library.entries[index] = entry
        #expect(ModelLibraryView.approveDownload(entry, in: library))
        #expect(ModelLibraryView.canRetry(entry, on: machine, downloadsAllowed: true))
        #expect(!ModelLibraryView.canRetry(entry, on: machine, downloadsAllowed: false))
        let approval = ModelLibraryView.approvalMessage(for: entry)
        #expect(approval.hasPrefix(entry.productName))
        #expect(approval.contains("Hugging Face"))
        #expect(approval.contains(ModelFormat.bytes(remaining)))
        #expect(approval.contains("verif"))
        #expect(ModelLibraryView.discardPrompt(for: entry).message.contains("local"))
        machine.freeDiskBytes = free - 1
        #expect(!ModelLibraryView.canRetry(entry, on: machine, downloadsAllowed: true))
        entry.downloadBytes = 0
        let local = ModelLibraryView.approvalMessage(for: entry)
        #expect(local.hasPrefix(entry.productName))
        #expect(local.contains("without downloading"))
        #expect(!local.contains("Hugging Face"))
    }

    @Test func approvalNamesTheSize() throws {
        var entry = try #require(FixtureModelLibrary().entries.first { $0.id == AppModel.swiftQwen4.modelID })
        entry.downloadBytes = nil
        let full = ModelLibraryView.approvalMessage(for: entry)
        #expect(full.hasPrefix(entry.productName))
        #expect(full.contains(ModelFormat.bytes(FixtureModelLibrary.swiftBytes)))
        #expect(full.contains("Hugging Face"))
        entry.downloadBytes = FixtureModelLibrary.swiftBytes
        #expect(ModelLibraryView.approvalMessage(for: entry) == full)
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func snapshot(colorScheme: ColorScheme) throws {
        let screenModels = ScreenModels(library: FixtureModelLibrary(), memory: FixtureMemory(), settings: FixtureSettings())
        let view = SettingsView(library: screenModels.library, memory: screenModels.memory, settings: screenModels.settings,
                                showsLibrary: true)
        try Snapshot.render(ShellBoard(selection: .settings, screenModels: screenModels) { view },
                            name: "08b-model-library", canvas: CGSize(width: 1280, height: 1000),
                            colorScheme: colorScheme)
    }
}

/// The chrome bar over a screen, for boards whose screen needs inputs.
struct ShellBoard<Content: View>: View {
    let model: ShellModel
    let screenModels: ScreenModels
    let content: Content

    init(selection: AppSection, screenModels: ScreenModels, @ViewBuilder content: () -> Content) {
        model = ShellModel(selection: selection, defaults: nil)
        self.screenModels = screenModels
        self.content = content()
    }

    var body: some View {
        VStack(spacing: 0) {
            ShellChromeBar(model: model)
            content.frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .mfWindowBackground()
        .environment(screenModels)
    }
}
