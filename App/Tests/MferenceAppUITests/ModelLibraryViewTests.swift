import Foundation
import MferenceAppCore
import MferenceDesign
@testable import MferenceAppUI
import SwiftUI
import Testing

@Suite struct ModelLibraryViewTests {
    @Test func catalogKeepsInstalledModelsAndRecoveryWithoutOfferingIncompatibleDownloads() throws {
        let library = FixtureModelLibrary(memoryGB: 16, quick: .ready, deep: .notInstalled)
        var deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        #expect(ModelLibraryView.catalog([deep], on: library.machine).isEmpty)
        deep.unusableReason = "Move the model back."
        #expect(ModelLibraryView.catalog([deep], on: library.machine) == [deep])
        deep.unusableReason = nil
        deep.state = .ready
        #expect(ModelLibraryView.catalog([deep], on: library.machine) == [deep])
        #expect(library.downloads.isEmpty)
    }

    @Test func machineLineAndTransferText() {
        let machine = MachineSummary(chipName: "Apple M1 Max", physicalMemoryBytes: 32 * 1_073_741_824,
                                     freeDiskBytes: 582_000_000_000)
        #expect(ModelFormat.machineLine(machine) == "This Mac: Apple M1 Max, 32 GB memory, 582 GB free.")
        let unknown = MachineSummary(chipName: "", physicalMemoryBytes: 16 * 1_073_741_824, freeDiskBytes: nil)
        #expect(ModelFormat.machineLine(unknown) == "This Mac: 16 GB memory.")
        #expect(ModelFormat.transfer(TransferProgress(completedBytes: 4_600_000_000, totalBytes: 12_100_000_000))
                == "4.6 GB of 12.1 GB")
    }

    /// L4 in one predicate: Deep only above 16 GB; Quick everywhere; never a too-large model.
    @Test(arguments: [UInt64(16), 32])
    func offeredModelsFollowL4(memoryGB: UInt64) throws {
        let library = FixtureModelLibrary(memoryGB: memoryGB, quick: .notInstalled, deep: .notInstalled)
        let deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        let quick = try #require(library.entries.first { $0.id == AppModel.quick.modelID })
        #expect(deep.isOffered(on: library.machine) == (memoryGB > 16))
        #expect(quick.isOffered(on: library.machine))
        var huge = quick
        huge.fit = .tooLarge("Needs more memory")
        #expect(!huge.isOffered(on: library.machine))
        let offered = ModelLibraryView.downloadable(library.entries + [huge], on: library.machine).map(\.id)
        #expect(offered.contains(AppModel.deep.modelID) == (memoryGB > 16))
        #expect(offered.filter { $0 == quick.id }.count == 1, "the too-large copy is left out")
    }

    /// L4 holds even if MemoryFit says Deep fits a 16 GB Mac.
    @Test func deepIsNotOfferedAt16GBEvenWhenItFits() throws {
        let library = FixtureModelLibrary(memoryGB: 16, deep: .notInstalled)
        var deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        deep.fit = .fits
        #expect(!deep.isOffered(on: library.machine))
    }

    /// L4: no library path downloads Deep without the approval dialog.
    /// Retry without a dialog is Quick's only; Deep's Retry re-asks.
    @Test func deepNeverDownloadsWithoutApproval() throws {
        let library = FixtureModelLibrary(deep: .downloadFailed("Network"))
        let deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        try Snapshot.render(ModelLibraryView(library: library), name: "library-deep-failed-check")
        #expect(!ModelLibraryView.retryDownload(deep, in: library), "no dialog-free retry for Deep")
        #expect(library.downloads.isEmpty, "rendering and retry never download Deep")
        #expect(ModelLibraryView.approveDownload(deep, in: library), "the dialog's Download restarts it")
        #expect(library.downloads == [AppModel.deep.modelID])

        let full = FixtureModelLibrary(freeDiskGB: 5, deep: .downloadFailed("Network"))
        let fullDeep = try #require(full.entries.first { $0.id == AppModel.deep.modelID })
        #expect(!ModelLibraryView.approveDownload(fullDeep, in: full), "12.1 GB does not fit in 5 GB")
        #expect(full.downloads.isEmpty)
    }

    /// A first Deep download from the library: the table offers it (32 GB
    /// Mac) but nothing downloads until the approval dialog's Download.
    @Test func firstDeepDownloadFromTheLibraryNeedsApproval() throws {
        let library = FixtureModelLibrary(deep: .notInstalled)
        let deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        try Snapshot.render(ModelLibraryView(library: library), name: "library-deep-offered-check")
        #expect(!ModelLibraryView.retryDownload(deep, in: library))
        #expect(library.downloads.isEmpty)
        #expect(ModelLibraryView.approveDownload(deep, in: library))
        #expect(library.downloads == [AppModel.deep.modelID])
    }

    @Test func quickRetriesWithoutADialogWhenItFits() throws {
        let library = FixtureModelLibrary(quick: .downloadFailed("Network"))
        let quick = try #require(library.entries.first { $0.id == AppModel.quick.modelID })
        #expect(ModelLibraryView.retryDownload(quick, in: library))
        #expect(library.downloads == [AppModel.quick.modelID])
        let full = FixtureModelLibrary(freeDiskGB: 3, quick: .downloadFailed("Network"))
        let fullQuick = try #require(full.entries.first { $0.id == AppModel.quick.modelID })
        #expect(!ModelLibraryView.retryDownload(fullQuick, in: full))
    }

    /// A failed native install that saved something resumes from it, and the
    /// install checks the space it still needs; Retry is not held back by the
    /// whole install size. One that saved nothing (its own disk check failed,
    /// say), a fresh install, and every GGUF download still need it.
    @Test func aFailedNativeInstallRetriesWithoutTheWholeSizeFree() throws {
        let library = FixtureModelLibrary(freeDiskGB: 3)
        let index = try #require(library.entries.firstIndex { $0.id == AppModel.maple.modelID })
        library.entries[index].state = .downloadFailed("The download stopped.")
        library.entries[index].installsNatively = true
        library.entries[index].hasSavedInstall = true
        let maple = library.entries[index]
        #expect(ModelLibraryView.canRetry(maple, on: library.machine, downloadsAllowed: true))
        #expect(!ModelLibraryView.canRetry(maple, on: library.machine, downloadsAllowed: false))
        #expect(ModelLibraryView.approveDownload(maple, in: library))
        #expect(library.downloads == [AppModel.maple.modelID])

        var fresh = maple
        fresh.state = .notInstalled
        #expect(!ModelLibraryView.canRetry(fresh, on: library.machine, downloadsAllowed: true))
        var nothingSaved = maple
        nothingSaved.hasSavedInstall = false
        #expect(!ModelLibraryView.canRetry(nothingSaved, on: library.machine, downloadsAllowed: true))
        #expect(!ModelLibraryView.approveDownload(nothingSaved, in: library))
        let deep = FixtureModelLibrary(freeDiskGB: 3, deep: .downloadFailed("Network"))
        let failedDeep = try #require(deep.entries.first { $0.id == AppModel.deep.modelID })
        #expect(!ModelLibraryView.canRetry(failedDeep, on: deep.machine, downloadsAllowed: true))
        #expect(!ModelLibraryView.approveDownload(failedDeep, in: deep))
    }

    /// Cancel removes what was saved, which can be many gigabytes: it asks
    /// first and says what is lost.
    @Test func cancellingAsksFirstAndSaysWhatIsLost() throws {
        let library = FixtureModelLibrary()
        let deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        let downloading = ModelLibraryView.discardPrompt(for: deep)
        #expect(downloading.title == "Cancel downloading Deep?")
        #expect(downloading.message.contains(ModelFormat.bytes(4_600_000_000)))
        #expect(downloading.message.contains("starts over"))
        var failed = deep
        failed.state = .downloadFailed("Network")
        let prompt = ModelLibraryView.discardPrompt(for: failed)
        #expect(prompt.message.contains("starts over"))
        #expect(!prompt.message.contains(ModelFormat.bytes(4_600_000_000)))
        // A native install says installing, in the dialog and in its banner.
        var native = deep
        native.installsNatively = true
        #expect(ModelLibraryView.discardPrompt(for: native).title == "Cancel installing Deep?")
        #expect(DownloadBanner(entry: native, library: library).title == "Installing \(native.title)")
        #expect(DownloadBanner(entry: deep, library: library).title == "Downloading \(deep.title)")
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
            FixtureModelLibrary(deep: .downloadFailed("Network")).entries,
            on: FixtureModelLibrary().machine).map(\.id) == [AppModel.deep.modelID])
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
        let library = FixtureModelLibrary(deep: .notInstalled)
        let deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        try Snapshot.render(ModelLibraryView(library: library), name: "library-check")
        #expect(library.downloads.isEmpty, "rendering the library starts nothing")
        ModelLibraryView.approveDownload(deep, in: library)
        #expect(library.downloads == [AppModel.deep.modelID])
    }

    @Test func bannerSaysApprovedOnlyForApprovedDownloads() throws {
        let library = FixtureModelLibrary(quick: .downloading(TransferProgress(completedBytes: 0, totalBytes: 1)))
        let quick = try #require(library.entries.first { $0.id == AppModel.quick.modelID })
        let deep = try #require(library.entries.first { $0.id == AppModel.deep.modelID })
        #expect(!DownloadBanner(entry: quick, library: library).detail.contains("approved"))
        #expect(DownloadBanner(entry: deep, library: library).detail.contains("approved by you"))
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

    @Test func approvalNamesTheSize() throws {
        let deep = try #require(FixtureModelLibrary().entries.first { $0.id == AppModel.deep.modelID })
        #expect(ModelLibraryView.approvalMessage(for: deep).contains("12.1 GB"))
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
