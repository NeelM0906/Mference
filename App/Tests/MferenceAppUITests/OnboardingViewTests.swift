import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// All states use fixtures. A download starts only from the approval dialog; there is no permission step.
@MainActor
@Suite struct OnboardingViewTests {
    private func row(_ model: AppModel = .gemma4_12b, _ state: ModelEntryState) -> ModelEntry {
        ModelEntry(id: model.modelID, productName: model.name, variantName: LiveModelLibraryModel.variantName(model),
                   summary: "", engineName: "", formatDetail: "", sizeBytes: 7_381_377_792,
                   isRecommended: model == .gemma4_12b, state: state, fit: .fits,
                   imageUnderstanding: model == .gemma4_12b
                    ? ImageUnderstandingEntry(state: .ready, sizeBytes: 122_031_040) : nil)
    }

    private func fixture(_ state: ModelEntryState, memory: UInt64 = 16) -> FixtureModelLibrary {
        let library = FixtureModelLibrary()
        library.machine = MachineSummary(chipName: "Apple M1", physicalMemoryBytes: memory << 30,
                                         freeDiskBytes: 40_000_000_000)
        library.entries = [row(.gemma4_12b, state)]
        library.defaultModelID = AppModel.gemma4_12b.modelID
        return library
    }

    @Test(arguments: [ModelEntryState.loaded, .ready])
    func oneActionStartsChatWithoutSetupDownloadsOrPermissions(state: ModelEntryState) throws {
        let library = fixture(state)
        library.machine.freeDiskBytes = 0 // Both files already exist.
        let updates = FakeUpdateService()
        var completions = 0
        let view = OnboardingView(library: library, updates: updates) { completions += 1 }
        #expect(view.status.readyID == AppModel.gemma4_12b.modelID)
        #expect(view.status.title == "Mezzo · 12B is ready")
        #expect(view.finishTitle == "Start chatting")
        #expect(completions == 0)
        view.finish()
        #expect(completions == 1)
        #expect(library.downloads.isEmpty && library.imageDownloads.isEmpty && library.loadRetries.isEmpty)
        #expect(!updates.hasAnsweredAutomaticChecks && !updates.automaticallyChecks)
    }

    @Test(arguments: [UInt64(4), 6])
    func limitedMacExplainsTheMemoryFloorEvenIfWeightsExist(memory: UInt64) {
        let library = fixture(.ready, memory: memory)
        let view = OnboardingView(library: library, onFinish: {})
        #expect(view.status.readyID == nil)
        #expect(view.status.title.contains("Chat"))
        #expect(view.status.detail.contains("8 GB"))
        #expect(view.status.detail.contains("\(memory) GB"))
        #expect(view.finishTitle == "Open Mference")
        view.retryLoad()
        view.finish()
        #expect(library.downloads.isEmpty && library.loadRetries.isEmpty)
    }

    @Test(arguments: [UInt64(8), 12])
    func eightGigabyteMacOffersPicoAndStartsWhenInstalled(memory: UInt64) throws {
        let library = fixture(.ready, memory: memory)
        library.entries.append(row(.k2Horizon_3_7b, .notInstalled))
        let view = OnboardingView(library: library, onFinish: {})
        #expect(view.status.readyID == nil)
        #expect(view.status.downloadID == AppModel.k2Horizon_3_7b.modelID)
        #expect(view.status.canReviewModels)
        #expect(view.status.title == "Pico isn’t on this Mac yet")
        #expect(view.downloadButtonTitle == "Download Pico…")
        #expect(view.downloadHelp == "Download Pico, after you approve")
        #expect(OnboardingView(library: library, downloadsAllowed: false, onFinish: {}).downloadHelp == "Offline mode is on.")
        let entry = try #require(view.downloadEntry)
        #expect(entry.id == AppModel.k2Horizon_3_7b.modelID)
        let confirmation = OnboardingView.downloadConfirmationTitle(for: entry)
        let approval = ModelLibraryView.approvalMessage(for: entry)
        #expect(confirmation.contains("Pico") && !confirmation.contains("Mezzo") && !confirmation.contains("Pareto"))
        #expect(approval.hasPrefix("Pico downloads") && !approval.contains("Mezzo") && !approval.contains("Pareto"))
        #expect(view.finishTitle == "Open Mference")

        library.entries[1].state = .ready
        #expect(view.status.readyID == AppModel.k2Horizon_3_7b.modelID)
        #expect(view.status.title.contains("Pico"))
        #expect(view.finishTitle == "Start chatting")
        view.finish()
        #expect(library.defaultModelID == AppModel.k2Horizon_3_7b.modelID)
    }

    @Test func eightGigabyteMacStatusesNeverClaimMezzo() {
        let library = fixture(.notInstalled, memory: 8)
        library.entries.append(row(.k2Horizon_3_7b, .notInstalled))
        let view = OnboardingView(library: library, onFinish: {})
        let progress = TransferProgress(completedBytes: 1, totalBytes: 4)
        for state in [ModelEntryState.loading, .loadFailed("Failed"), .downloading(progress),
                      .paused(progress), .downloadFailed("Failed")] {
            library.entries[1].state = state
            #expect(view.status.title.contains("Pico") && !view.status.title.contains("Mezzo"))
            #expect(!view.status.detail.contains("Mezzo"))
        }
        library.entries[1].state = .notInstalled
        library.machine.freeDiskBytes = 0
        #expect(view.status.title == "Make space for Pico" && view.status.detail.contains("Pico"))
        #expect(!view.status.detail.contains("Mezzo"))
        library.machine.freeDiskBytes = 40_000_000_000
        library.entries[1].unusableReason = "Damaged file"
        #expect(view.status.title == "Pico needs attention" && view.status.detail.contains("Pico"))
        #expect(!view.status.detail.contains("Mezzo"))
    }

    @Test func missingOrUnusableFilesSayWhatToDoWithoutStartingTransfers() {
        let library = fixture(.notInstalled)
        let view = OnboardingView(library: library, onFinish: {})
        let size = Int64(7_381_377_792)
        library.entries[0].imageUnderstanding?.state = .notInstalled
        library.machine.freeDiskBytes = size + MachineSummary.diskMarginBytes
        #expect(view.status.detail.contains("space"))
        #expect(view.status.downloadID == nil)
        library.machine.freeDiskBytes = size + 122_031_040 + MachineSummary.diskMarginBytes
        #expect(view.status.downloadID == AppModel.gemma4_12b.modelID)
        library.machine.freeDiskBytes = nil
        library.entries[0].fit = .tooLarge("Not offered")
        #expect(view.status.downloadID == nil)
        library.entries[0].fit = .fits
        library.entries[0].unusableReason = "Damaged file at /Users/example/filename"
        #expect(view.status.detail.contains("move"))
        #expect(!view.status.detail.contains("/Users/"))
        #expect(view.status.downloadID == nil)
        library.entries = [row(.minicpm5_15b, .notInstalled)]
        #expect(view.status.title.contains("missing"))
        view.finish()
        #expect(library.downloads.isEmpty && library.imageDownloads.isEmpty)
    }

    @Test func aSourceBuildCanStartWithAnInstalledPublicModelWithoutTheR4Image() {
        let library = FixtureModelLibrary(memoryGB: 16, freeDiskGB: 0, gemma: .notInstalled,
                                          mini: .ready, swift: .notInstalled)
        let view = OnboardingView(library: library, onFinish: {})
        #expect(view.status.readyID == AppModel.minicpm5_15b.modelID)
        #expect(view.status.title.contains("MiniCPM5"))
        #expect(view.finishTitle == "Start chatting")
        #expect(library.defaultModelID == AppModel.gemma4_12b.modelID)
        view.finish()
        #expect(library.defaultModelID == AppModel.minicpm5_15b.modelID)
        #expect(library.downloads.isEmpty && library.imageDownloads.isEmpty && library.loadRetries.isEmpty)
    }

    @Test func alternativesFollowChatOrderAndRespectMemoryAndRecovery() {
        let library = fixture(.notInstalled, memory: 32)
        library.entries += [row(.swiftQwen4, .loaded), row(.minicpm5_15b, .ready)]
        let view = OnboardingView(library: library, onFinish: {})
        #expect(view.status.readyID == AppModel.minicpm5_15b.modelID)
        library.entries[2].unusableReason = "Unusable file"
        #expect(view.status.readyID == AppModel.swiftQwen4.modelID)
        library.machine.physicalMemoryBytes = 16 << 30
        #expect(view.status.readyID == nil)
        library.entries[2].unusableReason = nil
        library.entries[0].unusableReason = "Verify the original files"
        #expect(view.status.readyID == nil)
        #expect(view.status.canReviewModels)
        library.entries[0].unusableReason = nil
        library.entries[0].state = .ready
        #expect(view.status.readyID == AppModel.gemma4_12b.modelID)
    }

    /// Muse comes last and is never the first download. A Muse the person
    /// already chose stays chosen where the Mac has room for it.
    @Test func museIsLastInTheOrderAndAnEarlierChoiceIsKept() {
        let library = fixture(.notInstalled, memory: 32)
        library.entries += [row(.k2Horizon_3_7b, .notInstalled), row(.museGlimmer30B, .notInstalled)]
        let view = OnboardingView(library: library, onFinish: {})
        #expect(view.status.downloadID == AppModel.gemma4_12b.modelID)
        library.entries[2].state = .ready
        #expect(view.status.readyID == AppModel.museGlimmer30B.modelID, "the only model here")
        library.entries[1].state = .ready
        #expect(view.status.readyID == AppModel.k2Horizon_3_7b.modelID)
        library.entries[0].state = .ready
        #expect(view.status.readyID == AppModel.gemma4_12b.modelID)
        library.defaultModelID = AppModel.museGlimmer30B.modelID
        #expect(view.status.readyID == AppModel.museGlimmer30B.modelID && view.status.title.contains("Alto"))
        view.finish()
        #expect(library.defaultModelID == AppModel.museGlimmer30B.modelID)
        library.machine.physicalMemoryBytes = 24 << 30
        #expect(view.status.readyID == AppModel.gemma4_12b.modelID)
        #expect(library.downloads.isEmpty)
    }

    /// Someone who updated or downloaded the app without the offline
    /// installer: Mezzo is offered here, with the size of both its files.
    @Test func aMacWithoutMezzoIsOfferedItsDownload() throws {
        let library = fixture(.notInstalled)
        library.entries[0].imageUnderstanding?.state = .notInstalled
        library.entries.append(row(.minicpm5_15b, .notInstalled))
        var opened = false
        let view = OnboardingView(library: library, onModels: { opened = true }, onFinish: {})
        let both = ModelFormat.bytes(Int64(DownloadSource.gemma4_12b.sizeBytes + DownloadSource.gemmaImageUnderstanding.sizeBytes))
        #expect(view.status.readyID == nil)
        #expect(view.status.detail.contains(both))
        #expect(view.downloadButtonTitle == "Download Mezzo…")
        #expect(view.downloadHelp == "Download Mezzo, after you approve")
        let entry = try #require(view.downloadEntry)
        #expect(entry.id == AppModel.gemma4_12b.modelID)
        #expect(OnboardingView.downloadConfirmationTitle(for: entry) == "Download Mezzo · 12B?")
        #expect(ModelLibraryView.approvalMessage(for: entry).contains(both))
        #expect(library.downloads.isEmpty, "looking starts nothing")
        #expect(OnboardingView(library: library, downloadsAllowed: false, onFinish: {}).downloadEntry == nil)
        view.openModels()
        #expect(opened)
        #expect(ModelLibraryView.approveDownload(entry, in: library))
        #expect(library.downloads == [entry.id])
        #expect(view.status.progress != nil && view.downloadEntry == nil)
    }

    @Test func firstRefreshDoesNotTellAnInstalledUserToReinstall() {
        let library = fixture(.ready)
        let installed = library.entries
        library.entries = []
        let view = OnboardingView(library: library, onFinish: {})
        #expect(view.status.title.contains("Checking"))
        #expect(!view.status.canReviewModels)
        #expect(view.status.downloadID == nil)
        library.entries = installed
        #expect(view.finishTitle == "Start chatting")
        #expect(library.downloads.isEmpty && library.imageDownloads.isEmpty && library.loadRetries.isEmpty)
    }

    @Test func missingGemmaCountsTheProjectorUntilItsBytesAreVerified() {
        let library = fixture(.notInstalled)
        let view = OnboardingView(library: library, onFinish: {})
        let text = Int64(DownloadSource.gemma4_12b.sizeBytes)
        let image = Int64(DownloadSource.gemmaImageUnderstanding.sizeBytes)
        library.machine.freeDiskBytes = text + MachineSummary.diskMarginBytes
        #expect(view.status.downloadID != nil)
        library.entries[0].imageUnderstanding?.state = .notInstalled
        #expect(view.status.title.contains("space"))
        #expect(view.status.detail.contains(ModelFormat.bytes(text + image)))
        library.machine.freeDiskBytes = text + image + MachineSummary.diskMarginBytes - 1
        #expect(view.status.title.contains("space"))
        library.machine.freeDiskBytes = text + image + MachineSummary.diskMarginBytes
        #expect(view.status.downloadID != nil)
    }

    @Test func directRecoveryOpensModelsOnlyWhenThereIsSomethingToRepair() {
        let library = fixture(.ready)
        let shell = ShellModel(defaults: nil)
        let view = OnboardingView(library: library, onModels: { shell.openSettings(.models) }) {
            shell.completeOnboarding()
        }
        view.openModels()
        #expect(shell.selection == .chat && !shell.hasCompletedOnboarding)
        library.entries[0].state = .downloadFailed("Verification failed")
        view.openModels()
        #expect(shell.selection == .settings && shell.settingsPane == .models)
        #expect(shell.hasCompletedOnboarding)
        #expect(library.downloads.isEmpty && library.imageDownloads.isEmpty && library.loadRetries.isEmpty)
    }

    @Test func staleOrRetiredSelectionsCannotUnlockChatAndAnExplicitCompatibleChoiceSurvives() {
        let library = fixture(.notInstalled)
        let view = OnboardingView(library: library, onFinish: {})
        library.entries += [row(.quick, .ready), row(.deep, .loaded), row(.apple, .ready)]
        #expect(view.finishTitle == "Open Mference")
        library.entries[0].fit = .tooLarge("Memory")
        library.entries[0].state = .ready
        #expect(view.status.readyID == nil)
        library.entries[0].fit = .fits
        library.machine.physicalMemoryBytes = 48 << 30
        library.entries += [row(.minicpm5_15b, .ready), row(.swiftQwen4, .loaded)]
        library.defaultModelID = AppModel.swiftQwen4.modelID
        #expect(view.status.readyID == AppModel.swiftQwen4.modelID)
        view.finish()
        #expect(library.defaultModelID == AppModel.swiftQwen4.modelID)
        library.defaultModelID = AppModel.quick.modelID
        #expect(view.status.readyID == AppModel.gemma4_12b.modelID)
        view.finish()
        #expect(library.defaultModelID == AppModel.gemma4_12b.modelID)
    }

    @Test func loadingFailedAndRecoveringNeverPretendTheModelIsReady() {
        let library = fixture(.loadFailed("Failed /Users/example/filename"))
        let view = OnboardingView(library: library, onFinish: {})
        #expect(!view.status.detail.contains("/Users/"))
        #expect(view.status.retryID == AppModel.gemma4_12b.modelID)
        #expect(view.finishTitle == "Open Mference")
        view.retryLoad()
        #expect(library.loadRetries == [AppModel.gemma4_12b.modelID])
        let progress = TransferProgress(completedBytes: 1, totalBytes: 4)
        for state in [ModelEntryState.loading, .downloading(progress), .paused(progress), .downloadFailed("Error")] {
            library.entries[0].state = state
            #expect(view.status.readyID == nil)
            #expect(view.status.retryID == nil)
            #expect(view.status.progress == state.transfer)
            view.retryLoad()
        }
        #expect(library.downloads.isEmpty && library.loadRetries.count == 1)
        library.entries[0].state = .ready
        #expect(view.finishTitle == "Start chatting")
    }

    @Test func aMissingImageProjectorDoesNotBlockTextChatOrClaimImageSupport() {
        let library = fixture(.ready)
        library.entries[0].imageUnderstanding?.state = .notInstalled
        let view = OnboardingView(library: library, onFinish: {})
        #expect(view.finishTitle == "Start chatting")
        #expect(view.status.detail.contains("images"))
        #expect(view.status.detail.contains("Settings › Models"))
        #expect(library.imageDownloads.isEmpty)
    }

    @Test func onboardingShowsOnlyWhileIncomplete() throws {
        let suite = "OnboardingViewTests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let shell = ShellModel(defaults: defaults)
        #expect(!shell.needsOnboarding(hasLibrary: false))
        #expect(shell.needsOnboarding(hasLibrary: true))
        let view = OnboardingView(library: fixture(.ready)) { shell.completeOnboarding() }
        view.finish()
        #expect(shell.selection == .chat)
        #expect(!shell.needsOnboarding(hasLibrary: true))
        #expect(ShellModel(defaults: defaults).hasCompletedOnboarding)
    }

    #if DEBUG
    @Test(arguments: ["Morning", "Moonrise"])
    func firstRunSnapshotsUseTheBundledArtwork(name: String) throws {
        let artwork = try #require(Landscape.load(name))
        #expect(artwork.size.width > artwork.size.height)
    }
    #endif

    @Test(arguments: [ColorScheme.light, .dark])
    func firstRunAtMinimumWindowAndNormalSizes(colorScheme: ColorScheme) throws {
        for (name, library) in [("ready", fixture(.ready)), ("memory", fixture(.notInstalled, memory: 8)),
                                 ("missing", fixture(.notInstalled)),
                                 ("downloading", fixture(.downloading(TransferProgress(completedBytes: 2_100_000_000,
                                                                                       totalBytes: 7_381_377_792)))),
                                 ("verify", fixture(.downloadFailed("Bad file"))),
                                 ("repair", fixture(.loadFailed("Load error")))] {
            let view = OnboardingView(library: library, updates: FakeUpdateService(), onModels: {}, onFinish: {})
            try Snapshot.render(view, name: "01-first-run-\(name)", framing: .fill,
                                canvas: CGSize(width: 960, height: 640), colorScheme: colorScheme)
            #expect(library.downloads.isEmpty && library.imageDownloads.isEmpty && library.loadRetries.isEmpty)
        }
        try Snapshot.render(OnboardingView(library: fixture(.ready), onFinish: {}), name: "01-first-run",
                            framing: .centered(width: 1040), colorScheme: colorScheme)
    }
}
