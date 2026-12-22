import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import Testing

@Suite struct SplitRecoveryVisibilityTests {
    @Test @MainActor func onlyOfferedRecoveryRowsAppearAlongsideRecommendedModels() throws {
        let library = FixtureModelLibrary(swift: .notInstalled)
        let index = try #require(library.entries.firstIndex { $0.id == AppModel.swiftQwen4.modelID })
        var entry = library.entries[index]
        let source = try #require(DownloadSource.product[.swiftQwen4])
        func shows(_ row: ModelEntry, _ machine: MachineSummary) -> Bool {
            SettingsView.showsModelRow(row, defaultID: library.defaultModelID, machine: machine)
        }
        entry.downloadBytes = Int64(source.totalBytes)
        #expect(!shows(entry, library.machine))
        for (remaining, label) in [(source.sizeBytes, "Companion file"), (source.parts[0].sizeBytes, "Main file")] {
            entry.downloadBytes = Int64(remaining)
            #expect(shows(entry, library.machine))
            #expect(!shows(entry, FixtureModelLibrary(memoryGB: 16).machine))
            #expect(entry.splitStatus?.contains(label) == true)
            #expect(SettingsView.modelRowSubtitle(entry).contains(label))
        }
        entry.state = .downloadFailed("Check both files.")
        entry.downloadBytes = 0
        #expect(shows(entry, library.machine))
        #expect(entry.splitStatus?.contains("verification") == true)
        #expect(!entry.canDiscardSplit)
        var checking = ModelLibraryRow(model: .swiftQwen4, state: .verifying, sizeBytes: source.totalBytes,
                                       isDefault: false, fit: .fits)
        checking.downloadBytes = 0
        let row = LiveModelLibraryModel.entry(checking)
        #expect(row.checkingSplit && !row.canDiscardSplit)
        #expect(SettingsView.modelRowSubtitle(row).contains("Checking"))
        #expect(!SettingsView.modelRowSubtitle(row).contains("0 B"))
        #expect(!ModelLibraryView.approveDownload(row, in: library))
    }

    @Test @MainActor func staleDialogDoesNotCancelOrRestartARetargetedSplit() throws {
        let library = FixtureModelLibrary(swift: .notInstalled)
        let index = try #require(library.entries.firstIndex { $0.id == AppModel.swiftQwen4.modelID })
        var failed = library.entries[index]
        failed.downloadBytes = 200
        failed.state = .downloadFailed("Offline")
        failed.hasSplitTransfer = true
        library.entries[index] = failed
        library.entries[index].state = .ready
        #expect(!ModelLibraryView.confirmDiscard(failed, in: library))
        #expect(!ModelLibraryView.approveDownload(failed, in: library))
        #expect(library.entries[index].state == .ready)
        library.entries[index] = failed
        library.entries[index].downloadBytes = 100
        #expect(!ModelLibraryView.confirmDiscard(failed, in: library))
        library.entries[index] = failed
        #expect(ModelLibraryView.confirmDiscard(failed, in: library))
        #expect(library.entries[index].state == .notInstalled)
        #expect(library.downloads.isEmpty)
    }
}
