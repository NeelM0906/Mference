import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// The library's "Image understanding" line: its approval, its labels, and
/// the adapter's mapping from the core library row.
@Suite @MainActor struct ImageUnderstandingViewTests {
    static func library(model: ModelEntryState = .ready, addOn: ModelEntryState,
                        freeDiskGB: Int64 = 582) -> (FixtureModelLibrary, ModelEntry) {
        let library = FixtureModelLibrary(freeDiskGB: freeDiskGB)
        var entry = library.entries[0]
        entry.id = "optional-encoder-fixture"
        entry.productName = "Fixture"
        entry.state = model
        entry.imageUnderstanding = ImageUnderstandingEntry(state: addOn, sizeBytes: 672_423_616)
        return (library, entry)
    }

    @Test func aMissingOrUnpairedGemmaEncoderCannotBeDownloaded() {
        let library = FixtureModelLibrary()
        var entry = LiveModelLibraryModel.entry(ModelLibraryRow(
            model: .gemma4_12b, state: .installed, sizeBytes: DownloadSource.gemma4_12b.sizeBytes,
            isDefault: true, fit: .fits, availability: .ready))
        #expect(entry.isIncluded)
        #expect(!ModelLibraryView.approveImageUnderstanding(entry, in: library))
        entry.imageUnderstanding = ImageUnderstandingEntry(
            state: .notInstalled, sizeBytes: Int64(DownloadSource.gemmaImageUnderstanding.sizeBytes))
        #expect(!ModelLibraryView.approveImageUnderstanding(entry, in: library))
        #expect(library.imageDownloads.isEmpty)
    }

    @Test func settingsExplainsTextOnlyRecoveryAndCountsVerifiedFiles() throws {
        var entry = LiveModelLibraryModel.entry(ModelLibraryRow(
            model: .gemma4_12b, state: .installed, sizeBytes: DownloadSource.gemma4_12b.sizeBytes,
            isDefault: true, fit: .fits, availability: .ready))
        let text = Int64(DownloadSource.gemma4_12b.sizeBytes)
        let image = Int64(DownloadSource.gemmaImageUnderstanding.sizeBytes)
        func subtitle() -> String { SettingsView.modelRowSubtitle(entry).replacingOccurrences(of: "\u{00A0}", with: " ") }
        #expect(subtitle().contains("Text only") && subtitle().contains("Install Mference"))
        #expect(subtitle().contains(ModelFormat.bytes(text)))
        entry.imageUnderstanding = ImageUnderstandingEntry(state: .notInstalled, sizeBytes: image)
        #expect(subtitle().contains("Text only"))
        let library = FixtureModelLibrary()
        library.defaultModelID = entry.id
        library.entries = [entry] + [AppModel.minicpm5_15b, .swiftQwen4].map { model in
            LiveModelLibraryModel.entry(ModelLibraryRow(
                model: model, state: .downloadable, sizeBytes: DownloadSource.product[model]?.totalBytes ?? 0,
                isDefault: false, fit: .fits))
        }
        try Snapshot.render(ModelLibraryView(library: library), name: "library-image-recovery")
        try Snapshot.render(SettingsView(library: library), name: "settings-image-recovery")
        #expect(library.downloads.isEmpty && library.imageDownloads.isEmpty && library.imageRemovals.isEmpty)
        entry.imageUnderstanding?.state = .ready
        #expect(subtitle().contains("Image support installed"))
        #expect(subtitle().contains(ModelFormat.bytes(text + image)))
        entry.state = .notInstalled
        #expect(!subtitle().contains("download") && !subtitle().contains("Image support installed"))
        #expect(subtitle().contains(ModelFormat.bytes(text)))
        entry.imageUnderstanding?.state = .notInstalled
        #expect(subtitle().contains(ModelFormat.bytes(text + image)))
    }

    @Test func downloadingNeedsTheModelAndRoomAndStartsOnlyOnce() {
        let (library, entry) = Self.library(addOn: .notInstalled)
        #expect(ModelLibraryView.approveImageUnderstanding(entry, in: library))
        #expect(library.imageDownloads == [entry.id])

        let (installed, installedEntry) = Self.library(addOn: .ready)
        #expect(!ModelLibraryView.approveImageUnderstanding(installedEntry, in: installed))
        let (noModel, noModelEntry) = Self.library(model: .notInstalled, addOn: .notInstalled)
        #expect(!ModelLibraryView.approveImageUnderstanding(noModelEntry, in: noModel))
        let (full, fullEntry) = Self.library(addOn: .notInstalled, freeDiskGB: 1)
        #expect(!ModelLibraryView.approveImageUnderstanding(fullEntry, in: full))
        #expect(installed.imageDownloads.isEmpty && noModel.imageDownloads.isEmpty && full.imageDownloads.isEmpty)

        // A paused or failed one continues after approval too.
        let (paused, pausedEntry) = Self.library(addOn: .paused(TransferProgress(completedBytes: 1, totalBytes: 2)))
        #expect(ModelLibraryView.approveImageUnderstanding(pausedEntry, in: paused))
    }

    @Test func theLineSaysWhatItDoesAndWhatItCosts() {
        let (_, entry) = Self.library(addOn: .notInstalled)
        let message = ModelLibraryView.imageUnderstandingApprovalMessage(for: entry)
        #expect(message.hasPrefix("Fixture’s image understanding downloads (672"))
        #expect(ImageUnderstandingLine.downloadTitle(.notInstalled) == "Download…")
        #expect(ImageUnderstandingLine.downloadTitle(.paused(TransferProgress(completedBytes: 1, totalBytes: 2)))
            == "Resume…")
        #expect(ImageUnderstandingLine.downloadTitle(.downloadFailed("x")) == "Retry…")
        #expect(ImageUnderstandingLine.badge(.ready) == .custom("Installed", .success))
    }

    @Test func theAdapterMapsTheCoreRow() {
        var row = ModelLibraryRow(model: .gemma4_12b, state: .installed,
                                  sizeBytes: DownloadSource.gemma4_12b.sizeBytes, isDefault: true,
                                  fit: .fits, availability: .ready)
        row.imageUnderstanding = ImageUnderstandingRow(
            state: .downloading(fraction: 0.5, receivedBytes: 336, totalBytes: 672), sizeBytes: 672)
        let entry = LiveModelLibraryModel.entry(row)
        #expect(entry.imageUnderstanding == ImageUnderstandingEntry(
            state: .downloading(TransferProgress(completedBytes: 336, totalBytes: 672)), sizeBytes: 672))
        row.imageUnderstanding = ImageUnderstandingRow(state: .installed, sizeBytes: 672)
        #expect(LiveModelLibraryModel.entry(row).imageUnderstanding?.state == .ready)
        row.imageUnderstanding = ImageUnderstandingRow(state: .installed, sizeBytes: 672,
                                                       location: URL(fileURLWithPath: "/elsewhere/mmproj.gguf"),
                                                       isRemovable: false)
        #expect(LiveModelLibraryModel.entry(row).imageUnderstanding?.externalLocation == "/elsewhere/mmproj.gguf")
        row.imageUnderstanding = ImageUnderstandingRow(state: .installed, sizeBytes: 672,
                                                       location: URL(fileURLWithPath: "/models/mmproj.gguf"))
        #expect(LiveModelLibraryModel.entry(row).imageUnderstanding?.externalLocation == nil)
        row.imageUnderstanding = nil
        #expect(LiveModelLibraryModel.entry(row).imageUnderstanding == nil)
    }
}
