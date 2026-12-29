import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor @Suite struct BundledModelTests {
    private func row(_ model: AppModel, memory: UInt64 = 32) -> ModelEntry {
        let fit = MemoryFit(physicalMemory: memory << 30)
        let bytes = DownloadSource.product[model]?.totalBytes ?? 0
        return LiveModelLibraryModel.entry(ModelLibraryRow(model: model,
            state: .notInstalled(reason: "Not installed."), sizeBytes: bytes, isDefault: false,
            fit: fit.verdict(for: model, sizeBytes: bytes)))
    }

    @Test func ordinaryGemmaRepliesStartDirectAndThinkingRemainsAvailable() {
        #expect(LiveChatMapping.thinking(nil, model: .gemma4_12b) == .off)
        #expect(LiveChatMapping.thinking(true, model: .gemma4_12b) == .on)
        #expect(LiveChatMapping.thinking(false, model: .gemma4_12b) == .off)
        #expect(LiveChatMapping.thinkingChoices(.gemma4_12b).count == 2)
    }

    @Test func aMissingGemmaIsOfferedAndStartsOnlyAfterApproval() {
        let library = FixtureModelLibrary(gemma: .notInstalled, mini: .notInstalled, swift: .notInstalled)
        let gemma = row(.gemma4_12b)
        #expect(gemma.fit == .offerWithApproval)
        #expect(gemma.isOffered(on: library.machine))
        #expect(ModelLibraryView.downloadable([gemma], on: library.machine) == [gemma])
        #expect(library.downloads.isEmpty)
        #expect(ModelLibraryView.approveDownload(gemma, in: library))
        #expect(library.downloads == [gemma.id])
    }

    @Test func aDifferentMacAlwaysRechecksMemoryBeforeOfferingADownload() {
        let entries = AppModel.engineModels.map { row($0) }
        for (memory, offered) in [(4, 0), (8, 1), (16, 3), (24, 3), (32, 4)] {
            let machine = MachineSummary(chipName: "M", physicalMemoryBytes: UInt64(memory) << 30,
                                         freeDiskBytes: 110_000_000_000)
            let available = ModelLibraryView.downloadable(entries, on: machine)
            #expect(available.count == offered)
            #expect(available.allSatisfy { !$0.installsWithoutApproval })
            #expect(available.contains { $0.id == AppModel.gemma4_12b.modelID } == (memory >= 16))
        }
    }
}
