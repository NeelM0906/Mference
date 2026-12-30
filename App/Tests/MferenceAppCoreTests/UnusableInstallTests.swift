import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

@Suite struct UnusableInstallTests {
    private static let moved = "incomplete install: trusted install receipt invalid: model directory mismatch"

    /// An old install folder or an obsolete GGUF may still
    /// be on disk after an upgrade. None identifies a current model.
    @Test(arguments: [UInt64(8), 16, 32])
    func historicalInstallsCannotSupplyCurrentLocationsOrReasons(_ gib: UInt64) {
        let historical = AppModel.allCases.filter { !$0.isCurrent && $0 != .apple }
        let stale = EngineCatalog(models: AppServices.fakeCatalog(historical).models, skipped: [
            .init(location: URL(filePath: "/lib/minicpm5-1b.gturbo"), reason: Self.moved),
            .init(location: URL(filePath: "/old/maple.gturbo"), reason: Self.moved, modelID: AppModel.maple.modelID),
            .init(location: URL(filePath: "/lib/renamed"), reason: "incomplete install: staging directory"),
            .init(location: URL(filePath: "/lib/minicpm5.gturbo"), reason: "incomplete install: install.lock is held"),
            .init(location: URL(filePath: "/lib/Qwen4-UD-IQ3_S.gguf"), reason: "incomplete split GGUF",
                  modelID: AppModel.qwen4.modelID),
        ])
        let options = EngineService.options(catalog: stale, status: EngineHostStatus(), physicalMemory: gib << 30)
        let fresh = EngineService.options(catalog: EngineCatalog(models: []), status: EngineHostStatus(),
                                          physicalMemory: gib << 30)
        #expect(options.map(\.model) == [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B])
        #expect(options == fresh)
        #expect(options.allSatisfy { $0.location == nil })
    }

    @Test func onlyTheMatchingCurrentCheckpointGetsTheRecoveryMessage() throws {
        let reason = UnusableInstall.prefix + "The file is incomplete."
        let catalog = EngineCatalog(models: AppServices.fakeCatalog([.gemma4_12b]).models, skipped: [
            .init(location: URL(filePath: "/old/minicpm5.gturbo"), reason: Self.moved),
            .init(location: URL(filePath: "/lib/\(ProductWeights.miniCPM15.fileName)"),
                  reason: reason, modelID: AppModel.minicpm5_15b.modelID),
            .init(location: URL(filePath: "/lib/\(ProductWeights.swiftQwen4.fileName)"),
                  reason: "incomplete split GGUF: missing part two", modelID: AppModel.swiftQwen4.modelID),
        ])
        let rows = EngineService.options(catalog: catalog, status: EngineHostStatus(), physicalMemory: 32 << 30)
        #expect(rows.first { $0.model == .gemma4_12b }?.availability == .ready)
        let mini = try #require(rows.first { $0.model == .minicpm5_15b })
        #expect(mini.availability == .notInstalled(reason: reason))
        #expect(UnusableInstall.isUnusable(reason))
        let swift = try #require(rows.first { $0.model == .swiftQwen4 })
        #expect(swift.availability == .notInstalled(reason: "One of its two files is missing. Download it in Settings > Models."))
        #expect(!UnusableInstall.isUnusable(EngineService.notInstalledReason(.swiftQwen4)))
        let constrained = EngineService.options(catalog: catalog, status: EngineHostStatus(), physicalMemory: 16 << 30)
        #expect(constrained.first { $0.model == .swiftQwen4 }?.isMemoryLimited == true)
    }

    @Test @MainActor func settingsNeverOffersRetiredModels() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let fit = MemoryFit(physicalMemory: 32 << 30)
        let downloads = DownloadManager(destination: destination, allowedHosts: [],
                                        policy: .init(memoryFit: fit), availableBytes: { _ in 0 })
        let engine = AppServices.fakeEngine(installed: [.maple, .qwen4, .minicpm5], physicalMemory: fit.physicalMemory)
        let library = ModelLibrary(engine: engine, downloads: downloads,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: fit)
        await library.refresh()
        for model in RetiredModelTests.retired {
            #expect(library.row(for: model) == nil)
            #expect(library.downloadSource(for: model) == nil)
        }
        for model in AppModel.engineModels {
            let row = try #require(library.row(for: model))
            #expect(row.state == .downloadable)
            #expect(library.downloadSource(for: model) == DownloadSource.product[model])
        }
        await engine.shutdown()
    }
}
