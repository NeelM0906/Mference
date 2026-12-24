import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// Swift-Qwen4 has a resident trunk and a separate embedding table on disk.
/// These checks use the app's pinned sources, fake catalogs and simulated RAM.
@Suite struct Qwen4AppModelTests {
    static let reason32 = "Needs a Mac with 32 GB of memory or more."
    /// Both IQ2_S parts on disk (14,020,075,488 + 11,520,258,240 bytes).
    static let installSize: UInt64 = 25_540_333_728

    @Test func itIsALlamaCppModelInAlsoOnThisMac() {
        let model = AppModel.swiftQwen4
        #expect(model.modelID == EngineProductSlot.swiftQwen4.modelID)
        #expect(AppModel(modelID: "swift-qwen4-35b-a3b-iq2_s") == .swiftQwen4)
        #expect(EngineProductSlot(modelID: model.modelID) == .swiftQwen4)
        #expect(model.isEngineModel && AppModel.engineModels.contains(model))
        #expect(model.group == .alsoOnThisMac)
        #expect(model.engineLabel == "llama.cpp" && model.supportsThinking)
        #expect(!model.supportsImageUnderstanding && !model.isPreview)
        #expect(model.name == "Swift-Qwen4" && model.shortName == "Swift-Qwen4 35B" && model.detail == "35B-A3B · IQ2_S")
    }

    @Test func itIsOfferedFromThirtyTwoGigabytes() {
        for gigabytes: UInt64 in [8, 16, 24] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            #expect(EngineService.memoryGateReason(.swiftQwen4, physicalMemory: gigabytes << 30) == Self.reason32)
            #expect(!fit.isOffered(.swiftQwen4))
            #expect(fit.verdict(for: .swiftQwen4, sizeBytes: Self.installSize) == .tooLarge)
        }
        // Part 1 (the trunk and the MTP head) stays resident; part 2 holds
        // only the per-layer token embeddings, read a row per token.
        for gigabytes: UInt64 in [32, 48, 64] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            #expect(EngineService.memoryGateReason(.swiftQwen4, physicalMemory: gigabytes << 30) == nil)
            #expect(fit.isOffered(.swiftQwen4))
            #expect(fit.verdict(for: .swiftQwen4, sizeBytes: Self.installSize) == .fits)
        }
        let row = ModelPickerRow(ModelOption(model: .swiftQwen4, availability: .ready), selected: nil,
                                 physicalMemory: 16 << 30)
        #expect(row.statusText == "Needs 32 GB or more")
        #expect(!row.isSelectable)
    }

    @Test func bothPartsArePinnedToTheSameSwiftRelease() throws {
        let source = try #require(DownloadSource.product[.swiftQwen4])
        #expect(source.localFileName == "Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf")
        #expect(source.parts.map(\.localFileName) == ["Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf"])
        #expect(source.totalBytes == Self.installSize)
        #expect(source.repository == "ukisai/Swift-Qwen4-35B-A3B-GGUF")
        #expect(source.sha256 == ProductWeights.swiftQwen4.sha256)
        let table = try #require(source.parts.first)
        #expect(table.sha256 == ProductWeights.swiftQwen4Table.sha256)
        #expect(source.url.absoluteString.hasSuffix(
            "/resolve/660ec6cb76afef682697c24d03c331ee2d9c0d05/IQ2_S/Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"))
        #expect(table.url.absoluteString.hasSuffix(
            "/resolve/660ec6cb76afef682697c24d03c331ee2d9c0d05/IQ2_S/Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf"))
        // The engine lists it by part 1 and wants every other part beside it.
        #expect(EngineCatalogDiscovery.productGGUFFiles[source.localFileName] == .swiftQwen4)
        #expect(DownloadSource.imageUnderstanding[.swiftQwen4] == nil)
        #expect(NativeInstallSource.product[.swiftQwen4] == nil)
        #expect(EngineService.notInstalledReason(.swiftQwen4) == "Not installed. Download it in Settings > Models.")
        // History retains the raw Qwen4 identity, distinct from Swift.
        #expect(AppModel(modelID: "qwen4-35b-a3b") == .qwen4)
        #expect(AppModel.qwen4.modelID != AppModel.swiftQwen4.modelID)
        #expect(DownloadSource.product[.qwen4] == nil)
        #expect(EngineCatalogDiscovery.productGGUFFiles["Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"] == nil)
        #expect(AppModel(rawValue: "qwen36") == nil)
        #expect(AppModel(modelID: "qwen3.6-35b-a3b") == nil)
    }

    @Test @MainActor func theLibraryOffersItsDownloadAtThirtyTwoGigabytes() async {
        let settings = AppSettings(store: InMemorySettingsStore())
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b], physicalMemory: 32 << 30),
                                   downloads: DownloadManager(destination: destination, allowedHosts: []),
                                   settings: settings, memoryFit: MemoryFit(physicalMemory: 32 << 30))
        await library.refresh()
        #expect(library.row(for: .swiftQwen4)?.state == .downloadable)
        #expect(library.row(for: .swiftQwen4)?.sizeBytes == Self.installSize)
        #expect(library.downloadSource(for: .swiftQwen4) == DownloadSource.swiftQwen4)
    }

    /// R4 comes from the installer. The optional models download in Settings.
    @Test func thePickerSaysWhereAMissingModelComesFrom() {
        let download = "Not installed. Download it in Settings > Models."
        let included = "Import the R4 file in Settings › Models, or quit Mference and open “Install Mference” from the disk image."
        let expected: [AppModel: String] = [
            .gemma4_12b: included, .minicpm5_15b: download, .swiftQwen4: download,
        ]
        #expect(Set(expected.keys) == Set(AppModel.engineModels))
        let rows = EngineService.options(catalog: EngineCatalog(models: []), status: EngineHostStatus(),
                                         physicalMemory: 64 << 30)
        for (model, reason) in expected {
            #expect(rows.first { $0.model == model }?.availability == .notInstalled(reason: reason), "\(model)")
        }
    }

    /// A Mac below a model's floor: Settings > Models does not offer it, so
    /// the picker gives the memory reason, not a pointer to a missing row.
    @Test func aMissingModelBelowItsFloorSaysWhyNotWhereToGetIt() {
        let empty = EngineCatalog(models: [])
        let at24 = EngineService.options(catalog: empty, status: EngineHostStatus(), physicalMemory: 24 << 30)
        #expect(at24.first { $0.model == .swiftQwen4 }?.availability == .notInstalled(reason: Self.reason32))
        let at8 = EngineService.options(catalog: empty, status: EngineHostStatus(), physicalMemory: 8 << 30)
        for model: AppModel in [.gemma4_12b, .minicpm5_15b] {
            #expect(at8.first { $0.model == model }?.availability
                == .notInstalled(reason: "Needs a Mac with 16 GB of memory or more."), "\(model)")
        }
        // Above the floor the same empty catalog says where to download it.
        #expect(EngineService.options(catalog: empty, status: EngineHostStatus(), physicalMemory: 32 << 30)
            .first { $0.model == .swiftQwen4 }?.availability
            == .notInstalled(reason: "Not installed. Download it in Settings > Models."))
    }

    /// On every Mac size, a missing model's picker row points to Settings >
    /// Models exactly when Settings > Models offers it there (a row it shows,
    /// not one hidden for memory); otherwise it gives the memory reason.
    @Test @MainActor func thePickerPointsToSettingsOnlyWhereSettingsOffersTheModel() async {
        for gigabytes: UInt64 in [8, 16, 24, 32, 64] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            let destination = temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: destination) }
            let downloads = DownloadManager(destination: destination, allowedHosts: [], policy: .init(memoryFit: fit))
            let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [], physicalMemory: gigabytes << 30),
                                       downloads: downloads, settings: AppSettings(store: InMemorySettingsStore()),
                                       memoryFit: fit, chipName: nil)
            await library.refresh()
            let options = EngineService.options(catalog: EngineCatalog(models: []), status: EngineHostStatus(),
                                                physicalMemory: gigabytes << 30)
            for model in AppModel.engineModels where DownloadSource.product[model]?.isIncluded == false {
                guard let row = library.row(for: model),
                      case .notInstalled(let reason)? = options.first(where: { $0.model == model })?.availability
                else { Issue.record("\(model) at \(gigabytes) GB: no row or option"); continue }
                let offered = row.state == .downloadable && row.fit != .tooLarge
                #expect(reason.hasSuffix("in Settings > Models.") == offered,
                        "\(model) at \(gigabytes) GB: \(reason), row \(row.state) \(row.fit)")
            }
        }
    }

    /// Part 1 alone: the engine skips the model with its own wording, and the
    /// picker says instead that a file is missing and where to download it.
    @Test func withOnlyPartOneThePickerSaysAFileIsMissing() throws {
        let engineReason = "incomplete split GGUF: Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf is missing"
        let reason = EngineService.unavailableReason(engineReason, for: .swiftQwen4)
        #expect(reason == "One of its two files is missing. Download it in Settings > Models.")
        #expect(!reason.contains("GGUF"))
        // Any other engine reason passes through unchanged.
        #expect(EngineService.unavailableReason("arch mismatch", for: .swiftQwen4) == "arch mismatch")
        // The picker's options go through it.
        let catalog = EngineCatalog(models: [], skipped: [EngineCatalogSkip(
            location: URL(fileURLWithPath: "/lib/Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"),
            reason: engineReason, modelID: EngineProductSlot.swiftQwen4.modelID)])
        let rows = EngineService.options(catalog: catalog, status: EngineHostStatus(), physicalMemory: 32 << 30)
        #expect(rows.first { $0.model == .swiftQwen4 }?.availability == .notInstalled(reason: reason))
    }

    @Test @MainActor func theLibraryShowsItInstalledOrPlainlyMissing() async {
        let settings = AppSettings(store: InMemorySettingsStore())
        let missing = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b], physicalMemory: 32 << 30), downloads: nil,
                                   settings: settings, memoryFit: MemoryFit(physicalMemory: 32 << 30))
        await missing.refresh()
        #expect(missing.row(for: .swiftQwen4)?.state == .notInstalled(reason: "Not installed. Download it in Settings > Models."))
        let installed = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b, .swiftQwen4], physicalMemory: 32 << 30), downloads: nil,
                                     settings: settings, memoryFit: MemoryFit(physicalMemory: 32 << 30))
        await installed.refresh()
        #expect(installed.row(for: .swiftQwen4)?.state == .installed)
        #expect(installed.row(for: .swiftQwen4)?.title == "Swift-Qwen4 · 35B-A3B")
        let options = await AppServices.fakeEngine(installed: [.gemma4_12b, .swiftQwen4], physicalMemory: 32 << 30).models()
        #expect(options.first { $0.model == .swiftQwen4 }?.availability == .ready)
    }
}
