import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// Qwen4 35B-A3B in the app: a llama.cpp model in Also on this Mac, offered
/// from 32 GB up (the engine slot's floor), in Qwen 3.6's place. Its GGUF
/// comes in two parts, and the app downloads both. Model-free: fake catalogs
/// only.
@Suite struct Qwen4AppModelTests {
    static let reason32 = "Needs a Mac with 32 GB of memory or more."
    /// Both UD-IQ3_S parts on disk (18,288,935,008 + 11,520,258,240 bytes).
    static let installSize: UInt64 = 29_809_193_248

    @Test func itIsALlamaCppModelInAlsoOnThisMac() {
        let model = AppModel.qwen4
        #expect(model.modelID == EngineProductSlot.qwen4.modelID)
        #expect(AppModel(modelID: "qwen4-35b-a3b") == .qwen4)
        #expect(EngineProductSlot(modelID: model.modelID) == .qwen4)
        #expect(model.isEngineModel && AppModel.engineModels.contains(model))
        #expect(model.group == .alsoOnThisMac)
        #expect(model.engineLabel == "llama.cpp" && model.supportsThinking)
        #expect(!model.supportsImageUnderstanding && !model.isPreview)
        #expect(model.name == "Qwen 4" && model.shortName == "Qwen 4" && model.detail == "35B-A3B · MTP")
    }

    @Test func itIsOfferedFromThirtyTwoGigabytes() {
        for gigabytes: UInt64 in [8, 16, 24] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            #expect(EngineService.memoryGateReason(.qwen4, physicalMemory: gigabytes << 30) == Self.reason32)
            #expect(!fit.isOffered(.qwen4))
            #expect(fit.verdict(for: .qwen4, sizeBytes: Self.installSize) == .tooLarge)
        }
        // Part 1 (the trunk and the MTP head) stays resident; part 2 holds
        // only the per-layer token embeddings, read a row per token.
        for gigabytes: UInt64 in [32, 48, 64] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            #expect(EngineService.memoryGateReason(.qwen4, physicalMemory: gigabytes << 30) == nil)
            #expect(fit.isOffered(.qwen4))
            #expect(fit.verdict(for: .qwen4, sizeBytes: Self.installSize) == .fits)
        }
        let row = ModelPickerRow(ModelOption(model: .qwen4, availability: .ready), selected: nil,
                                 physicalMemory: 16 << 30)
        #expect(row.statusText == "Needs 32 GB or more")
        #expect(!row.isSelectable)
    }

    @Test func itDownloadsBothPartsAndReplacesQwen36() throws {
        let source = try #require(DownloadSource.product[.qwen4])
        #expect(source.localFileName == "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf")
        #expect(source.parts.map(\.localFileName) == ["Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf"])
        #expect(source.totalBytes == Self.installSize)
        #expect(source.url.absoluteString.hasSuffix(
            "/resolve/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"))
        #expect(source.parts[0].url.absoluteString.hasSuffix(
            "/resolve/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf"))
        // The engine lists it by part 1 and wants every other part beside it.
        #expect(EngineCatalogDiscovery.productGGUFFiles[source.localFileName] == .qwen4)
        #expect(DownloadSource.imageUnderstanding[.qwen4] == nil)
        #expect(NativeInstallSource.product[.qwen4] == nil)
        #expect(EngineService.notInstalledReason(.qwen4) == "Not installed. Download it in Settings > Models.")
        // Qwen 3.6 is gone from the app: no model, no install, no download.
        #expect(AppModel(rawValue: "qwen36") == nil)
        #expect(AppModel(modelID: "qwen3.6-35b-a3b") == nil)
    }

    @Test @MainActor func theLibraryOffersItsDownloadAtThirtyTwoGigabytes() async {
        let settings = AppSettings(store: InMemorySettingsStore())
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.quick]),
                                   downloads: DownloadManager(destination: temporaryDirectory(), allowedHosts: []),
                                   settings: settings, memoryFit: MemoryFit(physicalMemory: 32 << 30))
        await library.refresh()
        #expect(library.row(for: .qwen4)?.state == .downloadable)
        #expect(library.row(for: .qwen4)?.sizeBytes == Self.installSize)
        #expect(library.downloadSource(for: .qwen4) == DownloadSource.qwen4)
    }

    /// The picker says where each missing model comes from: a download or a
    /// native install in Settings > Models. Only a model with neither says
    /// plainly that it is not on this Mac.
    @Test func thePickerSaysWhereAMissingModelComesFrom() {
        for model in AppModel.engineModels {
            let reason = EngineService.notInstalledReason(model)
            if DownloadSource.product[model] != nil {
                #expect(reason == "Not installed. Download it in Settings > Models.", "\(model)")
            } else if NativeInstallSource.product[model] != nil {
                #expect(reason == "Not installed. Install it in Settings > Models.", "\(model)")
            } else {
                #expect(reason == "Not installed on this Mac.", "\(model)")
            }
        }
    }

    /// Part 1 alone: the engine skips the model with its own wording, and the
    /// picker says instead that a file is missing and where to finish it.
    @Test func withOnlyPartOneThePickerSaysToFinishTheDownload() throws {
        let engineReason = "incomplete split GGUF: Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf is missing"
        let reason = EngineService.unavailableReason(engineReason, for: .qwen4)
        #expect(reason == "One of its two files is missing. Finish the download in Settings > Models.")
        #expect(!reason.contains("GGUF"))
        // Any other engine reason passes through unchanged.
        #expect(EngineService.unavailableReason("arch mismatch", for: .qwen4) == "arch mismatch")
    }

    @Test @MainActor func theLibraryShowsItInstalledOrPlainlyMissing() async {
        let settings = AppSettings(store: InMemorySettingsStore())
        let missing = ModelLibrary(engine: AppServices.fakeEngine(installed: [.quick]), downloads: nil,
                                   settings: settings, memoryFit: MemoryFit(physicalMemory: 32 << 30))
        await missing.refresh()
        #expect(missing.row(for: .qwen4)?.state == .notInstalled(reason: "Not installed. Download it in Settings > Models."))
        let installed = ModelLibrary(engine: AppServices.fakeEngine(installed: [.quick, .qwen4]), downloads: nil,
                                     settings: settings, memoryFit: MemoryFit(physicalMemory: 32 << 30))
        await installed.refresh()
        #expect(installed.row(for: .qwen4)?.state == .installed)
        #expect(installed.row(for: .qwen4)?.title == "Qwen 4 · 35B-A3B")
        let options = await AppServices.fakeEngine(installed: [.quick, .qwen4]).models()
        #expect(options.first { $0.model == .qwen4 }?.availability == .ready)
    }
}
