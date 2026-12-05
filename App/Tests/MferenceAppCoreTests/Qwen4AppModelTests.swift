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
    /// native install in Settings > Models.
    @Test func thePickerSaysWhereAMissingModelComesFrom() {
        let download = "Not installed. Download it in Settings > Models."
        let install = "Not installed. Install it in Settings > Models."
        let expected: [AppModel: String] = [
            .quick: download, .deep: download, .bonsai27b: download, .minicpm5_15b: download, .qwen4: download,
            .inkling2Mini: install, .minicpm5: install, .minicpm5_1b: install, .maple: install,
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
        for model: AppModel in [.qwen4, .inkling2Mini] {
            #expect(at24.first { $0.model == model }?.availability == .notInstalled(reason: Self.reason32), "\(model)")
        }
        let at16 = EngineService.options(catalog: empty, status: EngineHostStatus(), physicalMemory: 16 << 30)
        for model: AppModel in [.deep, .bonsai27b] {
            #expect(at16.first { $0.model == model }?.availability
                == .notInstalled(reason: "Needs a Mac with more than 16 GB of memory."), "\(model)")
        }
        // Above the floor the same empty catalog says where to download it.
        #expect(EngineService.options(catalog: empty, status: EngineHostStatus(), physicalMemory: 32 << 30)
            .first { $0.model == .qwen4 }?.availability
            == .notInstalled(reason: "Not installed. Download it in Settings > Models."))
    }

    /// On every Mac size, a missing model's picker row points to Settings >
    /// Models exactly when Settings > Models offers it there (a row it shows,
    /// not one hidden for memory); otherwise it gives the memory reason.
    @Test @MainActor func thePickerPointsToSettingsOnlyWhereSettingsOffersTheModel() async {
        for gigabytes: UInt64 in [8, 16, 24, 32, 64] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            let installs = NativeInstallManager(destination: temporaryDirectory(),
                                                sources: NativeInstallSource.product,
                                                installer: ScriptedNativeInstaller(holds: 0),
                                                policy: DownloadManager.Policy(memoryFit: fit))
            let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [], physicalMemory: gigabytes << 30),
                                       downloads: DownloadManager(destination: temporaryDirectory(), allowedHosts: []),
                                       installs: installs, settings: AppSettings(store: InMemorySettingsStore()),
                                       memoryFit: fit, chipName: nil)
            await library.refresh()
            let options = EngineService.options(catalog: EngineCatalog(models: []), status: EngineHostStatus(),
                                                physicalMemory: gigabytes << 30)
            for model in AppModel.engineModels {
                guard let row = library.row(for: model),
                      case .notInstalled(let reason)? = options.first(where: { $0.model == model })?.availability
                else { Issue.record("\(model) at \(gigabytes) GB: no row or option"); continue }
                let offered = row.state == .downloadable && row.fit != .tooLarge
                #expect(reason.hasSuffix("in Settings > Models.") == offered,
                        "\(model) at \(gigabytes) GB: \(reason), row \(row.state) \(row.fit)")
            }
        }
        // On 8 GB, MiniCPM5 15B and Maple are too large to offer.
        let at8 = EngineService.options(catalog: EngineCatalog(models: []), status: EngineHostStatus(),
                                        physicalMemory: 8 << 30)
        for model: AppModel in [.minicpm5_15b, .maple] {
            #expect(at8.first { $0.model == model }?.availability == .notInstalled(reason: MemoryFit.tooLargeReason))
        }
    }

    /// Part 1 alone: the engine skips the model with its own wording, and the
    /// picker says instead that a file is missing and where to download it.
    @Test func withOnlyPartOneThePickerSaysAFileIsMissing() throws {
        let engineReason = "incomplete split GGUF: Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf is missing"
        let reason = EngineService.unavailableReason(engineReason, for: .qwen4)
        #expect(reason == "One of its two files is missing. Download it in Settings > Models.")
        #expect(!reason.contains("GGUF"))
        // Any other engine reason passes through unchanged.
        #expect(EngineService.unavailableReason("arch mismatch", for: .qwen4) == "arch mismatch")
        // The picker's options go through it.
        let catalog = EngineCatalog(models: [], skipped: [EngineCatalogSkip(
            location: URL(fileURLWithPath: "/lib/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"),
            reason: engineReason, modelID: EngineProductSlot.qwen4.modelID)])
        let rows = EngineService.options(catalog: catalog, status: EngineHostStatus(), physicalMemory: 32 << 30)
        #expect(rows.first { $0.model == .qwen4 }?.availability == .notInstalled(reason: reason))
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
