import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// Old answers retain their attribution. The developer backend can still
/// account for the install, but the product never advertises or loads it.
@Suite struct Inkling2AppModelTests {
    static let reason32 = "Needs a Mac with 32 GB of memory or more."
    static let installSize: UInt64 = 17_650_000_000

    @Test func itRemainsReadableOnlyAsHistoricalAttribution() {
        let model = AppModel.inkling2Mini
        #expect(model.modelID == EngineProductSlot.inkling2Mini.modelID)
        #expect(AppModel(modelID: "inkling-2-mini-ud-q4_k_xl") == .inkling2Mini)
        #expect(model.isEngineModel && !model.isCurrent)
        #expect(AppModel.currentSelection(model.rawValue) == nil)
        #expect(DownloadSource.product[model] == nil)
        #expect(NativeInstallSource.product[model] == nil)
        #expect(model.group == .alsoOnThisMac)
        #expect(AppModel.engineModels.filter { $0.group == .alsoOnThisMac } == [.minicpm5_15b, .swiftQwen4])
        #expect(AppModel.engineModels.filter { $0.group == .recommended } == [.gemma4_12b])
        // Not a preview (only Maple is), and no stray "Mini" after its name.
        #expect(model.engineLabel == "Mference" && !model.isPreview && model.supportsThinking)
        #expect(model.name == "Inkling 2 Mini" && model.shortName == "Inkling 2" && model.detail == "Looped MoE")
        #expect(AppModel.allCases.filter(\.isPreview) == [.maple])
        #expect(model.summary == "Deep-tier mixture-of-experts model.")
    }

    @Test func theLegacyRuntimeStillAccountsForResidentAndStagedExperts() {
        for gigabytes: UInt64 in [8, 16, 24] {
            let memory = gigabytes << 30
            #expect(EngineService.memoryGateReason(.inkling2Mini, physicalMemory: memory) == Self.reason32)
            let fit = MemoryFit(physicalMemory: memory)
            #expect(!fit.isOffered(.inkling2Mini))
            #expect(fit.notOfferedReason(.inkling2Mini) == Self.reason32)
            #expect(fit.verdict(for: .inkling2Mini, sizeBytes: Self.installSize) == .tooLarge)
        }
        #expect(EngineService.memoryGateReason(.inkling2Mini, physicalMemory: (32 << 30) - 1) == Self.reason32)
        for gigabytes: UInt64 in [32, 48, 64] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            #expect(EngineService.memoryGateReason(.inkling2Mini, physicalMemory: gigabytes << 30) == nil)
            #expect(fit.verdict(for: .inkling2Mini, sizeBytes: Self.installSize) == .fits)
        }
        // The runtime's figures (its expert residency plan, 32K context):
        // below 48 GB the looped core, three staging slabs (2.28 GB each at
        // 32 GB: decision 6 sizes them to the 40% expert guard), the dense
        // weights and state, about 16.9 GB before context plus 1 GiB of global KV;
        // from 48 GB the whole install plus the same state.
        let at32 = MemoryFit(physicalMemory: 32 << 30).estimatedResidentBytes(.inkling2Mini, sizeBytes: Self.installSize)
        #expect(at32 == EngineService.runtimeResidentEstimate(.inkling2Mini, sizeBytes: Self.installSize,
                                                              physicalMemory: 32 << 30))
        #expect(at32 > 13_000_000_000 && at32 < 18_200_000_000)
        let at48 = MemoryFit(physicalMemory: 48 << 30).estimatedResidentBytes(.inkling2Mini, sizeBytes: Self.installSize)
        #expect(at48 > 19_800_000_000 && at48 < 20_300_000_000)
        // Every other model keeps the app's own profile.
        #expect(EngineService.runtimeResidentEstimate(.minicpm5, sizeBytes: 1 << 30, physicalMemory: 32 << 30) == nil)
        #expect(MemoryFit(physicalMemory: 32 << 30).estimatedResidentBytes(.minicpm5, sizeBytes: 10_000_000_000)
                == 10_000_000_000 + (1_024 << 20))
        // The other models' gates are unchanged.
        #expect(EngineService.memoryGateReason(.minicpm5, physicalMemory: 8 << 30) == nil)
        #expect(EngineService.memoryGateReason(.maple, physicalMemory: 8 << 30) == nil)
        #expect(EngineService.memoryGateReason(.deep, physicalMemory: 24 << 30) == nil)
        #expect(EngineService.memoryGateReason(.deep, physicalMemory: 16 << 30) != nil)
    }

    @Test(arguments: [UInt64(16), 32, 48, 64])
    func thePickerExcludesEvenAnInstalledCopy(_ gigabytes: UInt64) {
        let catalog = AppServices.fakeCatalog([.inkling2Mini, .gemma4_12b])
        let options = EngineService.options(catalog: catalog, status: EngineHostStatus(),
                                            physicalMemory: gigabytes << 30)
        #expect(options.map(\.model) == AppModel.engineModels)
        #expect(options.first { $0.model == .gemma4_12b }?.availability == .ready)
        #expect(!options.contains { $0.model == .inkling2Mini })
    }

    @Test func skippedOrMissingHistoricalInstallsNeverOfferRecovery() {
        let skipped = EngineCatalogSkip(location: URL(fileURLWithPath: "/lib/inkling2mini.gturbo"),
                                         reason: "not runnable (x): y", modelID: "inkling-2-mini-ud-q4_k_xl")
        for catalog in [EngineCatalog(models: []), EngineCatalog(models: [], skipped: [skipped])] {
            let rows = EngineService.options(catalog: catalog, status: EngineHostStatus(), physicalMemory: 32 << 30)
            #expect(!rows.contains { $0.model == .inkling2Mini || $0.model == .maple })
            #expect(rows.map(\.model) == AppModel.engineModels)
        }
    }
}
