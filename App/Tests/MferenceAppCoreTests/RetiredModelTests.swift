import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// Models the app no longer offers stay readable as the author of old
/// answers, and nothing offers, sizes or loads them.
@Suite struct RetiredModelTests {
    static let retired = AppModel.allCases.filter { !$0.isCurrent && $0 != .apple }

    @Test func theyRemainOnlyAsHistoricalAttribution() {
        #expect(!Self.retired.isEmpty)
        for model in Self.retired {
            #expect(AppModel(modelID: model.modelID) == model)
            #expect(!model.name.isEmpty && !model.shortName.isEmpty && !model.summary.isEmpty)
            #expect(EngineProductSlot(modelID: model.modelID) == nil)
            #expect(AppModel.currentSelection(model.rawValue) == nil)
            #expect(DownloadSource.product[model] == nil)
            #expect(DownloadSource.imageUnderstanding[model] == nil)
            #expect(EngineService.runtimeResidentEstimate(model, sizeBytes: 1 << 30) == nil)
        }
        #expect(AppModel.engineModels.filter { $0.group == .alsoOnThisMac }
            == [.minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B])
        #expect(AppModel.engineModels.filter { $0.group == .recommended } == [.gemma4_12b])
    }

    @Test(arguments: [UInt64(16), 32, 48, 64])
    func thePickerExcludesEvenAnInstalledCopy(_ gigabytes: UInt64) {
        let catalog = AppServices.fakeCatalog(Self.retired + [.gemma4_12b])
        let options = EngineService.options(catalog: catalog, status: EngineHostStatus(),
                                            physicalMemory: gigabytes << 30)
        #expect(options.map(\.model) == AppModel.engineModels)
        #expect(options.first { $0.model == .gemma4_12b }?.availability == .ready)
    }
}
