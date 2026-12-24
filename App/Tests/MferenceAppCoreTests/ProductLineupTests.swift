import Foundation
import Testing
@testable import MferenceAppCore

@Suite @MainActor struct ProductLineupTests {
    private let selected = ["gemma4-12b-mference-v2-r4-q4_k_m", "minicpm5-15b-a2.5b-q4_k_m", "swift-qwen4-35b-a3b-iq2_s"]

    @Test func theOnlyThreeModelsAreAlsoTheOnesOfferedForInstall() async {
        #expect(AppModel.engineModels.map(\.modelID) == selected)
        #expect(Set(DownloadSource.product.keys.map(\.modelID)) == Set(selected))
        #expect(NativeInstallSource.product.isEmpty)
        let (service, _) = EngineServiceTests.service()
        let models = await service.models()
        #expect(models.map(\.model.modelID) == selected)
        #expect(models.allSatisfy { $0.availability == .ready })
    }

    @Test func selectedModelMigratesWithoutLosingHistory() throws {
        let fresh = AppSettings(store: InMemorySettingsStore())
        #expect(fresh.defaultModel.modelID == selected[0])
        for old in ["quick", "deep", "qwen4", "minicpm5", "minicpm5_1b", "apple", "maple", "inkling2Mini", "bonsai27b"] {
            let store = InMemorySettingsStore(["defaultModel": old, "lastChatModel": old,
                "offlineMode": true, "hasCompletedFirstRun": true])
            let settings = AppSettings(store: store)
            #expect(settings.defaultModel.modelID == selected[0])
            #expect(settings.lastChatModel == nil || settings.lastChatModel == settings.defaultModel)
            #expect(settings.offlineMode && settings.hasCompletedFirstRun)
            // An old answer retains the identity of the model that actually wrote it.
            #expect(try JSONDecoder().decode(AppModel.self, from: JSONEncoder().encode(old)).rawValue == old)
        }
        let retained = AppSettings(store: InMemorySettingsStore(["defaultModel": "minicpm5_15b"]))
        #expect(retained.defaultModel.modelID == selected[1])
    }
    @Test func approvedBackgroundModelPrefersTheResidentAndNeverStartsASwap() async throws {
        let (engine, _) = EngineServiceTests.service()
        #expect(await engine.everydayModel()?.model == .gemma4_12b)
        #expect(await engine.everydayModel(residentOnly: true) == nil)
        let assistant = AppleModelService.live(engine: engine)
        #expect(try await assistant.activeModel().get().label == AppModel.gemma4_12b.shortName)
        try await engine.load(.minicpm5_15b)
        #expect(await engine.everydayModel(residentOnly: true)?.model == .minicpm5_15b)
        #expect(try await assistant.activeModel().get().label == AppModel.minicpm5_15b.shortName)
        #expect(await WeekModelPicker(engine: engine).pick()?.label == AppModel.minicpm5_15b.shortName)
        await engine.shutdown()
    }

    @Test func legacyOnlyIsUnavailableAndSecondaryInstallCanWorkAlone() async throws {
        let (retired, _) = EngineServiceTests.service(installed: [.quick, .minicpm5, .apple])
        #expect(await retired.everydayModel() == nil)
        #expect(await WeekModelPicker(engine: retired).pick() == nil)
        await retired.shutdown()
        let (secondary, _) = EngineServiceTests.service(installed: [.swiftQwen4])
        #expect(await secondary.everydayModel()?.model == .swiftQwen4)
        #expect(try await AppleModelService.live(engine: secondary).activeModel().get().label == AppModel.swiftQwen4.shortName)
        await secondary.shutdown()
    }

    @Test func groupingNeverResurrectsOldModels() {
        for grouping in ModelPickerGrouping.allCases {
            #expect(grouping.sections(for: AppModel.allCases).flatMap(\.models) == AppModel.engineModels)
        }
    }
}
