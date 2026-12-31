import Foundation
import Testing
@testable import MferenceAppCore

@Suite @MainActor struct ProductLineupTests {
    private let selected = ["gemma4-12b-mference-v2-r4-q4_k_m", "minicpm5-15b-a2.5b-q4_k_m", "swift-qwen4-35b-a3b-iq2_s", "k2-horizon-3.7b-pareto-q5_k_m",
                            "muse-glimmer-1.5-30b-exact-qad-2.5bpw"]

    @Test func theOnlyThreeModelsAreAlsoTheOnesOfferedForInstall() async {
        #expect(AppModel.engineModels.map(\.modelID) == selected)
        #expect(Set(DownloadSource.product.keys.map(\.modelID)) == Set(selected))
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

    @Test func mezzoKeepsItsIdentityAndDownloadsBothFilesFromOneRevision() throws {
        let mezzo = AppModel.gemma4_12b
        #expect(mezzo.rawValue == "gemma4_12b" && mezzo.modelID == selected[0])
        #expect(mezzo.name == "Mezzo" && mezzo.shortName == "Mezzo 12B" && mezzo.detail == "Gemma 4 12B")
        let model = try #require(DownloadSource.product[mezzo])
        let vision = try #require(DownloadSource.imageUnderstanding[mezzo])
        #expect(model.localFileName != vision.localFileName)
        for source in [model, vision] {
            #expect(source.repository == "LordNeel/Mference-Mezzo-12B-GGUF")
            #expect(source.revision == "713e28af1d89f7c1554ec48d92773c3fd0e3acc5")
            #expect(source.url.lastPathComponent == source.localFileName)
        }
    }

    @Test func picoKeepsItsIdentityAndCreditsK2Horizon() async throws {
        let pico = AppModel.k2Horizon_3_7b
        #expect(pico.name == "Pico" && pico.shortName == "Pico 3.7B" && pico.detail == "K2-Horizon 3.7B")
        #expect(pico.rawValue == "k2Horizon_3_7b" && pico.modelID == selected[3])
        let source = try #require(DownloadSource.product[pico])
        #expect(source.repository == "LordNeel/Mference-Pico-3.7B-GGUF")
        #expect(source.fileName == "K2-Horizon-3.7B-Pareto-Q5_K_M.gguf" && source.licence == "Apache 2.0")
        let row = ModelLibraryRow(model: pico, state: .installed, sizeBytes: 1, isDefault: false, fit: .fits)
        #expect(row.title == "Pico · 3.7B")
        for text in [pico.name, pico.shortName, pico.detail, pico.summary, pico.purpose, row.title] {
            #expect(!text.contains("Pareto"))
        }
        // Mail and calendar results name the model that wrote them.
        let (engine, _) = EngineServiceTests.service(installed: [pico])
        #expect(try await AppleModelService.live(engine: engine).activeModel().get().label == "Pico 3.7B")
        await engine.shutdown()
    }

    @Test func groupingNeverResurrectsOldModels() {
        for grouping in ModelPickerGrouping.allCases {
            #expect(grouping.sections(for: AppModel.allCases).flatMap(\.models) == AppModel.engineModels)
        }
    }
}
