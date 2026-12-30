import Foundation
import MferenceAppCore
import MferenceEngine
import Testing

@Suite struct ModelsPickerTests {
    @Test @MainActor func staleInjectedRowsCannotBeWarmed() async {
        let engine = ScriptedEngineService(options: [
            ModelOption(model: .quick, availability: .ready),
            ModelOption(model: .gemma4_12b, availability: .ready)
        ])
        let picker = ModelPickerModel(engine: engine, selected: .quick, physicalMemory: 32 << 30)
        await picker.refresh()
        #expect(picker.selected == .gemma4_12b)
        #expect(picker.row(for: .quick) == nil)
        #expect(!picker.select(.quick))
    }

    @Test @MainActor func rowsAreGroupedAndShowInstallState() async {
        let engine = AppServices.fakeEngine(installed: [.gemma4_12b])
        let picker = ModelPickerModel(engine: engine, selected: .gemma4_12b, physicalMemory: 32 << 30)
        await picker.refresh()
        #expect(picker.recommended.map(\.model) == [.gemma4_12b])
        #expect(picker.alsoOnThisMac.map(\.model) == [.minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B])
        #expect(picker.row(for: .quick) == nil)
        #expect(picker.row(for: .minicpm5_15b)?.statusText == "Not installed")
        #expect(picker.row(for: .gemma4_12b)?.statusText == "Ready")
        #expect(picker.row(for: .gemma4_12b)?.isSelected == true)
        #expect(picker.row(for: .swiftQwen4)?.statusText == "Not installed")
        #expect(picker.row(for: .swiftQwen4)?.isSelectable == false)
    }

    @Test @MainActor func pickingWarmsTheModelAndRowsFollowTheEngine() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let engine = AppServices.fakeEngine(scripts: [AppModel.swiftQwen4.modelID: FakeEngineScript(loadStarted: started,
                                                                                               loadGate: gate)])
        let picker = ModelPickerModel(engine: engine, selected: .gemma4_12b, physicalMemory: 32 << 30)
        await picker.refresh()
        let follow = Task { await picker.run() }
        defer { follow.cancel() }
        #expect(picker.select(.swiftQwen4))
        try await started.wait()
        await waitUntil { picker.row(for: .swiftQwen4)?.state == .loading }
        #expect(picker.isSelectedModelLoading)
        gate.open()
        await waitUntil { picker.row(for: .swiftQwen4)?.state == .loaded }
        #expect(picker.row(for: .swiftQwen4)?.isSelected == true)
        #expect(picker.row(for: .gemma4_12b)?.isSelected == false)
        #expect(picker.isSelectedModelLoading == false)
    }

    @Test @MainActor func notInstalledCannotBePicked() async {
        let picker = ModelPickerModel(engine: AppServices.fakeEngine(installed: [.gemma4_12b]), selected: .gemma4_12b, physicalMemory: 32 << 30)
        await picker.refresh()
        #expect(picker.select(.swiftQwen4) == false)
        #expect(picker.selected == .gemma4_12b)
    }

    @Test @MainActor func nothingIsPickedBeforeTheRowsAreKnown() {
        let picker = ModelPickerModel(engine: AppServices.fakeEngine(), selected: .gemma4_12b, physicalMemory: 32 << 30)
        #expect(picker.select(.swiftQwen4) == false)
        #expect(picker.selected == .gemma4_12b)
    }

    @Test @MainActor func supersededPicksAreNotLoaded() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let journal = FakeEngineJournal()
        let engine = AppServices.fakeEngine(scripts: [AppModel.minicpm5_15b.modelID: FakeEngineScript(loadStarted: started,
                                                                                                     loadGate: gate)],
                                            journal: journal)
        let picker = ModelPickerModel(engine: engine, selected: .gemma4_12b, physicalMemory: 32 << 30)
        await picker.refresh()
        picker.select(.minicpm5_15b)
        try await started.wait()
        // Two picks while MiniCPM5 loads. Only the last one matters.
        picker.select(.swiftQwen4)
        picker.select(.gemma4_12b)
        gate.open()
        await waitUntil { engine.status.residentModel == .gemma4_12b }
        #expect(!journal.entries.contains(.loadStarted(AppModel.swiftQwen4.modelID)))
        #expect(journal.maxLiveModels == 1)
    }

    @Test @MainActor func swiftNeedsThirtyTwoGigabytes() async {
        let engine = AppServices.fakeEngine()
        let picker = ModelPickerModel(engine: engine, selected: .gemma4_12b, physicalMemory: 16 << 30)
        await picker.refresh()
        #expect(picker.row(for: .swiftQwen4)?.statusText == "Needs 32 GB or more")
        #expect(picker.select(.swiftQwen4) == false)
        #expect(picker.row(for: .gemma4_12b)?.isSelectable == true)
    }

    @Test @MainActor func failedWarmUpShowsTheMessage() async {
        struct Boom: Error, CustomStringConvertible { var description: String { "no memory" } }
        let engine = AppServices.fakeEngine(scripts: [AppModel.swiftQwen4.modelID: FakeEngineScript(loadError: Boom())])
        let picker = ModelPickerModel(engine: engine, selected: .gemma4_12b, physicalMemory: 32 << 30)
        await picker.refresh()
        picker.select(.swiftQwen4)
        await waitUntil { picker.loadError != nil }
        #expect(picker.loadError == EngineServiceError.loadFailed("no memory").userMessage)
    }
}

/// Polls `condition` on the main actor, yielding between checks, for up to
/// five seconds.
@MainActor
func waitUntil(_ condition: () -> Bool) async {
    await waitUntil("the condition", timeout: .seconds(5)) { condition() }
}
