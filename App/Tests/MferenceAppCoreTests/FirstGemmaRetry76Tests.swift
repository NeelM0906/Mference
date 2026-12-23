import Foundation
import MferenceEngine
import Synchronization
import Testing
@testable import MferenceAppCore

@Suite struct FirstGemmaRetry76Tests {
    private struct Unavailable: Error {}

    // The first-run and Settings retry buttons both end at ModelLibrary.retryLoad.
    // Only the local file listing, headers and load outcomes are scripted.
    @MainActor @Test(arguments: [false, true])
    func retryAfterFirstLoadFindsAnAlreadyInstalledOfflineCopy(customDisappears: Bool) async throws {
        let model = AppModel.gemma4_12b
        let memory: UInt64 = 16 << 30
        let custom = temporaryDirectory().standardizedFileURL
        defer { try? FileManager.default.removeItem(at: custom) }
        let managed = custom.appending(path: "managed", directoryHint: .isDirectory)
        let pin = ProductWeights.gemmaR4
        // Retry checks the original directory entry before trusting another location.
        let marker = custom.appending(path: pin.fileName, directoryHint: .notDirectory)
        try Data([7]).write(to: marker)
        let present = Mutex(true)
        let discover: @Sendable () -> EngineCatalog = {
            let files = EngineCatalogDiscovery.FileSystem(
                childDirectories: { _ in [] },
                ggufFiles: { root in
                    if root.path == custom.path && !present.withLock({ $0 }) { return [] }
                    return [root.appending(path: pin.fileName, directoryHint: .notDirectory)]
                },
                probe: { _ in .notAModelDirectory }, checkpointID: { _ in nil },
                readGGUF: { _ in
                    EngineGGUFMetadata(architecture: "gemma4", contextLength: 8192, tensorCount: 1, nextNTensorCount: 0)
                }, size: { _ in pin.sizeBytes })
            return EngineCatalogDiscovery.discover(roots: [], ggufDirectories: [custom, managed],
                                                     fileSystem: files, physicalMemory: memory)
        }
        let journal = FakeEngineJournal()
        let external = FakeEngineBackend(engine: .llamaCpp, journal: journal)
        let local = FakeEngineBackend(engine: .llamaCpp, journal: journal)
        let service = EngineService(discover: discover, makeHost: { catalog, observer in
            let root = catalog.descriptor(for: model.modelID)?.location.deletingLastPathComponent()
            let backend = root?.path == custom.path ? external : local
            return EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: memory)
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.offlineMode = true
        let library = ModelLibrary(engine: service, downloads: nil, settings: settings,
                                   memoryFit: MemoryFit(physicalMemory: memory), chipName: "Fixture")
        await library.refresh()
        try #require(library.row(for: model)?.location?.deletingLastPathComponent().path == custom.path)
        // Lose the first root after the picker lists it, before the first load.
        if customDisappears { try FileManager.default.removeItem(at: marker) }
        present.withLock { $0 = !customDisappears }
        external.setScript(FakeEngineScript(loadError: Unavailable()), for: model.modelID)
        await #expect(throws: EngineServiceError.self) { try await service.load(model) }
        await library.refresh()
        try #require(library.row(for: model)?.loadFailure != nil)
        if !customDisappears { external.setScript(FakeEngineScript(), for: model.modelID) }
        let expected = customDisappears ? managed : custom
        // A cold scan already resolves the right copy. It cannot update the service's cached catalog.
        let fresh = discover().descriptor(for: model.modelID)?.location.deletingLastPathComponent()
        try #require(fresh?.path == expected.path)

        library.retryLoad(model)
        let outcome = await waitForStatus(service) { status in
            status.phase == .ready || (status.phase == .empty &&
                journal.entries.filter { $0 == .loadFailed(model.modelID) }.count == 2)
        }
        try #require(outcome != nil)
        await library.refresh()
        #expect(service.status.residentModel == model)
        #expect(library.row(for: model)?.location?.deletingLastPathComponent().path == expected.path)
        #expect(library.row(for: model)?.availability == .loaded)
        #expect(library.row(for: model)?.loadFailure == nil)
        #expect(journal.entries.filter { $0 == .loadStarted(model.modelID) }.count == 2)
        #expect(settings.offlineMode && settings.defaultModel == model)
        await service.shutdown()
    }
}
