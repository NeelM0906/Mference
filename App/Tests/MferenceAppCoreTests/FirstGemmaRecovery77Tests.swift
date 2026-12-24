import Foundation
import MferenceEngine
import Synchronization
import Testing
@testable import MferenceAppCore

@MainActor @Suite struct FirstGemmaRecovery77Tests {
    private struct LoadFailed: Error {}

    @Test(arguments: ["preferred", "managed", "bothMissing", "newChoice", "cancelScan",
                      "wake", "pickLoaded", "userRetry", "shutdown"])
    func oneOfflineRetryStaysOnTheSameProduct(_ path: String) async throws {
        let model = AppModel.gemma4_12b
        let memory: UInt64 = 16 << 30
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: ProductWeights.gemmaR4.fileName)
        try Data([7]).write(to: file) // Only lstat sees this synthetic marker.
        let managed = root.appending(path: "managed").appending(path: file.lastPathComponent)
        func gemma(_ url: URL) -> EngineModelDescriptor {
            let metadata = EngineGGUFMetadata(architecture: "gemma4", contextLength: 8192,
                                               tensorCount: 1, nextNTensorCount: 0)
            return EngineModelDescriptor(id: model.modelID, displayName: model.name, engine: .llamaCpp,
                format: .gguf(metadata), location: url, sizeBytes: ProductWeights.gemmaR4.sizeBytes,
                contextLength: 8192, product: .gemma4_12b)
        }
        let mini = FakeEngineBackend.descriptor(id: AppModel.minicpm5_15b.modelID,
                                                engine: .llamaCpp, product: .minicpm5_15b)
        let initial = EngineCatalog(models: [gemma(file), mini])
        let next = EngineCatalog(models: path == "bothMissing" ? [mini] : [gemma(managed), mini])
        let scans = Mutex(0)
        let hold = DispatchSemaphore(value: 0)
        defer { hold.signal() }
        let journal = FakeEngineJournal()
        let preferred = FakeEngineBackend(engine: .llamaCpp, journal: journal)
        let alternate = FakeEngineBackend(engine: .llamaCpp, journal: journal)
        let service = EngineService(discover: {
            let run = scans.withLock { count in count += 1; return count }
            if run == 2, !["preferred", "managed", "bothMissing"].contains(path) {
                if hold.wait(timeout: .now() + 12) == .timedOut { Issue.record("Discovery gate timed out") }
            }
            return run == 1 ? initial : next
        }, makeHost: { catalog, observer in
            let backend = catalog.descriptor(for: model.modelID)?.location == file ? preferred : alternate
            return EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: memory)
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.offlineMode = true
        let library = ModelLibrary(engine: service, downloads: nil, settings: settings,
                                   memoryFit: MemoryFit(physicalMemory: memory), chipName: "Fixture")
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 newChatDefaults: settings)
        chat.start()
        defer { chat.stopObserving() }
        chat.draft = "Keep this question."
        await library.refresh()
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        try #require(library.row(for: model)?.location == file && chat.model == model)
        if path != "preferred" { try FileManager.default.removeItem(at: file) }
        preferred.setScript(FakeEngineScript(loadError: LoadFailed()), for: model.modelID)
        await #expect(throws: EngineServiceError.self) { try await service.load(model) }
        await library.refresh()
        let initialError = try #require(library.row(for: model)?.loadFailure)
        if path == "preferred" { preferred.setScript(FakeEngineScript(), for: model.modelID) }

        if path == "cancelScan" || path == "shutdown" {
            let revision = service.status.catalogRevision
            let scan = Task { await service.prepareGemmaRetry(at: file) }
            try await ChatPipelineTests.waitUntil { scans.withLock { $0 } == 2 }
            if path == "shutdown" { await service.shutdown() } else { scan.cancel() }
            hold.signal()
            if case .ready = await scan.value { Issue.record("Stale scan accepted") }
            #expect(service.status.catalogRevision == revision)
            let options = await service.models()
            #expect(options.first { $0.model == model }?.location == file)
            await service.shutdown()
            return
        }
        // Establish an already active MiniCPM before the click. This library reads
        // its rows on refresh, so the failed Gemma row is still available.
        if path == "pickLoaded" || path == "userRetry" {
            try await service.load(.minicpm5_15b)
            try await ChatPipelineTests.waitUntil { chat.option(for: .minicpm5_15b)?.availability == .loaded }
            if path == "userRetry" { chat.selectModel(.minicpm5_15b) }
        }
        let revision = service.status.catalogRevision
        library.retryLoad(model)
        if path == "wake" || path == "pickLoaded" || path == "userRetry" {
            try await ChatPipelineTests.waitUntil { scans.withLock { $0 } == 2 }
            if path == "wake" {
                // A newer load with no preference write.
                try await service.load(.minicpm5_15b)
            } else if path == "pickLoaded" {
                // A newer preference with no load. MiniCPM is already resident.
                chat.selectModel(.minicpm5_15b)
            } else {
                // Neither settings change is a new model choice.
                settings.webSearchEnabled.toggle()
                settings.offlineMode = false
                settings.offlineMode = true
            }
            hold.signal()
            try await ChatPipelineTests.waitUntil { library.row(for: model)?.loadFailure != initialError }
            let requested = path == "userRetry"
            #expect(service.status.residentModel == (requested ? model : .minicpm5_15b))
            #expect(journal.entries.filter { $0 == .loadStarted(model.modelID) }.count == (requested ? 2 : 1))
            if !requested { #expect(service.status.catalogRevision == revision) }
            #expect(chat.model == (path == "wake" ? model : .minicpm5_15b))
            if path != "wake" { #expect(settings.lastChatModel == .minicpm5_15b) }
            #expect(chat.selectedID == nil && chat.draft == "Keep this question." && settings.offlineMode)
            await service.shutdown()
            return
        }
        if path == "newChoice" {
            // Exercise the real Settings retry and let a newer picker load finish while discovery runs.
            try await ChatPipelineTests.waitUntil { scans.withLock { $0 } == 2 }
            chat.selectModel(.minicpm5_15b)
            let picked = await waitForStatus(service) { $0.residentModel == .minicpm5_15b && $0.phase == .ready }
            try #require(picked != nil && chat.model == .minicpm5_15b)
            hold.signal()
            // This library does not follow updates. Its row changes when the retry calls refreshOptions.
            try await ChatPipelineTests.waitUntil { library.row(for: model)?.loadFailure != initialError }
            #expect(service.status.residentModel == .minicpm5_15b)
            #expect(journal.entries.filter { $0 == .loadStarted(model.modelID) }.count == 1)
            #expect(chat.model == .minicpm5_15b && settings.lastChatModel == .minicpm5_15b)
            #expect(chat.selectedID == nil && chat.draft == "Keep this question.")
            await service.shutdown()
            return
        }
        try await ChatPipelineTests.waitUntil {
            library.row(for: model)?.loadFailure != initialError ||
                journal.entries.filter { $0 == .loadFailed(model.modelID) }.count == 2
        }
        await library.refresh()
        let row = try #require(library.row(for: model))
        if path == "bothMissing" {
            let reason = try #require(row.loadFailure)
            #expect(reason.contains("Reconnect") && !reason.contains(root.path))
            #expect(service.status.residentModel == nil)
            #expect(journal.entries == [.loadStarted(model.modelID), .loadFailed(model.modelID)])
        } else {
            #expect(row.location == (path == "preferred" ? file : managed))
            #expect(row.loadFailure == nil && row.availability == .loaded)
            #expect(service.status.residentModel == model)
            #expect(journal.entries == [.loadStarted(model.modelID), .loadFailed(model.modelID),
                                        .loadStarted(model.modelID), .loadFinished(model.modelID)])
        }
        let count = scans.withLock { $0 }
        #expect(count == (path == "preferred" ? 1 : 2))
        #expect(settings.offlineMode && settings.defaultModel == model && settings.lastChatModel == nil)
        #expect(chat.model == model && chat.selectedID == nil && chat.draft == "Keep this question.")
        await service.shutdown()
    }
}
