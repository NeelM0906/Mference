import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

@Suite struct ModelsImportTests {
    /// A tiny "GGUF" and the pinned source it matches.
    static func fixture(_ model: AppModel = .gemma4_12b, bytes: Int = 64_000, seed: UInt8 = 3)
        -> (data: Data, source: DownloadSource) {
        let data = Data("GGUF".utf8) + fakeModelBytes(bytes - 4, seed: seed)
        let name = "fixture-" + model.modelID + ".gguf"
        let source = DownloadSource(model: model, repository: "test/test", revision: "abc", fileName: name,
                                    sizeBytes: UInt64(data.count), sha256: sha256Hex(data), licence: "Apache 2.0")
        return (data, source)
    }

    static func importer(_ destination: URL, _ sources: [DownloadSource]) -> ModelFileImporter {
        ModelFileImporter(destination: destination, sources: sources, availableBytes: { _ in 1 << 40 })
    }

    static func visibleFiles(_ directory: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []).sorted()
    }

    @Test func validFileIsCopiedAndTheOriginalKept() async throws {
        let (data, source) = Self.fixture()
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        // The person's file may have any name.
        let original = picked.appending(path: "my-quick-model.gguf")
        try data.write(to: original)

        let model = try await Self.importer(destination, [source]).importFile(at: original)
        #expect(model == .gemma4_12b)
        #expect(try Data(contentsOf: destination.appending(path: source.fileName)) == data)
        #expect(try Data(contentsOf: original) == data, "the original is untouched")
        #expect(Self.visibleFiles(destination) == [source.fileName], "no staging file is left")
    }

    /// Either part of a split GGUF (Qwen4) can be added, each under its own
    /// saved name, not the repository path.
    @Test func bothPartsOfASplitFileAreAddedUnderTheirOwnNames() async throws {
        let first = Data("GGUF".utf8) + fakeModelBytes(40_000, seed: 11)
        let second = Data("GGUF".utf8) + fakeModelBytes(30_000, seed: 12)
        let source = DownloadSource(
            model: .swiftQwen4, repository: "test/test", revision: "abc", fileName: "dir/s-00001-of-00002.gguf",
            sizeBytes: UInt64(first.count), sha256: sha256Hex(first), licence: "Apache 2.0",
            localFileName: "s-00001-of-00002.gguf",
            parts: [.init(repository: "test/test", revision: "abc", fileName: "dir/s-00002-of-00002.gguf",
                          sizeBytes: UInt64(second.count), sha256: sha256Hex(second))])
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let one = picked.appending(path: "one.gguf")
        let two = picked.appending(path: "two.gguf")
        try first.write(to: one)
        try second.write(to: two)
        let importer = Self.importer(destination, [source])
        #expect(try await importer.importFile(at: two) == .swiftQwen4)
        #expect(try await importer.importFile(at: one) == .swiftQwen4)
        #expect(Self.visibleFiles(destination) == ["s-00001-of-00002.gguf", "s-00002-of-00002.gguf"])
        #expect(try Data(contentsOf: destination.appending(path: "s-00002-of-00002.gguf")) == second)
    }

    @Test func notAGGUFIsRefused() async throws {
        let (_, source) = Self.fixture()
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let file = picked.appending(path: "notes.gguf")
        try Data(repeating: 7, count: Int(source.sizeBytes)).write(to: file)
        await #expect(throws: ModelImportError.notGGUF) {
            try await Self.importer(destination, [source]).importFile(at: file)
        }
        #expect(Self.visibleFiles(destination).isEmpty)
    }

    @Test func unknownGGUFIsRefused() async throws {
        let (_, source) = Self.fixture()
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        // Same size, different contents: the hash decides.
        let (other, _) = Self.fixture(seed: 9)
        let file = picked.appending(path: source.fileName)
        try other.write(to: file)
        await #expect(throws: ModelImportError.notAProductModel) {
            try await Self.importer(destination, [source]).importFile(at: file)
        }
        // A different size is refused without hashing.
        let small = picked.appending(path: "small.gguf")
        try (Data("GGUF".utf8) + Data(count: 10)).write(to: small)
        await #expect(throws: ModelImportError.notAProductModel) {
            try await Self.importer(destination, [source]).importFile(at: small)
        }
        #expect(Self.visibleFiles(destination).isEmpty)
    }

    /// The refusal says which file to add for any model, not only Quick or
    /// Deep: the one its row downloads, either part of a split one. It names
    /// no models, so it never offers one this Mac does not.
    @Test func theRefusalSaysWhichFileToAddForAnyModel() throws {
        let message = try #require(ModelImportError.notAProductModel.errorDescription)
        #expect(message.contains("Settings > Models"))
        #expect(message.contains("either part"))
        for model in AppModel.engineModels {
            #expect(!message.contains(model.name), "\(model)")
        }
    }

    /// A file of a model this Mac does not offer (Deep on 16 GB) is refused
    /// with the memory reason before anything is copied: no row would show
    /// it, or remove it.
    @Test @MainActor func aModelThisMacDoesNotOfferIsRefusedBeforeCopying() async throws {
        let (data, source) = Self.fixture(.swiftQwen4)
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let original = picked.appending(path: "deep.gguf")
        try data.write(to: original)
        let fit = MemoryFit(physicalMemory: 16 << 30)
        let downloads = DownloadManager(destination: destination, sources: [.swiftQwen4: source], allowedHosts: [],
                                        policy: .init(memoryFit: fit), availableBytes: { _ in 1 << 40 })
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b]), downloads: downloads,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: fit, chipName: nil)
        let reason = try #require(fit.missingModelReason(.swiftQwen4))
        await #expect(throws: ModelImportError.notOfferedHere(model: "Swift-Qwen4", reason: reason)) {
            try await library.importModelFile(at: original)
        }
        #expect(Self.visibleFiles(destination).isEmpty)
        #expect(ModelImportError.notOfferedHere(model: "Swift-Qwen4", reason: reason).errorDescription
            == "Swift-Qwen4 is not offered on this Mac. \(reason)")
        // On a Mac that offers it, the same file is added.
        let big = MemoryFit(physicalMemory: 64 << 30)
        let bigLibrary = ModelLibrary(
            engine: AppServices.fakeEngine(installed: [.gemma4_12b]),
            downloads: DownloadManager(destination: destination, sources: [.swiftQwen4: source], allowedHosts: [],
                                       policy: .init(memoryFit: big), availableBytes: { _ in 1 << 40 }),
            settings: AppSettings(store: InMemorySettingsStore()), memoryFit: big, chipName: nil)
        #expect(try await bigLibrary.importModelFile(at: original) == .swiftQwen4)
    }

    @Test func identicalFileInPlaceIsLeftAlone() async throws {
        let (data, source) = Self.fixture()
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let original = picked.appending(path: "q.gguf")
        try data.write(to: original)
        let installed = destination.appending(path: source.fileName)
        try await Self.importer(destination, [source]).importFile(at: original)
        let before = try FileManager.default.attributesOfItem(atPath: installed.path)[.modificationDate] as? Date
        try await Self.importer(destination, [source]).importFile(at: original)
        let after = try FileManager.default.attributesOfItem(atPath: installed.path)[.modificationDate] as? Date
        #expect(before == after)
        #expect(Self.visibleFiles(destination) == [source.fileName])
    }

    @Test func aDifferentFileUnderTheNameIsNeverReplaced() async throws {
        let (data, source) = Self.fixture()
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let original = picked.appending(path: "q.gguf")
        try data.write(to: original)
        // The person's own file, or a damaged one: either way it stays.
        let theirs = Data("GGUF their own build".utf8)
        let installed = destination.appending(path: source.fileName)
        try theirs.write(to: installed)
        do {
            try await Self.importer(destination, [source]).importFile(at: original)
            Issue.record("must not replace an existing file")
        } catch let error as ModelImportError {
            #expect(error == .nameTaken(existing: installed))
            #expect(error.fileToShow == installed)
            #expect(error.errorDescription?.hasPrefix("Another file already uses this name in") == true)
        }
        #expect(try Data(contentsOf: installed) == theirs)
        #expect(Self.visibleFiles(destination) == [source.fileName], "no staging file is left")
    }

    struct LoadBoom: Error, CustomStringConvertible { var description: String { "out of memory" } }

    @Test @MainActor func failedLoadShowsAndRetryLoadsAgain() async throws {
        // Retry checks that the original file still exists. Only lstat sees this marker.
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: ProductWeights.gemmaR4.fileName)
        try Data([7]).write(to: file)
        let fake = AppServices.fakeCatalog([.gemma4_12b, .swiftQwen4])
        let installed = EngineCatalog(models: fake.models.map { model in
            guard model.product == .gemma4_12b else { return model }
            return EngineModelDescriptor(id: model.id, displayName: model.displayName, engine: model.engine,
                                         format: model.format, location: file, sizeBytes: model.sizeBytes,
                                         contextLength: model.contextLength, product: model.product)
        })
        let journal = FakeEngineJournal()
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal,
                                        scripts: [AppModel.gemma4_12b.modelID: FakeEngineScript(loadError: LoadBoom())])
        let engine = EngineService(discover: { installed }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: 16 << 30)
        let library = ModelLibrary(engine: engine, downloads: nil, settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: MemoryFit(physicalMemory: 16 << 30), chipName: nil)
        try? await engine.load(.gemma4_12b)
        await library.refresh()
        try #require(library.row(for: .gemma4_12b)?.location == file)
        #expect(library.row(for: .gemma4_12b)?.loadFailure == "out of memory")
        // The cause is gone; Retry loads it.
        backend.setScript(FakeEngineScript(), for: AppModel.gemma4_12b.modelID)
        library.retryLoad(.gemma4_12b)
        await waitUntil { library.row(for: .gemma4_12b)?.availability == .loaded }
        #expect(library.row(for: .gemma4_12b)?.loadFailure == nil)
        // Swift-Qwen4 on 16 GB. Retry does nothing.
        library.retryLoad(.swiftQwen4)
        for _ in 0..<50 { await Task.yield() }
        #expect(engine.status.residentModel == .gemma4_12b)
        let id = AppModel.gemma4_12b.modelID
        #expect(journal.entries == [.loadStarted(id), .loadFailed(id), .loadStarted(id), .loadFinished(id)])
        await engine.shutdown()
    }

    @Test @MainActor func retryNeverReachesTheDownloadManager() async throws {
        // A Deep download that failed on the server.
        let server = try await LoopbackHTTPServer(routes: ["/d": .init(body: Data(), status: 503)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let deep = DownloadSource(model: .minicpm5_15b, repository: "test/test", revision: "abc",
                                  fileName: DownloadSource.minicpm5_15b.fileName, sizeBytes: 1_000,
                                  sha256: String(repeating: "0", count: 64), licence: "Apache 2.0",
                                  url: server.url("/d"))
        let downloads = DownloadManager(destination: destination, sources: [.minicpm5_15b: deep], allowedHosts: ["127.0.0.1"],
                                        policy: .init(memoryFit: bigMac), availableBytes: { _ in 1 << 40 })
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b]), downloads: downloads,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: bigMac, chipName: nil)
        let follow = Task { await library.run() }
        defer { follow.cancel() }
        await library.refresh()
        library.startDownload(DownloadApproval(confirming: deep))
        await waitUntil { if case .failed = library.row(for: .minicpm5_15b)?.state { true } else { false } }
        #expect(server.requests.count == 1)

        library.retryLoad(.minicpm5_15b)
        for _ in 0..<100 { await Task.yield() }
        try await Task.sleep(for: .milliseconds(100))
        #expect(server.requests.count == 1, "Retry must not fetch Deep")
        guard case .failed = library.row(for: .minicpm5_15b)?.state else {
            Issue.record("the row stays failed"); return
        }
    }

    @Test @MainActor func libraryShowsAnImportedModelInstalled() async throws {
        let (data, source) = Self.fixture(.minicpm5_15b)
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let original = picked.appending(path: "mini.gguf")
        try data.write(to: original)
        let file = destination.appending(path: source.fileName)
        let engine = EngineService(discover: {
            AppServices.fakeCatalog(FileManager.default.fileExists(atPath: file.path) ? [.minicpm5_15b] : [])
        }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [FakeEngineBackend(engine: .llamaCpp)], observer: observer)
        }, physicalMemory: bigMac.physicalMemory)
        let downloads = DownloadManager(destination: destination, sources: [.minicpm5_15b: source], allowedHosts: [],
                                        policy: .init(memoryFit: bigMac))
        let library = ModelLibrary(engine: engine, downloads: downloads,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: bigMac, chipName: nil)
        await library.refresh()
        #expect(library.row(for: .minicpm5_15b)?.state == .downloadable)
        #expect(try await library.importModelFile(at: original) == .minicpm5_15b)
        #expect(library.row(for: .minicpm5_15b)?.state == .installed)
        #expect(FileManager.default.fileExists(atPath: original.path))
    }
}
