import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

@Suite(.serialized) struct SplitAdoptionTests {
    @Test func unopenedPairCanBeVerifiedLocallyWithoutDiscard() async throws {
        let main = Data("GGUF".utf8) + fakeModelBytes(296)
        let table = Data("GGUF".utf8) + fakeModelBytes(196)
        let server = try await LoopbackHTTPServer(routes: [:])
        let source = ModelsDownloadTests.splitSource(main: main, table: table, server: server, model: .swiftQwen4)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appending(path: source.localFileName)
        let b = root.appending(path: source.parts[0].localFileName)
        try main.write(to: a)
        try table.write(to: b)
        let downloads = manager([source], destination: root, available: 0)
        #expect(await downloads.state(of: source.model) == .notStarted)
        #expect(await downloads.remainingSplitBytes(for: source.model) == 0)
        await downloads.discard(source.model)
        #expect(try Data(contentsOf: a) == main)
        #expect(try Data(contentsOf: b) == table)
        #expect(try await downloads.download(DownloadApproval(confirming: source)) == a)
        #expect(await downloads.state(of: source.model) == .installed(a))
        #expect(server.requests.isEmpty)
    }

    @Test(arguments: [true, false])
    @MainActor func addingACopyProtectsThePublishedFileAfterRestart(adopt: Bool) async throws {
        let main = Data("GGUF".utf8) + fakeModelBytes(296)
        let table = Data("GGUF".utf8) + fakeModelBytes(196)
        let server = try await LoopbackHTTPServer(routes: [
            "/main": .init(body: Data(), status: 503), "/table": .init(body: table)
        ])
        let src = ModelsDownloadTests.splitSource(main: main, table: table, server: server, model: .swiftQwen4)
        let root = temporaryDirectory()
        let picked = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: picked)
        }
        let local = root.appending(path: src.parts[0].localFileName)
        let original = picked.appending(path: "provided.gguf")
        try table.write(to: original)
        let first = manager([src], destination: root)
        await #expect(throws: DownloadError.http(503)) {
            try await first.download(DownloadApproval(confirming: src))
        }
        let before = try #require(LocalModelFile(local))
        if adopt {
            let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b]),
                                       downloads: first, settings: AppSettings(store: InMemorySettingsStore()),
                                       memoryFit: bigMac, chipName: nil)
            await library.refresh()
            #expect(try await library.importModelFile(at: original) == .swiftQwen4)
            #expect(LocalModelFile(local) == before)
            #expect(library.row(for: .swiftQwen4)?.state == .downloadable)
            #expect(library.row(for: .swiftQwen4)?.downloadBytes == 300)
        }
        let next = manager([src], destination: root)
        let expected: DownloadState = adopt ? .notStarted : .paused(receivedBytes: 200, totalBytes: 500)
        #expect(await next.state(of: .swiftQwen4) == expected)
        await next.discard(.swiftQwen4)
        #expect(FileManager.default.fileExists(atPath: local.path) == adopt)
        if adopt { #expect(try Data(contentsOf: local) == table) }
        #expect(try Data(contentsOf: original) == table)
        #expect(server.requests.map(\.path) == ["/table", "/main"])
    }
}
