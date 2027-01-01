import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// Swift-Qwen4 runs with its original table or the compact one. Tiny files
/// under the real names stand in for the weights; no model is loaded.
@Suite(.serialized) struct SwiftTableSelectionTests {
    static let main = Data("GGUF".utf8) + fakeModelBytes(296, seed: 3)
    static let compact = Data("GGUF".utf8) + fakeModelBytes(96, seed: 5)
    static let original = Data("GGUF".utf8) + fakeModelBytes(196, seed: 7)

    static let mainName = ProductWeights.swiftQwen4.fileName
    static let compactName = ProductWeights.swiftQwen4CompactTable.fileName
    static let originalName = ProductWeights.swiftQwen4Table.fileName

    static func source(_ url: (String) -> URL = { URL(filePath: $0) }) -> DownloadSource {
        func part(_ name: String, _ body: Data, _ path: String) -> DownloadSource.Part {
            .init(repository: "test/test", revision: "abc", fileName: name, sizeBytes: UInt64(body.count),
                  sha256: sha256Hex(body), url: url(path))
        }
        return DownloadSource(model: .swiftQwen4, repository: "test/test", revision: "abc",
                              fileName: "IQ2_S/" + mainName, sizeBytes: UInt64(main.count), sha256: sha256Hex(main),
                              licence: "Apache 2.0", url: url("/main"), localFileName: mainName,
                              parts: [part(compactName, compact, "/compact")],
                              earlierParts: [part(originalName, original, "/original")])
    }

    static func server() async throws -> LoopbackHTTPServer {
        try await LoopbackHTTPServer(routes: [
            "/main": .init(body: main), "/compact": .init(body: compact), "/original": .init(body: original),
        ])
    }

    static func folder(_ files: [String: Data]) throws -> URL {
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        for (name, body) in files { try body.write(to: root.appending(path: name)) }
        return root
    }

    static func exists(_ name: String, in root: URL) -> Bool {
        FileManager.default.fileExists(atPath: root.appending(path: name).path)
    }

    @MainActor static func library(_ downloads: DownloadManager) -> ModelLibrary {
        ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b]), downloads: downloads,
                     settings: AppSettings(store: InMemorySettingsStore()), memoryFit: bigMac, chipName: nil)
    }

    /// The app verifies the same pair the engine lists, in any library.
    @Test(arguments: [true, false])
    func theEngineAndTheAppChooseTheSameTable(managed: Bool) throws {
        let short = Data("GGUF".utf8)
        let cases: [(files: [String: Data], table: ProductWeights.File?)] = [
            ([Self.originalName: Self.original], ProductWeights.swiftQwen4Table),
            ([Self.compactName: Self.compact], ProductWeights.swiftQwen4CompactTable),
            ([Self.originalName: Self.original, Self.compactName: Self.compact], ProductWeights.swiftQwen4Table),
            ([Self.originalName: short, Self.compactName: Self.compact], nil),
            ([Self.originalName: Self.original, Self.compactName: short], ProductWeights.swiftQwen4Table),
            ([Self.originalName: short], nil), ([Self.compactName: short], nil), ([:], nil),
        ]
        let pinned = [Self.mainName: (Self.main.count, ProductWeights.swiftQwen4.sizeBytes),
                      Self.compactName: (Self.compact.count, ProductWeights.swiftQwen4CompactTable.sizeBytes),
                      Self.originalName: (Self.original.count, ProductWeights.swiftQwen4Table.sizeBytes)]
        for (files, table) in cases {
            let root = try Self.folder(files.merging([Self.mainName: Self.main]) { $1 })
            defer { try? FileManager.default.removeItem(at: root) }
            var system = AppCatalog(sources: [Self.source()],
                                    managed: managed ? root : root.appending(path: "elsewhere")) { _ in
                EngineGGUFMetadata(architecture: "qwen4exp", contextLength: 8_192, tensorCount: 1, nextNTensorCount: 0)
            }.fileSystem
            // The engine compares the real pins: a whole fixture has its size.
            system.size = { url in
                guard let size = LocalModelFile(url)?.size, let pin = pinned[url.lastPathComponent] else { return 0 }
                return size == UInt64(pin.0) ? pin.1 : size
            }
            let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [root], fileSystem: system,
                                                          physicalMemory: 32 << 30)
            #expect(catalog.models.map(\.id) == (table == nil ? [] : [EngineProductSlot.swiftQwen4.modelID]))
            #expect(catalog.models.first?.sizeBytes == table.map { ProductWeights.swiftQwen4.sizeBytes + $0.sizeBytes })
            let selected = DownloadManager.selected(Self.source(), in: root)
            #expect(selected.parts.map(\.localFileName) == [files[Self.originalName] == nil
                ? Self.compactName : Self.originalName])
            let receipt = ".\(Self.mainName).verified.json"
            #expect(Self.exists(receipt, in: root) == (managed && table != nil))
        }
    }

    /// Only the selected table is checked: a damaged original is never hidden
    /// by a good compact one, and a damaged spare does not matter.
    @Test func verificationCoversTheSelectedPair() throws {
        let src = Self.source()
        let spare = try Self.folder([Self.mainName: Self.main, Self.originalName: Self.original,
                                     Self.compactName: Data(count: Self.compact.count)])
        let damaged = try Self.folder([Self.mainName: Self.main, Self.compactName: Self.compact,
                                       Self.originalName: Data(count: Self.original.count)])
        defer { for root in [spare, damaged] { try? FileManager.default.removeItem(at: root) } }
        #expect(DownloadManager.discoveryProblem(src, at: spare.appending(path: Self.mainName), in: spare) == nil)
        #expect(DownloadManager.discoveryProblem(src, at: damaged.appending(path: Self.mainName), in: damaged) != nil)
    }

    @Test func aBrokenOriginalCannotStartANewTransfer() async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let root = try Self.folder([Self.mainName: Self.main, Self.compactName: Self.compact,
                                    Self.originalName: Data()])
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root)
        let error = DownloadError.existingFile(Self.originalName)
        #expect(await downloads.state(of: .swiftQwen4) == .failed(error.userMessage))
        let chosen = try #require(downloads.selectedSource(for: .swiftQwen4))
        await #expect(throws: error) {
            try await downloads.download(DownloadApproval(confirming: chosen))
        }
        #expect(server.requests.isEmpty)
        #expect(try Data(contentsOf: root.appending(path: Self.compactName)) == Self.compact)
    }

    @Test func theReceiptFollowsTheSelectedTable() async throws {
        let src = Self.source()
        let root = try Self.folder([Self.mainName: Self.main, Self.compactName: Self.compact])
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: Self.mainName)
        #expect(DownloadManager.discoveryProblem(src, at: file, in: root) == nil)
        #expect(await manager([src], destination: root).state(of: .swiftQwen4) == .installed(file))
        try Self.original.write(to: root.appending(path: Self.originalName))
        #expect(await manager([src], destination: root).state(of: .swiftQwen4) == .notStarted)
        #expect(DownloadManager.discoveryProblem(src, at: file, in: root) == nil)
        // A new manager has only the receipt to go by.
        #expect(await manager([src], destination: root).state(of: .swiftQwen4) == .installed(file))
        try FileManager.default.removeItem(at: root.appending(path: Self.originalName))
        #expect(DownloadManager.discoveryProblem(src, at: file, in: root) == nil)
        #expect(await manager([src], destination: root).state(of: .swiftQwen4) == .installed(file))
    }

    @Test func aForeignReceiptWithTheSameMainPinIsLeftAlone() throws {
        let src = Self.source()
        let root = try Self.folder([Self.mainName: Self.main, Self.compactName: Self.compact])
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: Self.mainName)
        let receipt = root.appending(path: ".\(Self.mainName).verified.json")
        #expect(DownloadManager.discoveryProblem(src, at: file, in: root) == nil)
        var records = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: receipt)) as? [[String: Any]])
        records[1]["pin"] = sha256Hex(Data("another table".utf8))
        let unrelated = try JSONSerialization.data(withJSONObject: records)
        try unrelated.write(to: receipt)
        #expect(DownloadManager.discoveryProblem(src, at: file, in: root) == nil)
        #expect(try Data(contentsOf: receipt) == unrelated)
    }

    @Test func aDanglingOriginalLinkCannotBeReplacedByADownload() async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let root = try Self.folder([Self.mainName: Self.main, Self.compactName: Self.compact])
        defer { try? FileManager.default.removeItem(at: root) }
        let link = root.appending(path: Self.originalName)
        try FileManager.default.createSymbolicLink(atPath: link.path, withDestinationPath: "absent")
        let downloads = manager([src], destination: root)
        let chosen = try #require(downloads.selectedSource(for: .swiftQwen4))
        await #expect(throws: DownloadError.existingFile(Self.originalName)) {
            try await downloads.download(DownloadApproval(confirming: chosen))
        }
        #expect(server.requests.isEmpty)
        #expect(try FileManager.default.destinationOfSymbolicLink(atPath: link.path) == "absent")
    }

    @Test func aNewDownloadFetchesOnlyTheCompactPair() async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root)
        #expect(await downloads.remainingSplitBytes(for: .swiftQwen4) == UInt64(Self.main.count + Self.compact.count))
        let file = try await downloads.download(DownloadApproval(confirming: src))
        #expect(server.requests.map(\.path) == ["/compact", "/main"])
        #expect(await downloads.state(of: .swiftQwen4) == .installed(file))
        #expect(!Self.exists(Self.originalName, in: root))
    }

    @Test(arguments: [true, false])
    func finishingACompactInstallOnlyRetiresAnOwnedPartial(owned: Bool) async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let partial = Self.originalName + ".part"
        let marker = partial + ".sha256"
        let tag = owned ? sha256Hex(Self.original) : "foreign transfer"
        let root = try Self.folder([Self.compactName: Self.compact,
                                    partial: Self.original.prefix(50), marker: Data(tag.utf8)])
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root)
        #expect(Self.exists(partial, in: root))
        _ = try await downloads.download(DownloadApproval(confirming: src))
        #expect(server.requests.map(\.path) == ["/main"])
        #expect(Self.exists(partial, in: root) == !owned)
        #expect(Self.exists(marker, in: root) == !owned)
        #expect(try Data(contentsOf: root.appending(path: Self.compactName)) == Self.compact)
    }

    /// An earlier install is checked where it is, offline, and nothing is fetched.
    @Test @MainActor func anEarlierInstallNeedsNoDownload() async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let root = try Self.folder([Self.mainName: Self.main, Self.originalName: Self.original])
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root, offline: true, available: 0)
        let library = Self.library(downloads)
        await library.refresh()
        #expect(library.row(for: .swiftQwen4)?.downloadBytes == 0)
        let quoted = try #require(library.downloadSource(for: .swiftQwen4))
        #expect(quoted == src.earlier)
        let file = try await downloads.download(DownloadApproval(confirming: quoted), quotedBytes: 0)
        #expect(await downloads.state(of: .swiftQwen4) == .installed(file))
        #expect(server.requests.isEmpty)
        #expect(try Data(contentsOf: root.appending(path: Self.originalName)) == Self.original)
        #expect(!Self.exists(Self.compactName, in: root))
    }

    @Test @MainActor func anOriginalTableAloneNeedsOnlyTheMainFile() async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let root = try Self.folder([Self.originalName: Self.original])
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root)
        let library = Self.library(downloads)
        await library.refresh()
        let row = try #require(library.row(for: .swiftQwen4))
        #expect(row.downloadBytes == UInt64(Self.main.count))
        #expect(row.sizeBytes == UInt64(Self.main.count + Self.original.count))
        let quoted = try #require(library.downloadSource(for: .swiftQwen4))
        _ = try await downloads.download(DownloadApproval(confirming: quoted), quotedBytes: row.downloadBytes)
        #expect(server.requests.map(\.path) == ["/main"])
    }

    /// The approved table goes away while the dialog is open: nothing else is
    /// fetched in its place, even though it would be smaller.
    @Test @MainActor func anApprovalNeverCoversTheOtherTable() async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let root = try Self.folder([Self.originalName: Self.original])
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root)
        let library = Self.library(downloads)
        await library.refresh()
        let quoted = try #require(library.downloadSource(for: .swiftQwen4))
        try FileManager.default.removeItem(at: root.appending(path: Self.originalName))
        #expect(library.downloadSource(for: .swiftQwen4) == quoted)
        await #expect(throws: DownloadError.approvalMismatch) {
            try await downloads.download(DownloadApproval(confirming: quoted))
        }
        #expect(server.requests.isEmpty)
        #expect(await downloads.state(of: .swiftQwen4) == .failed(DownloadError.approvalMismatch.userMessage))
        await library.refresh()
        #expect(library.downloadSource(for: .swiftQwen4) == src)
    }

    /// A download of the original paused by an earlier release goes on as it
    /// was approved, or is removed whole when it is cancelled.
    @Test(arguments: [true, false])
    func aPausedOriginalResumesOrIsDiscarded(resume: Bool) async throws {
        let server = try await Self.server()
        let src = Self.source(server.url)
        let earlier = try #require(src.earlier)
        let part = Self.originalName + ".part"
        let root = try Self.folder([part: Self.original.prefix(50),
                                    part + ".sha256": Data(sha256Hex(Self.original).utf8)])
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root)
        #expect(await downloads.state(of: .swiftQwen4)
            == .paused(receivedBytes: 50, totalBytes: UInt64(Self.main.count + Self.original.count)))
        if resume {
            _ = try await downloads.download(DownloadApproval(confirming: earlier), quotedBytes: nil, resuming: true)
            #expect(server.requests.map(\.path) == ["/original", "/main"])
            #expect(server.requests.first?.rangeStart == 50)
        } else {
            await downloads.discard(.swiftQwen4)
            #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).isEmpty)
            #expect(await downloads.state(of: .swiftQwen4) == .notStarted)
            #expect(await downloads.remainingSplitBytes(for: .swiftQwen4)
                == UInt64(Self.main.count + Self.compact.count))
        }
    }

    @Test(arguments: [true, false])
    @MainActor func eitherTableCanBeAdded(isOriginal: Bool) async throws {
        let src = Self.source()
        let table = isOriginal ? Self.original : Self.compact
        let root = temporaryDirectory()
        let picked = try Self.folder(["a.gguf": Self.main, "b.gguf": table])
        defer { for folder in [root, picked] { try? FileManager.default.removeItem(at: folder) } }
        let downloads = manager([src], destination: root)
        let library = Self.library(downloads)
        #expect(try await library.importModelFile(at: picked.appending(path: "b.gguf")) == .swiftQwen4)
        #expect(library.row(for: .swiftQwen4)?.downloadBytes == UInt64(Self.main.count))
        #expect(library.downloadSource(for: .swiftQwen4) == (isOriginal ? src.earlier : src))
        #expect(try await library.importModelFile(at: picked.appending(path: "a.gguf")) == .swiftQwen4)
        #expect(library.row(for: .swiftQwen4)?.downloadBytes == 0)
        #expect(Self.exists(isOriginal ? Self.originalName : Self.compactName, in: root))
    }

    /// Removal takes the verified pair in use. A table it does not use, which
    /// was never checked, stays.
    @Test func removalLeavesTheUnusedTable() async throws {
        let src = Self.source()
        let root = try Self.folder([Self.mainName: Self.main, Self.originalName: Self.original,
                                    Self.compactName: Self.compact])
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(DownloadManager.discoveryProblem(src, at: root.appending(path: Self.mainName), in: root) == nil)
        let downloads = manager([src], destination: root)
        try await downloads.remove(.swiftQwen4)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == [Self.compactName])
        #expect(await downloads.state(of: .swiftQwen4) == .notStarted)
        #expect(await downloads.remainingSplitBytes(for: .swiftQwen4) == UInt64(Self.main.count))
    }
}
