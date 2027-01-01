import Darwin
import Foundation
import MferenceEngine
import Synchronization
import Testing
@testable import MferenceAppCore

/// Tiny fixtures exercise discovery before a GGUF reader or model is used.
@Suite struct LocalModelDiscoveryTests {
    @Test func appProbesOnlyPinnedNamesAndUsesTheCustomRoot() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let expected = [ProductWeights.gemmaR4, ProductWeights.gemmaR4Vision, ProductWeights.miniCPM15,
                        ProductWeights.swiftQwen4, ProductWeights.swiftQwen4Table,
                        ProductWeights.swiftQwen4CompactTable].map(\.fileName)
        for name in expected + ["arbitrary.gguf", "other-mmproj.gguf", "legacy.gguf"] {
            try Data("GGUF".utf8).write(to: root.appending(path: name))
        }
        let legacy = root.appending(path: "legacy.gturbo")
        try FileManager.default.createDirectory(at: legacy, withIntermediateDirectories: false)
        let files = AppCatalog().fileSystem
        #expect(files.ggufFiles(root).map(\.lastPathComponent).sorted() == expected.sorted())
        #expect(files.ggufFiles(root.appending(path: "not here")).isEmpty)
        #expect(files.size(legacy) == 0)
        let catalog = AppCatalog().discover(roots: [root], home: root, physicalMemory: 32 << 30)
        #expect(catalog.models.isEmpty)
        #expect(catalog.skipped.allSatisfy { expected.contains($0.location.lastPathComponent) })
        let models = EngineService.options(catalog: catalog, status: EngineHostStatus(), physicalMemory: 32 << 30)
        let gemma = try #require(models.first { $0.model == .gemma4_12b })
        guard case .notInstalled(let reason) = gemma.availability else { Issue.record("Invalid Gemma accepted"); return }
        #expect(UnusableInstall.isUnusable(reason))
        #expect(reason.contains("Settings > Models"))
        #expect(!reason.contains(root.path))
    }

    @Test func theHeaderReaderOnlySeesVerifiedLocalBytes() throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let bytes = fakeModelBytes(256)
        let pin = source(.gemma4_12b, url: folder.appending(path: "local"), body: bytes)
        let url = folder.appending(path: pin.localFileName)
        let calls = Mutex(0)
        let files = AppCatalog(sources: [pin], managed: folder) { _ in
            calls.withLock { $0 += 1 }
            return EngineGGUFMetadata(architecture: "gemma4", contextLength: 8192, tensorCount: 1, nextNTensorCount: 0)
        }.fileSystem
        let fm = FileManager.default
        try #require(mkfifo(url.path, 0o600) == 0)
        #expect(throws: (any Error).self) { _ = try files.readGGUF(url) }
        try fm.removeItem(at: url)
        let elsewhere = folder.appending(path: "outside.gguf")
        try bytes.write(to: elsewhere)
        try fm.createSymbolicLink(at: url, withDestinationURL: elsewhere)
        #expect(throws: (any Error).self) { _ = try files.readGGUF(url) }
        try fm.removeItem(at: url)
        try fakeModelBytes(bytes.count, seed: 3).write(to: url)
        #expect(throws: (any Error).self) { _ = try files.readGGUF(url) }
        #expect(throws: (any Error).self) { _ = try files.readGGUF(elsewhere) }
        #expect(calls.withLock { $0 } == 0)
        try bytes.write(to: url)
        let catalog = try files.readGGUF(url)
        #expect(catalog.contextLength == 8192)
        #expect(calls.withLock { $0 } == 1)
        try fakeModelBytes(bytes.count, seed: 9).write(to: url, options: .atomic)
        #expect(throws: (any Error).self) { _ = try files.readGGUF(url) }
        #expect(calls.withLock { $0 } == 1)
    }

    @Test func installedReceiptMatchesAndCustomRootsStayReadOnly() async throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let bytes = fakeModelBytes(512)
        let pin = source(.gemma4_12b, url: folder.appending(path: "local"), body: bytes)
        let file = folder.appending(path: pin.localFileName)
        let receipt = folder.appending(path: ".\(pin.localFileName).verified.json")
        try bytes.write(to: file)
        var info = stat()
        try #require(lstat(file.path, &info) == 0)
        // Encode the installer's independent Stamp schema.
        let values: [String: Any] = ["device": info.st_dev, "inode": info.st_ino, "pin": pin.sha256,
                                     "seconds": info.st_ctimespec.tv_sec, "nanos": info.st_ctimespec.tv_nsec]
        try JSONSerialization.data(withJSONObject: [values]).write(to: receipt)
        let downloads = manager([pin], destination: folder, offline: true)
        #expect(await downloads.state(of: pin.model) == .installed(file))
        let before = LocalModelFile(receipt)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: folder) == nil)
        #expect(LocalModelFile(receipt) == before)
        try FileManager.default.removeItem(at: receipt)
        let managed = folder.appending(path: "managed")
        let cache = DownloadManager.DiscoveryCache()
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: managed, cache: cache) == nil)
        let checked = DownloadManager.PinnedFile(url: pin.url, destination: file, size: pin.sizeBytes, sha256: pin.sha256)
        #expect(try cache.matches(file, [checked.stamp()]))
        #expect(!FileManager.default.fileExists(atPath: receipt.path))
        try fakeModelBytes(bytes.count, seed: 2).write(to: file, options: .atomic)
        #expect(try !cache.matches(file, [checked.stamp()]))
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: managed, cache: cache) != nil)
    }

    @Test(arguments: ["link", "fifo", "directory", "oversized", "foreign"])
    func damagedReceiptCannotBlockLocalVerificationOrBeReplaced(kind: String) async throws {
        let folder = temporaryDirectory()
        let fm = FileManager.default
        defer { try? fm.removeItem(at: folder) }
        let bytes = fakeModelBytes(512)
        let pin = source(.gemma4_12b, url: folder.appending(path: "local"), body: bytes)
        let file = folder.appending(path: pin.localFileName)
        let receipt = folder.appending(path: ".\(pin.localFileName).verified.json")
        let keep = folder.appending(path: "keep")
        try bytes.write(to: file)
        try Data("keep".utf8).write(to: keep)
        switch kind {
        case "link": try fm.createSymbolicLink(at: receipt, withDestinationURL: keep)
        case "directory": try fm.createDirectory(at: receipt, withIntermediateDirectories: false)
        case "fifo": try #require(mkfifo(receipt.path, 0o600) == 0)
        case "oversized": try Data(repeating: 32, count: 16_384).write(to: receipt)
        default: try Data("unrelated".utf8).write(to: receipt)
        }
        var before = stat()
        try #require(lstat(receipt.path, &before) == 0)
        let downloads = manager([pin], destination: folder, offline: true)
        #expect(await downloads.state(of: pin.model) != .installed(file))
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: folder) == nil)
        #expect(try await downloads.download(DownloadApproval(confirming: pin)) == file)
        #expect(await downloads.state(of: pin.model) == .installed(file))
        try await downloads.remove(pin.model)
        var after = stat()
        try #require(lstat(receipt.path, &after) == 0)
        #expect(before.st_ino == after.st_ino)
        #expect(before.st_size == after.st_size)
        #expect(try Data(contentsOf: keep) == Data("keep".utf8))
    }

    @Test(arguments: [0, 1])
    func gemmaReceiptsSkipHashIndependentlyAcrossRestarts(replaced: Int) async throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let pins = [DownloadSource.gemma4_12b, .gemmaImageUnderstanding].map { original in
            let file = folder.appending(path: original.localFileName)
            let bytes = fakeModelBytes(original == .gemma4_12b ? 512 : 128)
            return DownloadSource(model: .gemma4_12b, repository: original.repository, revision: original.revision,
                                  fileName: original.localFileName, sizeBytes: UInt64(bytes.count),
                                  sha256: sha256Hex(bytes), licence: "Apache 2.0", url: file)
        }
        for pin in pins {
            try fakeModelBytes(Int(pin.sizeBytes)).write(to: pin.url)
            try #require(DownloadManager.discoveryProblem(pin, at: pin.url, in: folder) == nil)
        }

        // No process cache. Cancellation stops the fallback before the first
        // body chunk. A receipt hit can still complete its metadata check.
        func hits() async -> [Bool] {
            await Task.detached {
                withUnsafeCurrentTask { $0?.cancel() }
                return pins.map { DownloadManager.discoveryProblem($0, at: $0.url, in: folder) == nil }
            }.value
        }
        #expect(await hits() == [true, true])
        let changed = pins[replaced]
        let expected = pins.indices.map { $0 != replaced }
        let original = fakeModelBytes(Int(changed.sizeBytes))
        try original.write(to: changed.url, options: .atomic)
        #expect(await hits() == expected)
        // The interrupted fallback did not bless the new inode.
        #expect(await hits() == expected)
        #expect(DownloadManager.discoveryProblem(changed, at: changed.url, in: folder) == nil)
        #expect(await hits() == [true, true])
        try fakeModelBytes(original.count, seed: 8).write(to: changed.url, options: .atomic)
        #expect(DownloadManager.discoveryProblem(changed, at: changed.url, in: folder) != nil)
        #expect(await hits() == expected)
    }

    @Test func staleRecognizedReceiptCanRefreshButChangedContentWins() throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let bytes = fakeModelBytes(64)
        let pin = source(.gemma4_12b, url: folder.appending(path: "local"), body: bytes)
        let file = folder.appending(path: pin.localFileName)
        let receipt = folder.appending(path: ".\(pin.localFileName).verified.json")
        try bytes.write(to: file)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: folder) == nil)
        let a = try Data(contentsOf: receipt)
        try bytes.write(to: file, options: .atomic)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: folder) == nil)
        #expect(try Data(contentsOf: receipt) != a)
        let old = DownloadManager.VerificationReceipt(receipt)
        let keep = Data("changed during verification".utf8)
        try keep.write(to: receipt, options: .atomic)
        old.save(try JSONDecoder().decode([DownloadManager.FileStamp].self, from: a))
        #expect(try Data(contentsOf: receipt) == keep)
    }
}
