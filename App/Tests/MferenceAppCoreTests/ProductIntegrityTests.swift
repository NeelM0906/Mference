import Foundation
import Testing
@testable import MferenceAppCore

@Suite struct ProductIntegrityTests {
    @Test func anUnreceiptedFileNeedsMoreThanItsNameAndSize() throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let bytes = fakeModelBytes(4_096)
        let pin = source(.gemma4_12b, url: folder.appending(path: "local"), body: bytes)
        let file = folder.appending(path: pin.localFileName)
        try fakeModelBytes(bytes.count, seed: 3).write(to: file)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: folder) != nil)
        try bytes.write(to: file)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: folder) == nil)
        try fakeModelBytes(bytes.count, seed: 4).write(to: file, options: .atomic)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: folder) != nil)
        // A custom library outside the managed folder gets the same check.
        let managed = folder.appending(path: "managed", directoryHint: .isDirectory)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: managed) != nil)
        #expect(!FileManager.default.fileExists(atPath: managed.path))
    }

    @Test func localVerificationWorksOfflineAndAMissingModelWaitsForTheNetwork() async throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let bytes = fakeModelBytes(4_096)
        let pin = source(.gemma4_12b, url: folder.appending(path: "local"), body: bytes)
        let file = folder.appending(path: pin.localFileName)
        let manager = manager([pin], destination: folder, offline: true)
        let approval = DownloadApproval(confirming: pin)
        do {
            _ = try await manager.download(approval)
            Issue.record("A missing offline file appeared ready")
        } catch let error as DownloadError {
            #expect(error == .offline)
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path).isEmpty)
        try bytes.write(to: file)
        #expect(try await manager.download(approval) == file)
        #expect(await manager.state(of: .gemma4_12b) == .installed(file))
    }

    @Test func aLinkToAMissingFileStopsTheDownloadBeforeItStarts() async throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let bytes = fakeModelBytes(4_096)
        let server = try await LoopbackHTTPServer(routes: ["/g": .init(body: bytes)])
        let pin = source(.gemma4_12b, url: server.url("/g"), body: bytes)
        let file = folder.appending(path: pin.localFileName)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(atPath: file.path, withDestinationPath: "/Volumes/not-connected/gemma.gguf")
        await #expect(throws: DownloadError.self) {
            try await manager([pin], destination: folder).download(DownloadApproval(confirming: pin))
        }
        #expect(server.requests.isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path) == [pin.localFileName])
    }

    @Test func pinsAndPartsMatchTheDistributedFiles() {
        let gemma = DownloadSource.gemma4_12b
        #expect(gemma.totalBytes == 7_381_377_792)
        #expect(gemma.sha256 == "353689371aa274a6f697d68e81894b2909449139fdc817c9c96b9fd15cd91fa5")
        #expect(DownloadSource.imageUnderstanding == [.gemma4_12b: .gemmaImageUnderstanding])
        #expect(DownloadSource.gemmaImageUnderstanding.sha256 == "c98c069a7979eebb2b76429876b0d907d0f4153a0ac73458dc6f12e1c79f45d6")
        #expect(DownloadSource.gemmaImageUnderstanding.totalBytes == 122_031_040)
        let swift = DownloadSource.swiftQwen4
        #expect(swift.totalBytes == 16_900_140_192)
        #expect(swift.parts.count == 1)
        #expect(swift.url.path.hasSuffix("/660ec6cb76afef682697c24d03c331ee2d9c0d05/IQ2_S/" + swift.localFileName))
        #expect(swift.localFileName.hasSuffix("-00001-of-00002.gguf"))
        #expect(swift.parts.first?.localFileName == "Qwen4-35B-A3B-PLE-Q1_0.gguf")
        #expect(swift.parts.first?.sizeBytes == 2_880_064_704)
        #expect(swift.earlierParts.map(\.localFileName) == ["Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf"])
        #expect(swift.earlierParts.first?.sizeBytes == 11_520_258_240)
        #expect(swift.earlierParts.first?.sha256 == "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
    }
}
