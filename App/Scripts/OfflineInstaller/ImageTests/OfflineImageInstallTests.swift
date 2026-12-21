import CryptoKit
import Foundation
import Testing
@testable import MferenceAppCore

/// The only input is a DMG. Test destinations are always under a newly
/// created private root. Nothing executes the app, a model or the helper UI.
@Suite struct OfflineImageInstallTests {
    private struct Proof: Decodable {
        let image, sha256, channel, commit: String
        let dirty: Bool
        let submission: String?
        let manifest: Manifest
    }

    private static let gate = "MFERENCE_TEST_OFFLINE_IMAGE"

    @Test(.enabled(if: ProcessInfo.processInfo.environment[gate] != nil))
    func installToDisposableHomeThenAcceptBothReceiptsAfterEjection() async throws {
        let environment = ProcessInfo.processInfo.environment
        let input = try #require(environment[Self.gate])
        try #require(input.hasPrefix("/") && input.hasSuffix(".dmg"))
        let image = URL(filePath: input, directoryHint: .notDirectory)
        let sidecar = image.deletingLastPathComponent().appending(path: "INSTALLER.json")
        let receipt = try #require(LocalModelFile(sidecar))
        try #require(receipt.size > 0 && receipt.size < 64 * 1024)
        let handle = try receipt.openForReading(sidecar)
        defer { try? handle.close() }
        let data = try #require(try handle.read(upToCount: Int(receipt.size)))
        let proof = try JSONDecoder().decode(Proof.self, from: data)
        try #require(proof.image == image.lastPathComponent)
        let fixture = environment["MFERENCE_TEST_OFFLINE_SYNTHETIC"] == "1"
        let edition: Edition = fixture ? .development : .release
        if fixture {
            try #require(proof.channel == "development")
            try #require(proof.manifest.model.fileName == "test.gguf" && proof.manifest.model.sizeBytes < 4096)
            try #require(proof.manifest.vision.fileName == "test-mmproj.gguf" && proof.manifest.vision.sizeBytes < 4096)
        } else {
            try #require(proof.channel == "release" || proof.channel == "candidate")
            try #require(!proof.dirty)
            if proof.channel == "release" { try #require(proof.submission?.isEmpty == false) }
            try Self.checkPin(proof.manifest.model, .gemma4_12b)
            try Self.checkPin(proof.manifest.vision, .gemmaImageUnderstanding)
            try Self.run("/usr/bin/codesign", ["--verify", "--strict", "-R=" + Edition.developerID, image.path])
        }
        try #require(try Self.digest(image) == proof.sha256)
        try Self.run("/usr/bin/hdiutil", ["verify", image.path])

        let manager = FileManager.default
        let root = URL(filePath: "/private/tmp/mference-check-\(UUID().uuidString)", directoryHint: .isDirectory)
        try manager.createDirectory(at: root, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let mount = root.appending(path: "Disk")
        let home = root.appending(path: "Home")
        var attached = false
        defer {
            if attached {
                do {
                    try Self.run("/usr/bin/hdiutil", ["detach", mount.path])
                    attached = false
                } catch { Issue.record("Unable to detach the test disk image") }
            }
            if !attached {
                do { try manager.removeItem(at: root) }
                catch { Issue.record("Unable to remove the isolated test folder") }
            }
        }
        for url in [mount, home] { try manager.createDirectory(at: url, withIntermediateDirectories: false) }
        try Self.run("/usr/bin/hdiutil", ["attach", "-readonly", "-nobrowse", "-noautoopen",
                                          "-mountpoint", mount.path, image.path])
        attached = true
        let volume = try mount.resourceValues(forKeys: [.volumeIsReadOnlyKey])
        try #require(volume.volumeIsReadOnly == true)
        let helper = mount.appending(path: "Install Mference.app")
        var requirement = "identifier \"\(edition.installerID)\""
        if !fixture { requirement += " and " + Edition.developerID }
        try Self.run("/usr/bin/codesign", ["--verify", "--deep", "--strict", "-R=" + requirement, helper.path])

        let installer = try Installer(payload: helper.appending(path: "Contents/Resources"),
                                      edition: edition, home: home,
                                      systemApplications: root.appending(path: "System Applications"),
                                      physicalMemory: ProcessInfo.processInfo.physicalMemory, isRunning: { false })
        try #require(installer.manifest == proof.manifest)
        try #require(installer.app.path == home.appending(path: "Applications/\(edition.appName)").path)
        try #require(installer.models.path == home.appending(path: "llm-models/gguf").path)
        try installer.install()
        try Self.run("/usr/bin/hdiutil", ["detach", mount.path])
        attached = false
        // Only validation. No NSWorkspace or executable launch takes place.
        let target = try installer.prepareLaunch()
        try #require(target.matches(bundleID: edition.appID, url: installer.app))
        for pin in [proof.manifest.model, proof.manifest.vision] {
            let file = installer.models.appending(path: pin.fileName)
            let source = DownloadSource(model: .gemma4_12b, repository: "Mference", revision: "v2-r4",
                                         fileName: pin.fileName, sizeBytes: pin.sizeBytes,
                                         sha256: pin.sha256, licence: "Apache 2.0", url: file)
            let reader = DownloadManager(destination: installer.models, sources: [.gemma4_12b: source], allowedHosts: [],
                                         policy: .init(isOffline: { true }))
            // A new manager has no in-memory cache. state() checks the exact
            // production receipt without rehashing or repairing the files.
            let state = await reader.state(of: .gemma4_12b)
            try #require(state == .installed(file))
        }
        let remaining = try manager.contentsOfDirectory(atPath: installer.models.path)
        try #require(remaining.count == 4)
        print("MFERENCE_OFFLINE_INSTALL_OK \(proof.channel) \(proof.manifest.version) build \(proof.manifest.build) commit \(proof.commit)")
    }

    private static func checkPin(_ pin: Pin, _ source: DownloadSource) throws {
        try #require(pin == Pin(fileName: source.localFileName, sizeBytes: source.sizeBytes, sha256: source.sha256))
    }

    private static func digest(_ image: URL) throws -> String {
        let file = try #require(LocalModelFile(image))
        let input = try file.openForReading(image)
        defer { try? input.close() }
        var hash = SHA256()
        while let chunk = try autoreleasepool(invoking: { try input.read(upToCount: 8 << 20) }), !chunk.isEmpty {
            hash.update(data: chunk)
        }
        try #require(LocalModelFile(image) == file)
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func run(_ tool: String, _ args: [String]) throws {
        let process = Process()
        process.executableURL = URL(filePath: tool)
        process.arguments = args
        process.standardOutput = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        try #require(process.terminationStatus == 0)
    }
}
