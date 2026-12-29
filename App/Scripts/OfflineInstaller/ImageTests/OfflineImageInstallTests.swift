import CryptoKit
import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

/// Input is a DMG and optionally the previous release. Test destinations are under a newly
/// created private root. Nothing executes the app, a model or the helper UI.
@Suite struct OfflineImageInstallTests {
    private struct Proof: Decodable {
        let image, sha256, channel, commit: String
        let dirty: Bool
        let submission: String?
        let executableSHA256: String?
        let manifest: Manifest
    }

    private static let gate = "MFERENCE_TEST_OFFLINE_IMAGE"
    private static let memory: UInt64 = 16 << 30

    private static func checkedImage(_ input: String, fixture: Bool) throws -> (URL, Proof) {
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
        try #require(proof.manifest.minimumMemoryGiB == 16)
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

        return (image, proof)
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment[gate] != nil))
    func installAndReinstallInDisposableHomeThenCheckReceiptsAndCatalogAfterEachEjection() async throws {
        let environment = ProcessInfo.processInfo.environment
        let input = try #require(environment[Self.gate])
        let repair = environment["MFERENCE_TEST_PARTIAL_REPAIR"] == "1"
        let fixture = environment["MFERENCE_TEST_OFFLINE_SYNTHETIC"] == "1"
        let edition: Edition = fixture ? .development : .release
        let current = try Self.checkedImage(input, fixture: fixture)
        let proof = current.1
        let first: (URL, Proof)
        if let previous = environment["MFERENCE_TEST_OFFLINE_PREVIOUS_IMAGE"] {
            try #require(!fixture && proof.channel == "release")
            first = try Self.checkedImage(previous, fixture: false)
            try #require(first.1.channel == "release")
            try #require(first.1.manifest.build < proof.manifest.build)
        } else {
            first = current
        }

        let manager = FileManager.default
        let root = URL(filePath: "/private/tmp/mference-check-\(UUID().uuidString)", directoryHint: .isDirectory)
        try manager.createDirectory(at: root, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let mount = root.appending(path: "Disk")
        let home = root.appending(path: "Home")
        let system = root.appending(path: "System Applications")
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
        for url in [home, system] { try manager.createDirectory(at: url, withIntermediateDirectories: false) }
        let history = home.appending(path: "Library/Application Support/Mference/Mference.store")
        var chatID: UUID?
        var previous: LaunchTarget?
        var originalFiles: [LocalModelFile] = []
        for (index, (image, expected)) in [first, current].enumerated() {
            // Start each pass from a fresh mount and installation plan.
            // The first copy remains in the private Applications folder.
            if !manager.fileExists(atPath: mount.path) {
                try manager.createDirectory(at: mount, withIntermediateDirectories: false)
            }
            try Self.run("/usr/bin/hdiutil", ["attach", "-readonly", "-nobrowse", "-noautoopen",
                                              "-mountpoint", mount.path, image.path])
            attached = true
            let installer = try Self.plan(mount: mount, edition: edition, home: home, system: system)
            try #require(installer.manifest == expected.manifest)
            try installer.install(progress: { step in
                if index == 1, !repair, case .copying = step {
                    throw InstallationError("Reinstallation copied model data instead of verifying the existing files")
                }
            })
            try Self.run("/usr/bin/hdiutil", ["detach", mount.path])
            attached = false

            // Only validation. No NSWorkspace or executable launch takes place.
            let target = try installer.prepareLaunch()
            try #require(target.matches(bundleID: edition.appID, url: installer.app))
            if !fixture && expected.manifest.build == proof.manifest.build {
                let expectedSHA = try #require(proof.executableSHA256)
                let executable = installer.app.appending(path: "Contents/MacOS/Mference")
                try #require(try Self.digest(executable) == expectedSHA)
                if repair && index == 1 {
                    print("MFERENCE_PARTIAL_SHA256 previous=\(first.1.sha256) final=\(proof.sha256) installed=\(expectedSHA)")
                }
            }
            let files = try await Self.checkReceipts(installer)
            if let previous {
                try #require(!previous.matches(bundleID: edition.appID, url: installer.app))
                if repair {
                    try #require(files[0] == originalFiles[0])
                    try #require(files[1].inode != originalFiles[1].inode)
                    let saved = try #require(chatID)
                    try await Self.verifyHistory(history, id: saved)
                } else {
                    try #require(files == originalFiles)
                }
            }
            try Self.checkCatalog(installer)
            if repair && index == 0 {
                // Only the disposable install changes. Keep the old receipt and hold
                // the projector outside the library so its inode cannot be reused.
                chatID = try await Self.seedHistory(history)
                let vision = installer.models.appending(path: installer.manifest.vision.fileName)
                try manager.moveItem(at: vision, to: root.appending(path: "held-projector"))
            }
            previous = target
            originalFiles = files
        }
        let result = "\(proof.channel) \(proof.manifest.version) build \(proof.manifest.build) commit \(proof.commit)"
        if repair {
            print("MFERENCE_PARTIAL_REPAIR_OK from build \(first.1.manifest.build) to \(result)")
            return
        }
        print("MFERENCE_OFFLINE_8GIB_REFUSAL_OK \(result)")
        if first.1.manifest.build < proof.manifest.build {
            print("MFERENCE_OFFLINE_UPGRADE_OK from build \(first.1.manifest.build) to \(result)")
        } else {
            print("MFERENCE_OFFLINE_INSTALL_OK \(result)")
        }
    }

    @MainActor private static func seedHistory(_ url: URL) throws -> UUID {
        let store = ConversationStore(container: try AppModelContainer.make(at: url))
        let chat = try store.createConversation(model: .swiftQwen4)
        try store.append(to: chat, role: .user, content: "Saved question")
        try store.append(to: chat, role: .assistant, content: "Saved reply", model: .swiftQwen4)
        return chat.id
    }

    @MainActor private static func verifyHistory(_ url: URL, id: UUID) throws {
        let store = ConversationStore(container: try AppServices.openStore(at: url))
        let chat = try #require(try store.conversation(id: id))
        let rows = chat.orderedMessages
        try #require(chat.model == .swiftQwen4 && rows.count == 2)
        try #require(rows[0].role == .user && rows[0].content == "Saved question")
        try #require(rows[1].role == .assistant && rows[1].content == "Saved reply")
        try #require(rows[1].model == .swiftQwen4)
    }

    private static func plan(mount: URL, edition: Edition, home: URL, system: URL) throws -> Installer {
        let volume = try mount.resourceValues(forKeys: [.volumeIsReadOnlyKey])
        try #require(volume.volumeIsReadOnly == true)
        let helper = mount.appending(path: "Install Mference.app")
        var requirement = "identifier \"\(edition.installerID)\""
        if edition == .release { requirement += " and " + Edition.developerID }
        try Self.run("/usr/bin/codesign", ["--verify", "--deep", "--strict", "-R=" + requirement, helper.path])

        // Exercise the signed helper's own manifest on both the clean and existing destinations.
        func inventory() throws -> [[String]] {
            try [home, system].map { try FileManager.default.subpathsOfDirectory(atPath: $0.path).sorted() }
        }
        let before = try inventory()
        var refusal: InstallationError?
        do {
            _ = try Installer(payload: helper.appending(path: "Contents/Resources"), edition: edition,
                              home: home, systemApplications: system, physicalMemory: 8 << 30, isRunning: { false })
        } catch let error as InstallationError {
            refusal = error
        }
        let message = try #require(refusal).message
        try #require(message.contains("8 GB") && message.contains("16 GB"))
        try #require(try inventory() == before)

        let installer = try Installer(payload: helper.appending(path: "Contents/Resources"), edition: edition,
                                      home: home, systemApplications: system, physicalMemory: memory, isRunning: { false })
        try #require(installer.app.path == home.appending(path: "Applications/\(edition.appName)").path)
        try #require(installer.models.path == home.appending(path: "llm-models/gguf").path)
        return installer
    }

    private static func checkReceipts(_ installer: Installer) async throws -> [LocalModelFile] {
        var files: [LocalModelFile] = []
        for pin in [installer.manifest.model, installer.manifest.vision] {
            let file = installer.models.appending(path: pin.fileName)
            let identity = try #require(LocalModelFile(file))
            files.append(identity)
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
        let remaining = try FileManager.default.contentsOfDirectory(atPath: installer.models.path)
        try #require(remaining.count == 4)
        return files
    }

    private static func checkCatalog(_ installer: Installer) throws {
        // No default library roots, engine host or model load. Check stamps
        // first so discovery can read the GGUF headers without a repair hash.
        let catalog = AppCatalog(managed: installer.models)
            .discover(roots: [], home: installer.home, physicalMemory: memory)
        let rows = EngineService.options(catalog: catalog, status: .init(), physicalMemory: memory)
        let offered = rows.map { $0.model }
        try #require(offered == [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B])
        // The tiny development fixtures have no product name or valid header.
        let expected: [AppModel] = installer.edition == .release ? [.gemma4_12b] : []
        try #require(catalog.models.count == expected.count)
        let installed = rows.filter {
            if case .notInstalled = $0.availability { return false }
            return true
        }
        let installedModels = installed.map { $0.model }
        try #require(installedModels == expected)
        for row in rows where !expected.contains(row.model) {
            try #require(row.location == nil && row.imageUnderstandingLocation == nil)
        }
        guard installer.edition == .release else { return }
        let gemma = try #require(installed.first)
        try #require(gemma.availability == .ready && gemma.contextLength > 0)
        try #require(gemma.location?.standardizedFileURL == installer.model.standardizedFileURL)
        try #require(gemma.sizeBytes == installer.manifest.model.sizeBytes)
        let vision = installer.manifest.vision
        let projector = installer.models.appending(path: vision.fileName).standardizedFileURL
        try #require(gemma.seesImages && gemma.imageUnderstandingLocation?.standardizedFileURL == projector)
        try #require(gemma.imageUnderstandingBytes == vision.sizeBytes)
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
