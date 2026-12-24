import AppKit
import CryptoKit
import Darwin
import Foundation
import Testing
@testable import MferenceInstaller

// Synthetic app bundles and text in a private test root. No service, app or
// model launches, no keychain signing identity or installer privileges.
@Suite(.serialized)
struct OfflineInstallationTests {
    private static let model = Data("GGUF test document for offline install".utf8)
    private static let projector = Data("GGUF test image projection bytes".utf8)
    private static var pin: String { digest(model) }
    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func run(_ command: String, _ args: [String]) throws {
        let process = Process()
        process.executableURL = URL(filePath: command)
        process.arguments = args
        try process.run()
        process.waitUntilExit()
        try #require(process.terminationStatus == 0)
    }

    private static func app(_ url: URL, build: String, id: String = "ai.mference.app.dev",
                            pins: [String: Pin]? = nil) throws {
        let directory = url.appending(path: "Contents/MacOS")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let info = ["CFBundleIdentifier": id, "CFBundleVersion": build, "CFBundleShortVersionString": "0.4.0",
                    "CFBundleName": "Mference", "CFBundleExecutable": "Mference", "CFBundlePackageType": "APPL"]
        try PropertyListEncoder().encode(info).write(to: url.appending(path: "Contents/Info.plist"))
        let file = directory.appending(path: "Mference")
        try FileManager.default.copyItem(at: URL(filePath: "/usr/bin/true"), to: file)
        if let pins {
            let resources = url.appending(path: "Contents/Resources")
            try FileManager.default.createDirectory(at: resources, withIntermediateDirectories: false)
            try JSONEncoder().encode(pins).write(to: resources.appending(path: "Gemma.json"))
        }
        try Self.run("/usr/bin/codesign", ["--force", "--sign", "-", "--timestamp=none", url.path])
    }

    private func fixture(model: Data = Self.model, _ test: (Installer) throws -> Void) throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appending(path: "Mference installer – \(UUID().uuidString)")
        try manager.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: root) }
        let payload = root.appending(path: "Relocated installer.app/Contents/Resources")
        try manager.createDirectory(at: payload, withIntermediateDirectories: true)
        let original = root.appending(path: "Mference.app")
        let text = Pin(fileName: "fixture.gguf", sizeBytes: UInt64(model.count), sha256: Self.digest(model))
        let vision = Pin(fileName: "fixture-mmproj.gguf", sizeBytes: UInt64(Self.projector.count),
                         sha256: Self.digest(Self.projector))
        try Self.app(original, build: "12", pins: ["model": text, "vision": vision])
        let zip = payload.appending(path: "Mference.zip")
        try Self.run("/usr/bin/ditto", ["-c", "-k", "--keepParent", original.path, zip.path])
        let archive = try Data(contentsOf: zip)
        let manifest = Manifest(version: "0.4.0", build: 12, archiveSHA256: Self.digest(archive),
                                archiveBytes: UInt64(archive.count), appBytes: 1 << 20,
                                model: text, vision: vision, minimumMemoryGiB: 16)
        try JSONEncoder().encode(manifest).write(to: payload.appending(path: "Offline.json"))
        try model.write(to: payload.appending(path: manifest.model.fileName))
        try Self.projector.write(to: payload.appending(path: manifest.vision.fileName))
        let plan = try Installer(payload: payload, edition: .development, home: root,
                                 systemApplications: root.appending(path: "System Applications"),
                                 physicalMemory: 16 << 30, isRunning: { false })
        try test(plan)
    }

    @Test @MainActor func retryReviewsChangedDestinationBeforeAnyNewInstall() async throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? manager.removeItem(at: root) }
        let payload = root.appending(path: "Resources")
        let system = root.appending(path: "System Applications")
        let damaged = system.appending(path: "Mference.app")
        let personal = root.appending(path: "Applications/Mference.app")
        try manager.createDirectory(at: damaged, withIntermediateDirectories: true)
        let contents = Data("Existing application data".utf8)
        try contents.write(to: damaged.appending(path: "Existing"))
        try fixture { plan in try manager.copyItem(at: plan.payload, to: payload) }
        let controller = InstallController(readPlan: {
            try Installer(payload: payload, edition: .release, home: root, systemApplications: system,
                          physicalMemory: 16 << 30, isRunning: { false })
        })
        await controller.task?.value
        #expect(controller.plan?.app.path == damaged.path)
        controller.start()
        await controller.task?.value
        #expect(controller.issue != nil && !controller.complete)
        #expect(try Data(contentsOf: damaged.appending(path: "Existing")) == contents)

        // Simulate the person's explicit Finder move. A review is read-only,
        // even when the destination switches from system to personal.
        let kept = root.appending(path: "Previous app")
        try manager.moveItem(at: damaged, to: kept)
        controller.review()
        await controller.task?.value
        #expect(controller.issue == nil && !controller.complete)
        #expect(controller.plan?.app.path == personal.path)
        #expect(!manager.fileExists(atPath: personal.path))
        #expect(!manager.fileExists(atPath: damaged.path))
        #expect(try Data(contentsOf: kept.appending(path: "Existing")) == contents)
        #expect(!manager.fileExists(atPath: root.appending(path: "llm-models/gguf/fixture.gguf").path))

        // Initial conflicts also recover without an installer relaunch.
        try manager.createDirectory(at: personal, withIntermediateDirectories: true)
        try manager.createDirectory(at: damaged, withIntermediateDirectories: true)
        controller.review()
        await controller.task?.value
        #expect(controller.plan == nil && controller.issue != nil)
        try manager.moveItem(at: personal, to: root.appending(path: "Other copy"))
        controller.review()
        await controller.task?.value
        #expect(controller.plan?.app.path == damaged.path)
        #expect(controller.issue == nil && !controller.complete)
    }

    @Test func offlineInstallThenRetryReusesVerifiedModelAndKeepsOtherData() throws {
        try fixture { plan in
            let fm = FileManager.default
            #expect(!fm.fileExists(atPath: plan.app.path))
            #expect(!fm.fileExists(atPath: plan.model.path))
            try plan.install()
            #expect(try Data(contentsOf: plan.model) == Self.model)
            let stamp = try Self.receipt(plan)
            #expect(stamp.pin == Self.pin)
            let projector = plan.model.deletingLastPathComponent().appending(path: plan.manifest.vision.fileName)
            #expect(try Data(contentsOf: projector) == Self.projector)
            let visionStamp = try Self.receipt(plan, file: projector)
            #expect(visionStamp.pin == Self.digest(Self.projector))
            let unrelated = plan.model.deletingLastPathComponent().appending(path: "keep.gguf")
            try Data("other".utf8).write(to: unrelated)
            let regular = plan.home.appending(path: "Applications/Mference.app")
            try Self.app(regular, build: "5", id: "ai.mference.app")
            try plan.install()
            #expect(try Self.receipt(plan).inode == stamp.inode)
            #expect(try Self.receipt(plan, file: projector).inode == visionStamp.inode)
            #expect(try Data(contentsOf: unrelated) == Data("other".utf8))
            #expect(try Self.build(at: regular) == "5")
            #expect(try Self.build(at: plan.app) == "12")
            #expect(plan.app.path != regular.path)
            #expect(plan.model.path.hasSuffix("/llm-models/gguf/fixture.gguf"))
            try Self.run("/usr/bin/codesign", ["--verify", "--deep", "--strict", plan.app.path])
        }
    }

    // Independent decoder matching DownloadManager.FileStamp.
    private struct Receipt: Decodable {
        let pin: String
        let device: dev_t
        let inode: ino_t
        let seconds, nanos: Int
    }

    private static func receipt(_ plan: Installer, file: URL? = nil) throws -> Receipt {
        let file = file ?? plan.model
        let name = file.deletingLastPathComponent().appending(path: ".\(file.lastPathComponent).verified.json")
        let rows = try JSONDecoder().decode([Receipt].self, from: Data(contentsOf: name))
        try #require(rows.count == 1)
        let stamp = rows[0]
        var info = stat()
        try #require(lstat(file.path, &info) == 0)
        #expect(stamp.device == info.st_dev)
        #expect(stamp.inode == info.st_ino)
        #expect(stamp.seconds == info.st_ctimespec.tv_sec)
        #expect(stamp.nanos == info.st_ctimespec.tv_nsec)
        return stamp
    }

    private static func build(at app: URL) throws -> String? {
        let data = try Data(contentsOf: app.appending(path: "Contents/Info.plist"))
        return try PropertyListDecoder().decode([String: String].self, from: data)["CFBundleVersion"]
    }

    @Test @MainActor func openTargetsOnlyTheInstalledBundleAndNeverUsesAnotherRunningCopy() throws {
        try fixture { plan in
            try plan.install()
            let launch = try plan.prepareLaunch()
            #expect(!launch.configuration.allowsRunningApplicationSubstitution)
            #expect(!launch.configuration.createsNewApplicationInstance)
            #expect(launch.matches(bundleID: plan.edition.appID, url: plan.app))
            let other = plan.home.appending(path: "another copy.app")
            try FileManager.default.copyItem(at: plan.app, to: other)
            #expect(!launch.matches(bundleID: plan.edition.appID, url: other))
            #expect(!launch.matches(bundleID: Edition.release.appID, url: plan.app))
            #expect(!launch.matches(bundleID: plan.edition.appID, url: nil))
            let busy = try Installer(payload: plan.payload, edition: plan.edition, home: plan.home,
                                     systemApplications: plan.home, physicalMemory: 16 << 30, isRunning: { true })
            #expect(throws: InstallationError.self) { _ = try busy.prepareLaunch() }
            try FileManager.default.moveItem(at: plan.app, to: plan.home.appending(path: "moved.app"))
            try FileManager.default.moveItem(at: other, to: plan.app)
            #expect(!launch.matches(bundleID: plan.edition.appID, url: plan.app))
            try Data("changed".utf8).write(to: plan.app.appending(path: "Contents/Resources/Gemma.json"))
            #expect(throws: InstallationError.self) { _ = try plan.prepareLaunch() }
        }
    }

    @Test func missingOrDisconnectedPayloadNeverLeavesAnAppOrReceipts() throws {
        try fixture { plan in
            let fm = FileManager.default
            let moved = plan.home.appending(path: "Offline")
            #expect(throws: (any Error).self) {
                try plan.install(progress: { step in
                    if case .copying = step, fm.fileExists(atPath: plan.payload.path) {
                        try fm.moveItem(at: plan.payload, to: moved)
                    }
                })
            }
            #expect(!fm.fileExists(atPath: plan.app.path))
            #expect(try fm.contentsOfDirectory(atPath: plan.models.path).isEmpty)
            try fm.moveItem(at: moved, to: plan.payload)
            try plan.install()
            _ = try Self.receipt(plan)
        }
    }

    @Test func manifestAndAppMetadataMustBeBoundedLocalFiles() throws {
        try fixture { plan in
            let url = plan.payload.appending(path: "Offline.json")
            let original = try Data(contentsOf: url)
            func load() throws {
                _ = try Installer(payload: plan.payload, edition: plan.edition, home: plan.home,
                                  systemApplications: plan.home, physicalMemory: 16 << 30, isRunning: { false })
            }
            try (original + Data(repeating: 32, count: 128 << 10)).write(to: url)
            #expect(throws: InstallationError.self) { try load() }
            let source = plan.home.appending(path: "Other.json")
            try original.write(to: source)
            let manager = FileManager.default
            try manager.removeItem(at: url)
            try manager.createSymbolicLink(at: url, withDestinationURL: source)
            #expect(throws: InstallationError.self) { try load() }
            try manager.removeItem(at: url)
            try original.write(to: url)
            let info = plan.app.appending(path: "Contents/Info.plist")
            try manager.createDirectory(at: info.deletingLastPathComponent(), withIntermediateDirectories: true)
            try #require(mkfifo(info.path, 0o600) == 0)
            #expect(throws: InstallationError.self) { try plan.install() }
            #expect(!manager.fileExists(atPath: plan.model.path))
        }
    }

    // Preserve the on-disk state just before publication, as if the helper
    // lost power without running its normal cleanup. No process is killed.
    private func interruptBeforeCommit(_ plan: Installer, corruptCopy: Bool = false) throws -> URL {
        let fm = FileManager.default
        let snapshot = plan.home.appending(path: "interrupted-stage")
        var staging: URL?
        #expect(throws: CancellationError.self) {
            try plan.install(progress: { step in
                if corruptCopy, case .copying = step {
                    // Inject a bad write before setup records the file identity.
                    let children = try fm.contentsOfDirectory(at: plan.models, includingPropertiesForKeys: nil)
                    let folder = try #require(children.first { $0.lastPathComponent.hasPrefix(".mference-install-") })
                    let staged = folder.appending(path: plan.manifest.model.fileName + ".partial")
                    if fm.fileExists(atPath: staged.path) {
                        try Data(repeating: 19, count: Self.model.count).write(to: staged, options: .atomic)
                    }
                }
                if case .verifying(let fraction) = step, fraction == 1 {
                    let children = try fm.contentsOfDirectory(at: plan.models, includingPropertiesForKeys: nil)
                    let folder = try #require(children.first { $0.lastPathComponent.hasPrefix(".mference-install-") })
                    try fm.moveItem(at: folder, to: snapshot)
                    staging = folder
                    throw CancellationError()
                }
            })
        }
        let folder = try #require(staging)
        try fm.moveItem(at: snapshot, to: folder)
        return folder
    }

    @Test func retryCanRecheckStagedWeightsWithoutSpaceForAnotherCopy() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "9")
            let folder = try interruptBeforeCommit(plan)
            #expect(try Self.build(at: plan.app) == "9")
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            let appSpace = (1 << 30) + plan.manifest.appBytes + plan.manifest.archiveBytes
            var verified = 0
            try plan.install(capacity: { _ in appSpace }, progress: { step in
                if case .copying = step { Issue.record("A completed file was copied again") }
                if case .verifying = step { verified += 1 }
            })
            #expect(verified == 2)
            #expect(try Self.build(at: plan.app) == "12")
            #expect(!FileManager.default.fileExists(atPath: folder.path))
            _ = try Self.receipt(plan)
        }
    }

    @Test func recoveredBadCopyCanBeRetriedWithoutRedownloadingTheInstaller() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "9")
            let folder = try interruptBeforeCommit(plan, corruptCopy: true)
            let staged = folder.appending(path: plan.manifest.model.fileName + ".partial")
            do {
                try plan.install()
                Issue.record("A damaged copy passed verification")
            } catch let problem as InstallationError {
                #expect(problem.fileToShow?.resolvingSymlinksInPath().path == staged.resolvingSymlinksInPath().path)
            }
            #expect(try Self.build(at: plan.app) == "9")
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            try plan.install()
            #expect(try Data(contentsOf: plan.model) == Self.model)
            #expect(try Data(contentsOf: staged) == Data(repeating: 19, count: Self.model.count))
            #expect(try Self.build(at: plan.app) == "12")
            _ = try Self.receipt(plan)
        }
    }

    @Test func retrySkipsChangedStageAndPreservesUnrecognizedData() throws {
        try fixture { plan in
            let folder = try interruptBeforeCommit(plan)
            let staged = folder.appending(path: plan.manifest.model.fileName + ".partial")
            let wrong = Data(repeating: 19, count: Self.model.count)
            try wrong.write(to: staged, options: .atomic)
            let keep = folder.appending(path: "Keep me")
            try Self.model.write(to: keep)
            try plan.install()
            #expect(try Data(contentsOf: plan.model) == Self.model)
            #expect(try Data(contentsOf: staged) == wrong)
            #expect(try Data(contentsOf: keep) == Self.model)
            _ = try Self.receipt(plan)
        }
    }

    @Test func aRecoveredFileChangingDuringReadBackCannotReplaceTheApp() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "9")
            let folder = try interruptBeforeCommit(plan)
            let staged = folder.appending(path: plan.manifest.model.fileName + ".partial")
            let other = Data(repeating: 19, count: Self.model.count)
            #expect(throws: (any Error).self) {
                try plan.install(progress: { step in
                    if case .verifying(let fraction) = step, fraction == 1 {
                        try other.write(to: staged, options: .atomic)
                    }
                })
            }
            #expect(try Data(contentsOf: staged) == other)
            #expect(try Self.build(at: plan.app) == "9")
            #expect(!FileManager.default.fileExists(atPath: plan.receipt.path))
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
        }
    }

    @Test func invalidModelAndArchiveCannotReachTheLibraryOrReplaceTheApp() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "9")
            let source = plan.payload.appending(path: plan.manifest.model.fileName)
            try Data(repeating: 1, count: Self.model.count).write(to: source)
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            #expect(try Self.build(at: plan.app) == "9")
            try Data("cut".utf8).write(to: source)
            #expect(throws: (any Error).self) { try plan.install() }
            try Self.model.write(to: source)
            let zip = plan.payload.appending(path: "Mference.zip")
            var content = try Data(contentsOf: zip)
            content[0] ^= 1
            try content.write(to: zip)
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            #expect(try Self.build(at: plan.app) == "9")
        }
    }

    @Test func corruptProjectorCannotInstallOrLeaveHalfThePairInTheLibrary() throws {
        try fixture { plan in
            let source = plan.payload.appending(path: plan.manifest.vision.fileName)
            try Data(repeating: 13, count: Self.projector.count).write(to: source)
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(!FileManager.default.fileExists(atPath: plan.app.path))
            #expect(try FileManager.default.contentsOfDirectory(
                atPath: plan.model.deletingLastPathComponent().path).isEmpty)
        }
    }

    @Test func repairOnlyMissingProjectorAndRollbackStaleReceiptOnCancellation() throws {
        try fixture { plan in
            let fm = FileManager.default
            try plan.install()
            let initial = try Self.receipt(plan)
            let vision = plan.model.deletingLastPathComponent().appending(path: plan.manifest.vision.fileName)
            try fm.removeItem(at: vision)
            let old = Data("""
                [{"pin":"\(Self.pin)","device":0,"inode":1,"seconds":1,"nanos":0}]
                """.utf8)
            try old.write(to: plan.receipt)
            #expect(throws: CancellationError.self) {
                try plan.install(progress: { event in
                    if event == .activating { throw CancellationError() }
                })
            }
            #expect(!fm.fileExists(atPath: vision.path))
            #expect(try Data(contentsOf: plan.receipt) == old)
            try plan.install()
            #expect(try Self.receipt(plan).inode == initial.inode)
            #expect(try Self.receipt(plan, file: vision).pin == Self.digest(Self.projector))
        }
    }

    @Test func existingWrongBytesAndSymlinksAreNeverOverwritten() throws {
        try fixture { plan in
            let fm = FileManager.default
            let directory = plan.model.deletingLastPathComponent()
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            let other = directory.appending(path: "other.data")
            let bad = Data(repeating: 0, count: Self.model.count)
            try bad.write(to: plan.model)
            do {
                try plan.install()
                Issue.record("A damaged model was accepted.")
            } catch let error as InstallationError {
                #expect(error.fileToShow == plan.model)
                #expect(error.message.contains("Move"))
                #expect(!error.message.contains(plan.home.path))
                #expect(!error.message.lowercased().contains("download"))
            }
            #expect(try Data(contentsOf: plan.model) == bad)
            try fm.moveItem(at: plan.model, to: other)
            try fm.createSymbolicLink(at: plan.model, withDestinationURL: other)
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(try Data(contentsOf: other) == bad)
            try fm.removeItem(at: plan.model)
            try fm.createSymbolicLink(at: directory.appending(path: ".fixture.gguf.verified.json"),
                                      withDestinationURL: other)
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(try Data(contentsOf: other) == bad)
            #expect(!fm.fileExists(atPath: plan.app.path))
            #expect(!fm.fileExists(atPath: plan.model.path))
        }
    }

    @Test func permissionToInstallIsNotPermissionToDowngradeOrChangeIdentity() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "9", id: "ai.mference.app")
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(try Self.build(at: plan.app) == "9")
            try FileManager.default.removeItem(at: plan.app)
            try Self.app(plan.app, build: "13")
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(try Self.build(at: plan.app) == "13")
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
        }
    }

    @Test(arguments: [false, true]) @MainActor
    func eightGiBUpgradeRefusesBeforeChangingExistingFiles(systemCopy: Bool) async throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appending(path: UUID().uuidString)
        try manager.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: root) }
        let home = root.appending(path: "Home")
        let system = root.appending(path: "System Applications")
        let apps = systemCopy ? system : home.appending(path: "Applications")
        let app = apps.appending(path: Edition.release.appName)
        let models = home.appending(path: "llm-models/gguf")
        let payload = root.appending(path: "Resources")
        func put(_ data: Data, at url: URL) throws {
            try manager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url, options: .withoutOverwriting)
        }

        // Review reads the manifest before staging. This fixture needs no executable or signature.
        let text = Pin(fileName: "fixture.gguf", sizeBytes: UInt64(Self.model.count), sha256: Self.pin)
        let vision = Pin(fileName: "fixture-mmproj.gguf", sizeBytes: UInt64(Self.projector.count),
                         sha256: Self.digest(Self.projector))
        let manifest = Manifest(version: "0.4.0-beta.2", build: 12, archiveSHA256: Self.digest(Data([1])),
                                archiveBytes: 1, appBytes: 1, model: text, vision: vision, minimumMemoryGiB: 16)
        try put(JSONEncoder().encode(manifest), at: payload.appending(path: "Offline.json"))
        let previous = ["CFBundleIdentifier": Edition.release.appID, "CFBundleVersion": "11"]
        try put(PropertyListEncoder().encode(previous), at: app.appending(path: "Contents/Info.plist"))
        try put(Self.model, at: models.appending(path: text.fileName))
        try put(Self.projector, at: models.appending(path: vision.fileName))
        for pin in [text, vision] {
            try put(Data("old receipt".utf8), at: models.appending(path: ".\(pin.fileName).verified.json"))
        }
        try put(Data("old chat".utf8), at: home.appending(path: "Library/Application Support/Mference/Mference.store"))

        // Include hidden staging directories and receipts, and detect even a same-byte replacement.
        struct Entry: Equatable {
            let inode: ino_t
            let seconds, nanos: Int
            let bytes: Data?
        }
        func snapshot() throws -> [String: Entry] {
            var entries: [String: Entry] = [:]
            for path in try manager.subpathsOfDirectory(atPath: root.path) {
                let url = root.appending(path: path)
                var info = stat()
                guard lstat(url.path, &info) == 0 else { throw CocoaError(.fileReadUnknown) }
                let kind = info.st_mode & S_IFMT
                guard kind == S_IFDIR || kind == S_IFREG else { throw CocoaError(.fileReadUnsupportedScheme) }
                let bytes = kind == S_IFREG ? try Data(contentsOf: url) : nil
                entries[path] = Entry(inode: info.st_ino, seconds: info.st_ctimespec.tv_sec,
                                      nanos: info.st_ctimespec.tv_nsec, bytes: bytes)
            }
            return entries
        }

        let before = try snapshot()
        let supported = try Installer(payload: payload, edition: .release, home: home,
                                      systemApplications: system, physicalMemory: 16 << 30, isRunning: { false })
        try #require(supported.app.path == app.path)
        let controller = InstallController(readPlan: {
            try Installer(payload: payload, edition: .release, home: home, systemApplications: system,
                          physicalMemory: 8 << 30, isRunning: { false })
        })
        for retry in [false, true] {
            if retry { controller.review() }
            await controller.task?.value
            let issue = try #require(controller.issue)
            #expect(issue.contains("8 GB") && issue.contains("16 GB"))
            try #require(controller.plan == nil)
            #expect(controller.fileToShow == nil)
            controller.start()
            #expect(controller.task == nil && controller.step == nil && !controller.complete)
            #expect(try snapshot() == before)
        }
    }

    @Test func refusedMemoryDiskOrRunningAppLeavesInstallationUntouched() throws {
        try fixture { plan in
            do {
                _ = try Installer(payload: plan.payload, edition: .development, home: plan.home,
                                  systemApplications: plan.home, physicalMemory: 8 << 30, isRunning: { false })
                Issue.record("A Mac below the required memory was accepted.")
            } catch let error as InstallationError {
                #expect(error.message.contains("8 GB") && error.message.contains("16 GB"))
                #expect(error.message.contains("macOS"))
                #expect(error.fileToShow == nil)
            }
            let busy = try Installer(payload: plan.payload, edition: .development, home: plan.home,
                                     systemApplications: plan.home, physicalMemory: 16 << 30, isRunning: { true })
            #expect(throws: (any Error).self) { try busy.install() }
            #expect(throws: (any Error).self) { try plan.install(capacity: { _ in 0 }) }
            #expect(!FileManager.default.fileExists(atPath: plan.app.path))
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
        }
    }

    @Test func cancelAfterCopyAndFailedUpgradeRestoreTheOldState() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "9")
            #expect(throws: CancellationError.self) {
                try plan.install(progress: { progress in
                    if case .verifying = progress { throw CancellationError() }
                })
            }
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            #expect(try Self.build(at: plan.app) == "9")
            #expect(throws: CancellationError.self) {
                try plan.install(progress: { progress in
                    if case .activating = progress { throw CancellationError() }
                })
            }
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            #expect(!FileManager.default.fileExists(atPath: plan.receipt.path))
            #expect(try FileManager.default.contentsOfDirectory(
                atPath: plan.model.deletingLastPathComponent().path).isEmpty)
            #expect(try Self.build(at: plan.app) == "9")
            try plan.install()
            #expect(try Self.build(at: plan.app) == "12")
            _ = try Self.receipt(plan)
        }
    }

    @Test func changedModelNamesAndUntrustedReleaseAppsAreRefused() throws {
        try fixture { plan in
            let production = try Installer(payload: plan.payload, edition: .release, home: plan.home,
                                           systemApplications: plan.home, physicalMemory: 16 << 30,
                                           isRunning: { false })
            #expect(throws: (any Error).self) { try production.install() }
            let url = plan.payload.appending(path: "Offline.json")
            let input = try String(contentsOf: url, encoding: .utf8)
            try input.replacingOccurrences(of: "fixture.gguf", with: "../escape.gguf").write(to: url, atomically: true, encoding: .utf8)
            #expect(throws: (any Error).self) {
                try Installer(payload: plan.payload, edition: .development, home: plan.home,
                              systemApplications: plan.home, physicalMemory: 16 << 30, isRunning: { false })
            }
        }
    }

    @Test func rewrittenManifestAndWeightsMustStillMatchTheSignedApp() throws {
        try fixture { plan in
            let sample = Data(repeating: 41, count: (8 << 20) + 17)
            let source = plan.payload.appending(path: plan.manifest.model.fileName)
            try sample.write(to: source)
            let json = plan.payload.appending(path: "Offline.json")
            var manifest = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: json)) as? [String: Any])
            manifest["model"] = ["fileName": plan.manifest.model.fileName,
                                 "sizeBytes": sample.count, "sha256": Self.digest(sample)]
            try JSONSerialization.data(withJSONObject: manifest).write(to: json)
            let edited = try Installer(payload: plan.payload, edition: .development, home: plan.home,
                                       systemApplications: plan.home, physicalMemory: 16 << 30,
                                       isRunning: { false })
            #expect(throws: (any Error).self) { try edited.install() }
            #expect(!FileManager.default.fileExists(atPath: plan.app.path))
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
        }
    }

    @Test func progressIsOrderedAndChecksEveryChunkOfASubstantialFixture() throws {
        let sample = Data(repeating: 41, count: (8 << 20) + 17)
        try fixture(model: sample) { edited in
            var events: [Step] = []
            try edited.install(progress: { events.append($0) })
            #expect(events.first == .preparing)
            #expect(events.last == .activating)
            let values = events.compactMap(\.fraction)
            #expect(values.count >= 6)
            #expect(values.sorted() == values)
            #expect(values.first ?? 0 > 0)
            #expect(values.last == 1)
            #expect(try Data(contentsOf: edited.model) == sample)
        }
    }

    @Test func incomingCodeMustMatchTheInstalledDesignatedRequirement() throws {
        try fixture { plan in
            let original = plan.home.appending(path: "Mference.app")
            try plan.install()
            try Installer.verifyUpgrade(from: original, to: plan.app)
            let other = plan.home.appending(path: "Other.app")
            try Self.app(other, build: "12", id: "ai.other.app")
            #expect(throws: (any Error).self) { try Installer.verifyUpgrade(from: original, to: other) }
        }
    }

    @Test func foreignReceiptAndPrivatePathsAreNotExposedOrChanged() throws {
        try fixture { plan in
            try FileManager.default.createDirectory(at: plan.models, withIntermediateDirectories: true)
            let unrelated = Data("[]".utf8)
            try unrelated.write(to: plan.receipt)
            #expect(throws: InstallationError.self) { try plan.install() }
            #expect(try Data(contentsOf: plan.receipt) == unrelated)
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            let error = CocoaError(.fileWriteNoPermission, userInfo: [NSFilePathErrorKey: plan.home.path])
            #expect(!InstallationError.describe(error).contains(plan.home.path))
            #expect(InstallationError.describe(POSIXError(.ENOSPC)).contains("space"))
        }
    }

    @Test func anUnrecognizedHelperHasNoInstallationDestination() {
        #expect(Edition(installerID: "ai.mference.app.installer") == .release)
        #expect(Edition(installerID: "ai.mference.app.dev.installer") == .development)
        #expect(Edition(installerID: "ai.mference.app") == nil)
        #expect(Edition(installerID: nil) == nil)
    }

    @Test func aChangedStagedProjectorCannotReceiveAReceipt() throws {
        try fixture { plan throws in
            var changed = false
            #expect(throws: (any Error).self) {
                try plan.install(progress: { step in
                    guard case .copying(let fraction) = step, fraction > 0.5, !changed else { return }
                    let folders = try FileManager.default.contentsOfDirectory(at: plan.models,
                                                                               includingPropertiesForKeys: nil)
                    let folder = try #require(folders.first { $0.lastPathComponent.hasPrefix(".mference-install-") })
                    let staged = folder.appending(path: plan.manifest.vision.fileName + ".partial")
                    let handle = try FileHandle(forWritingTo: staged)
                    try handle.write(contentsOf: Data([0]))
                    try handle.close()
                    changed = true
                })
            }
            #expect(changed)
            #expect(try FileManager.default.contentsOfDirectory(atPath: plan.models.path).isEmpty)
            #expect(!FileManager.default.fileExists(atPath: plan.app.path))
        }
    }

    @Test func modelReplacedDuringVerificationWinsOverOurInstall() throws {
        try fixture { plan in
            try FileManager.default.createDirectory(at: plan.models, withIntermediateDirectories: true)
            try Self.model.write(to: plan.model)
            let other = Data(repeating: 19, count: Self.model.count)
            #expect(throws: (any Error).self) {
                try plan.install(progress: { step in
                    if case .verifying(let fraction) = step, fraction == 1 {
                        try other.write(to: plan.model, options: .atomic)
                    }
                })
            }
            #expect(try Data(contentsOf: plan.model) == other)
            #expect(try FileManager.default.contentsOfDirectory(atPath: plan.models.path) == [plan.model.lastPathComponent])
            #expect(!FileManager.default.fileExists(atPath: plan.app.path))
        }
    }

    @Test func aCompetingReceiptIsPreservedEvenDuringRollback() throws {
        try fixture { plan throws in
            let other = Data("external change".utf8)
            #expect(throws: (any Error).self) {
                try plan.install(progress: { step in
                    if step == .activating { try other.write(to: plan.receipt, options: .atomic) }
                })
            }
            #expect(try Data(contentsOf: plan.receipt) == other)
            #expect(try FileManager.default.contentsOfDirectory(atPath: plan.models.path) == [plan.receipt.lastPathComponent])
            #expect(!FileManager.default.fileExists(atPath: plan.app.path))
        }
    }

    @Test func existingAppContentsMustStillBeSignedAtActivation() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "9")
            let binary = plan.app.appending(path: "Contents/MacOS/Mference")
            let changed = Data("some other app".utf8)
            #expect(throws: (any Error).self) {
                try plan.install(progress: { step in
                    if step == .activating { try changed.write(to: binary, options: .atomic) }
                })
            }
            #expect(try Data(contentsOf: binary) == changed)
            #expect(try Self.build(at: plan.app) == "9")
            #expect(try FileManager.default.contentsOfDirectory(atPath: plan.models.path).isEmpty)
        }
    }

    @Test func symlinkedLibraryRootsAndWrongSignedReleaseIdentitiesAreRefused() throws {
        try fixture { plan in
            let fm = FileManager.default
            let unrelated = plan.home.appending(path: "unrelated")
            try fm.createDirectory(at: unrelated, withIntermediateDirectories: false)
            let library = plan.models.deletingLastPathComponent()
            try fm.createSymbolicLink(at: library, withDestinationURL: unrelated)
            #expect(throws: (any Error).self) { try plan.install() }
            #expect(try fm.contentsOfDirectory(atPath: unrelated.path).isEmpty)
            try fm.removeItem(at: library)
            let system = plan.home.appending(path: "System Applications")
            let existing = system.appending(path: "Mference.app")
            try Self.app(existing, build: "7", id: "ai.mference.app")
            let release = try Installer(payload: plan.payload, edition: .release, home: plan.home,
                                        systemApplications: system, physicalMemory: 16 << 30, isRunning: { false })
            #expect(release.app == existing)
            #expect(throws: (any Error).self) { try release.install() }
            #expect(try Self.build(at: existing) == "7")
            try Self.app(plan.home.appending(path: "Applications/Mference.app"), build: "9", id: "ai.mference.app")
            #expect(throws: (any Error).self) {
                try Installer(payload: plan.payload, edition: .release, home: plan.home,
                              systemApplications: system, physicalMemory: 16 << 30, isRunning: { false })
            }
        }
    }

    @Test func theExactSpaceThresholdIncludesBothFilesAndNoHomeInAnError() throws {
        try fixture { plan in
            let appBytes = plan.manifest.appBytes + plan.manifest.archiveBytes
            let expected = appBytes + UInt64(Self.model.count + Self.projector.count) + (1 << 30)
            do {
                try plan.install(capacity: { _ in expected - 1 })
                Issue.record("An undersized volume was accepted.")
            } catch {
                #expect(!error.localizedDescription.contains(plan.home.path))
                #expect(error.localizedDescription.contains("available"))
            }
            try plan.install(capacity: { _ in expected })
            // A retry only needs the app staging space and the safety margin.
            try plan.install(capacity: { _ in appBytes + (1 << 30) })
        }
    }

    @Test func cannotReplaceAnAppThatChangedDuringSetup() throws {
        try fixture { plan in
            try Self.app(plan.app, build: "10")
            #expect(throws: (any Error).self) {
                try plan.install(progress: { event in
                    if event == .activating {
                        try FileManager.default.moveItem(at: plan.app, to: plan.home.appending(path: "saved.app"))
                        try Self.app(plan.app, build: "14")
                    }
                })
            }
            #expect(try Self.build(at: plan.app) == "14")
            #expect(!FileManager.default.fileExists(atPath: plan.model.path))
            #expect(!FileManager.default.fileExists(atPath: plan.receipt.path))
        }
    }
}
