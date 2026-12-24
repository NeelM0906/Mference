import AppKit
import CryptoKit
import Darwin
import Foundation
import Security

struct InstallationError: LocalizedError {
    let message: String
    let fileToShow: URL?
    init(_ message: String, fileToShow: URL? = nil) {
        self.message = message
        self.fileToShow = fileToShow
    }
    var errorDescription: String? { message }

    // Avoid displaying raw OS errors with full paths, process arguments or
    // temporary names. Provide an action a person can take instead.
    static func describe(_ error: Error) -> String {
        if let problem = error as? Self { return problem.message }
        if error is DecodingError { return "The installer is incomplete. Open a fresh download." }
        let cocoa = (error as? CocoaError)?.code
        let posix = (error as? POSIXError)?.code
        if cocoa == .fileWriteOutOfSpace || posix == .ENOSPC || posix == .EDQUOT {
            return "The disk ran out of space. Free some space and run setup again."
        }
        if cocoa == .fileWriteNoPermission || cocoa == .fileReadNoPermission ||
            posix == .EACCES || posix == .EPERM || posix == .EROFS {
            return "Check that you can write to the Applications and models folders, then try again."
        }
        return "Setup could not finish. Reopen the disk image and try again."
    }
}

struct Pin: Codable, Equatable, Sendable {
    let fileName: String
    let sizeBytes: UInt64
    let sha256: String
}

/// Offline.json is sealed with the helper, including the pins read from
/// ProductWeights at build time. The surrounding read-only DMG is signed too.
struct Manifest: Codable, Sendable, Equatable {
    let version: String
    let build: Int
    let archiveSHA256: String
    let archiveBytes, appBytes: UInt64
    let model, vision: Pin
    let minimumMemoryGiB: UInt64

    func validate(physicalMemory: UInt64) throws {
        guard build > 0, !version.isEmpty, minimumMemoryGiB > 0, minimumMemoryGiB <= 1_024,
              !model.fileName.lowercased().contains("mmproj"), vision.fileName.lowercased().contains("mmproj"),
              [model, vision].allSatisfy({ $0.fileName.wholeMatch(of: /[a-zA-Z0-9][a-zA-Z0-9_.-]*\.gguf/) != nil }),
              [model.sha256, vision.sha256, archiveSHA256].allSatisfy({ $0.wholeMatch(of: /[a-f0-9]{64}/) != nil }),
              [model.sizeBytes, vision.sizeBytes, archiveBytes, appBytes].allSatisfy({ $0 > 0 && $0 < 1 << 40 }) else {
            throw InstallationError("The installer manifest is invalid. Download a fresh copy.")
        }
        guard physicalMemory >= (minimumMemoryGiB << 30) else {
            throw InstallationError("This Mac has \(physicalMemory >> 30) GB of memory. Gemma 4 12B needs at least \(minimumMemoryGiB) GB to leave room for macOS and your other apps.")
        }
    }
}

enum Edition: Sendable {
    case development, release

    static let developerID = #"anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = WJG99LR2KK"#

    var appID: String { self == .release ? "ai.mference.app" : "ai.mference.app.dev" }
    var appName: String { self == .release ? "Mference.app" : "Mference Development.app" }
    var installerID: String { appID + ".installer" }

    init?(installerID: String?) {
        switch installerID {
        case Self.development.installerID: self = .development
        case Self.release.installerID: self = .release
        default: return nil
        }
    }
}

enum Step: Sendable, Equatable {
    case preparing, copying(Double), verifying(Double), activating

    var fraction: Double? {
        switch self {
        case .copying(let value), .verifying(let value): value
        case .preparing, .activating: nil
        }
    }
}

/// A path alone can point at a different copy by the time Launch Services
/// responds. Check the exact directory that passed code-signature validation.
struct LaunchTarget: Sendable {
    let app: URL
    let bundleID: String
    fileprivate let device: dev_t
    fileprivate let inode: ino_t

    @MainActor var configuration: NSWorkspace.OpenConfiguration {
        let settings = NSWorkspace.OpenConfiguration()
        settings.allowsRunningApplicationSubstitution = false
        return settings
    }

    func matches(bundleID: String?, url: URL?) -> Bool {
        guard bundleID == self.bundleID, let url,
              app.resolvingSymlinksInPath().path == url.resolvingSymlinksInPath().path,
              let actual = try? FileVersion.read(url, directory: true) else { return false }
        return actual.device == device && actual.inode == inode
    }
}

struct Installer: Sendable {
    let payload, home, app: URL
    private let systemApplications: URL
    var models: URL { home.appending(path: "llm-models/gguf") }
    var model: URL { models.appending(path: manifest.model.fileName) }
    var receipt: URL { models.appending(path: ".\(manifest.model.fileName).verified.json") }
    let manifest: Manifest
    let edition: Edition
    let isRunning: @Sendable () -> Bool

    init(payload: URL, edition: Edition, home: URL, systemApplications: URL, physicalMemory: UInt64,
         isRunning: @escaping @Sendable () -> Bool) throws {
        self.home = home
        self.systemApplications = systemApplications
        self.payload = payload
        self.isRunning = isRunning
        self.edition = edition
        let data = try FileVersion.data(payload.appending(path: "Offline.json"), maximum: 64 << 10)
        let manifest = try JSONDecoder().decode(Manifest.self, from: data)
        try manifest.validate(physicalMemory: physicalMemory)
        self.manifest = manifest
        app = try Self.destination(home: home, systemApplications: systemApplications, edition: edition)
    }

    func prepareLaunch() throws -> LaunchTarget {
        try checkIdle()
        guard let current = try FileVersion.read(app, directory: true) else { throw Self.changed }
        try validateApp(app, existing: false)
        try checkIdle()
        guard try FileVersion.read(app, directory: true) == current else { throw Self.changed }
        return LaunchTarget(app: app, bundleID: edition.appID, device: current.device, inode: current.inode)
    }

    private static func destination(home: URL, systemApplications: URL, edition: Edition) throws -> URL {
        // Use the user's own Applications directory for new installs. Honor
        // an existing system copy without crossing release/dev identities.
        let personal = home.appending(path: "Applications").appending(path: edition.appName)
        let system = systemApplications.appending(path: edition.appName)
        if edition == .release, try FileVersion.read(system, directory: true) != nil {
            guard try FileVersion.read(personal, directory: true) == nil else {
                throw InstallationError("Mference is in both Applications folders. Keep one copy and try again.")
            }
            return system
        }
        return personal
    }

    func install(capacity: (URL) throws -> UInt64 = Installer.capacity,
                 progress: (Step) throws -> Void = { _ in }) throws {
        try progress(.preparing)
        try checkIdle()
        let applications = app.deletingLastPathComponent()
        for url in [models.deletingLastPathComponent(), models, applications] {
            if try FileVersion.read(url, directory: true) == nil {
                try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
            }
        }
        let lock = open(models.path, O_RDONLY | O_NOFOLLOW | O_DIRECTORY)
        guard lock >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { close(lock) }
        guard flock(lock, LOCK_EX | LOCK_NB) == 0 else {
            throw InstallationError("Another installation is using the models folder. Wait for it to finish.")
        }
        let currentApp = try FileVersion.read(app, directory: true)
        if currentApp != nil { try validateApp(app, existing: true) }
        // The text model becomes visible only after its projector.
        let files = try [manifest.vision, manifest.model].map { try Item(pin: $0, in: models) }
        let appNeed = manifest.appBytes + manifest.archiveBytes
        let modelNeed = files.filter(\.needsCopy).reduce(UInt64(0)) { $0 + $1.pin.sizeBytes }
        let sameDisk = try FileVersion.read(models, directory: true)?.device ==
            FileVersion.read(applications, directory: true)?.device
        try checkSpace(applications, need: appNeed + (sameDisk ? modelNeed : 0), capacity: capacity)
        if !sameDisk { try checkSpace(models, need: modelNeed, capacity: capacity) }

        let appStage = try stage(in: applications)
        defer { try? FileManager.default.removeItem(at: appStage) }
        let modelStage = try stage(in: models)
        defer { try? FileManager.default.removeItem(at: modelStage) }
        let archive = appStage.appending(path: "Mference.zip")
        _ = try verify(payload.appending(path: "Mference.zip"), bytes: manifest.archiveBytes,
                       digest: manifest.archiveSHA256, copyTo: archive)
        _ = try verify(archive, bytes: manifest.archiveBytes, digest: manifest.archiveSHA256)
        try Self.run("/usr/bin/ditto", ["-x", "-k", archive.path, appStage.path],
                     failure: "The application could not be unpacked. Check free space and try again.")
        let stagedApp = appStage.appending(path: "Mference.app")
        try validateApp(stagedApp, existing: false)

        // Hash only fixed-size chunks. A staged model is read back from disk
        // before the atomic rename. Never overwrite a user's copy or a link.
        let total = Double(modelNeed + manifest.model.sizeBytes + manifest.vision.sizeBytes)
        var done = 0.0
        var prepared: [(Item, URL, FileVersion)] = []
        for file in files {
            let pin = file.pin
            let incoming = file.recovered?.url ?? modelStage.appending(path: pin.fileName + ".partial")
            let size = Double(pin.sizeBytes)
            if file.needsCopy {
                _ = try verify(payload.appending(path: pin.fileName), bytes: pin.sizeBytes,
                               digest: pin.sha256, copyTo: incoming) {
                    try progress(.copying((done + size * $0) / total))
                }
                try Checkpoint.record(pin: pin, at: incoming)
                done += size
            }
            let checked: FileVersion
            do {
                checked = try verify(file.original == nil ? incoming : file.target, bytes: pin.sizeBytes,
                                     digest: pin.sha256, recovered: file.recovered) {
                    try progress(.verifying((done + size * $0) / total))
                }
            } catch is InstallationError where file.original != nil {
                throw InstallationError("The existing \(pin.fileName) could not be verified. Move it out of the models folder and try again.",
                                        fileToShow: file.target)
            }
            done += size
            prepared.append((file, incoming, checked))
        }

        // Publish the app last. A failed or cancelled upgrade leaves the old
        // app in place. A hard interruption may leave a verified model behind,
        // which a retry verifies and reuses.
        try checkIdle()
        var changes: [(target: URL, backup: URL?, version: FileVersion)] = []
        do {
            var verified: [(URL, FileVersion)] = []
            for (file, incoming, checked) in prepared {
                if file.original == nil {
                    guard try FileVersion.read(incoming) == checked else { throw Self.changed }
                    try publish(incoming, to: file.target, previous: nil)
                }
                guard let final = try FileVersion.read(file.target), final.matchesIdentity(of: checked),
                      file.original == nil || (checked == final && checked == file.original) else { throw Self.changed }
                verified.append((file.target, final))
                if file.original == nil { changes.append((file.target, nil, final)) }
                let stagedReceipt = modelStage.appending(path: file.receipt.lastPathComponent)
                let data = try JSONEncoder().encode([Stamp(pin: file.pin.sha256, file: final)])
                try data.write(to: stagedReceipt, options: .withoutOverwriting)
                try publish(stagedReceipt, to: file.receipt, previous: file.oldReceipt)
                guard let written = try FileVersion.read(file.receipt) else { throw Self.changed }
                verified.append((file.receipt, written))
                changes.append((file.receipt, file.oldReceipt == nil ? nil : stagedReceipt, written))
            }
            try progress(.activating)
            // A nested executable or resource can change without updating
            // the app directory's ctime. Recheck both seals before the swap.
            if currentApp != nil { try validateApp(app, existing: true) }
            try validateApp(stagedApp, existing: false)
            if currentApp != nil && edition == .release {
                try Self.verifyUpgrade(from: app, to: stagedApp)
            }
            try checkIdle()
            for (url, final) in verified {
                guard try FileVersion.read(url) == final else { throw Self.changed }
            }
            try publish(stagedApp, to: app, previous: currentApp, directory: true)
            for file in files { file.recovered?.removeMarker() }
        } catch {
            var failed = false
            for change in changes.reversed() {
                guard (try? FileVersion.read(change.target)) == change.version else { continue }
                do {
                    if let backup = change.backup {
                        try publish(backup, to: change.target, previous: change.version)
                    } else {
                        try FileManager.default.removeItem(at: change.target)
                    }
                } catch {
                    failed = true
                }
            }
            if failed {
                throw InstallationError("Mference was left in place. Check the models folder permissions and run setup again.")
            }
            throw error
        }
    }

    private func checkIdle() throws {
        try Task.checkCancellation()
        if isRunning() { throw InstallationError("Quit Mference, then try again.") }
        guard try Self.destination(home: home, systemApplications: systemApplications, edition: edition).path == app.path
        else { throw Self.changed }
    }

    private static let changed = InstallationError("The installation changed during setup. Check the files and retry.")

    private func publish(_ staged: URL, to target: URL, previous: FileVersion?, directory: Bool = false) throws {
        guard try FileVersion.read(target, directory: directory) == previous else { throw Self.changed }
        let flags = previous == nil ? RENAME_EXCL : RENAME_SWAP
        guard renamex_np(staged.path, target.path, UInt32(flags)) == 0 else {
            throw InstallationError("Could not install \(target.lastPathComponent). Check permissions and try again.")
        }
    }

    private func stage(in folder: URL) throws -> URL {
        let url = folder.appending(path: ".mference-install-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        return url
    }

    private static func capacity(_ folder: URL) throws -> UInt64 {
        let attr = try FileManager.default.attributesOfFileSystem(forPath: folder.path)
        return (attr[.systemFreeSize] as? NSNumber)?.uint64Value ?? 0
    }

    private func checkSpace(_ folder: URL, need: UInt64, capacity: (URL) throws -> UInt64) throws {
        let required = need + (1 << 30)
        guard try capacity(folder) >= required else {
            let amount = ByteCountFormatter.string(fromByteCount: Int64(required), countStyle: .file)
            throw InstallationError("Make \(amount) available on the disk containing \(folder.lastPathComponent), then retry.")
        }
    }

    private func validateApp(_ url: URL, existing: Bool) throws {
        let problem = InstallationError(existing
            ? "The existing app could not be verified. Move it out of Applications before running setup again."
            : "The included app could not be verified. Download a fresh installer.")
        let plist = url.appending(path: "Contents/Info.plist")
        guard try FileVersion.read(url, directory: true) != nil,
              let properties = try PropertyListSerialization.propertyList(
                  from: FileVersion.data(plist, maximum: 1 << 20), format: nil) as? [String: Any],
              properties["CFBundleIdentifier"] as? String == edition.appID,
              properties["CFBundleExecutable"] as? String == "Mference",
              let number = properties["CFBundleVersion"] as? String, let build = Int(number), build > 0,
              existing || (build == manifest.build && properties["CFBundleShortVersionString"] as? String == manifest.version),
              edition == .release || properties["SUFeedURL"] == nil else { throw problem }
        guard build <= manifest.build else {
            throw InstallationError("A newer Mference is already installed. Use its matching installer.")
        }
        if !existing {
            let pins = url.appending(path: "Contents/Resources/Gemma.json")
            guard let expected = try? JSONDecoder().decode([String: Pin].self, from: FileVersion.data(pins)),
                  expected == ["model": manifest.model, "vision": manifest.vision] else {
                throw InstallationError("The app and Gemma files do not match. Open a fresh installer.")
            }
        }
        var args = ["--verify", "--deep", "--strict"]
        if edition == .release {
            args += ["-R=identifier \"\(edition.appID)\" and " + Edition.developerID]
        }
        try Self.run("/usr/bin/codesign", args + [url.path], failure: problem.message)
    }

    /// Preserve the installed app's designated requirement across upgrades
    /// and certificate renewals. Both apps must also pass the team check.
    static func verifyUpgrade(from old: URL, to incoming: URL) throws {
        var installedCode, newCode: SecStaticCode?
        var requirement: SecRequirement?
        let flags = SecCSFlags()
        guard SecStaticCodeCreateWithPath(old as CFURL, flags, &installedCode) == errSecSuccess,
              let installedCode,
              SecCodeCopyDesignatedRequirement(installedCode, flags, &requirement) == errSecSuccess,
              let requirement,
              SecStaticCodeCreateWithPath(incoming as CFURL, flags, &newCode) == errSecSuccess,
              let newCode, SecStaticCodeCheckValidity(newCode, flags, requirement) == errSecSuccess else {
            throw InstallationError("The app’s signing identity has changed. Keep your existing copy and check the download.")
        }
    }

    private static func run(_ path: String, _ args: [String], failure: String) throws {
        try Task.checkCancellation()
        let process = Process()
        process.executableURL = URL(filePath: path)
        process.arguments = args
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        try Task.checkCancellation()
        guard process.terminationStatus == 0 else { throw InstallationError(failure) }
    }

    private func verify(_ file: URL, bytes: UInt64, digest: String, copyTo target: URL? = nil,
                        recovered: Checkpoint.Recovered? = nil,
                        update: (Double) throws -> Void = { _ in }) throws -> FileVersion {
        let bad = InstallationError("Could not verify \(file.lastPathComponent). Check the file or download a new installer.")
        guard let start = try FileVersion.read(file), start.size == bytes else { throw bad }
        let source = try start.openRegularFile(file)
        defer { try? source.close() }
        var destination: FileHandle?
        if let target {
            let output = open(target.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
            guard output >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            destination = FileHandle(fileDescriptor: output, closeOnDealloc: true)
        }
        defer { try? destination?.close() }
        var hasher = SHA256()
        var count: UInt64 = 0
        while count < bytes {
            try Task.checkCancellation()
            try autoreleasepool {
                let remaining = min(8 << 20, bytes - count)
                guard let data = try source.read(upToCount: Int(remaining)), !data.isEmpty else { throw bad }
                hasher.update(data: data)
                try destination?.write(contentsOf: data)
                count += UInt64(data.count)
            }
            try update(Double(count) / Double(bytes))
        }
        try destination?.synchronize()
        guard try FileVersion.read(file) == start else { throw bad }
        guard hasher.finalize().map({ String(format: "%02x", $0) }).joined() == digest else {
            guard let recovered else { throw bad }
            // Power loss can leave a checkpoint before the first read-back.
            // Retire only its marker so the next attempt copies from the image.
            recovered.removeMarker()
            throw InstallationError("A saved copy failed verification. Choose Review Again to copy it from the disk image. If space is low, move the damaged copy to another disk first.",
                                    fileToShow: file)
        }
        return start
    }
}

private struct Item {
    let pin: Pin
    let target, receipt: URL
    let original, oldReceipt: FileVersion?
    let recovered: Checkpoint.Recovered?
    var needsCopy: Bool { original == nil && recovered == nil }

    init(pin: Pin, in models: URL) throws {
        self.pin = pin
        target = models.appending(path: pin.fileName)
        receipt = models.appending(path: ".\(pin.fileName).verified.json")
        original = try FileVersion.read(target)
        recovered = original == nil ? try Checkpoint.find(pin: pin, in: models) : nil
        oldReceipt = try FileVersion.read(receipt)
        if let oldReceipt {
            guard oldReceipt.size < 16_384,
                  let stamps = try? JSONDecoder().decode([Stamp].self, from: FileVersion.data(receipt)),
                  stamps.count == 1, stamps.first?.pin == pin.sha256 else {
                throw InstallationError("A different file uses \(receipt.lastPathComponent). Move it before installing.",
                                        fileToShow: receipt)
            }
        }
    }
}

/// A completed copy may survive power loss. A marker only lets us budget
/// the space already used. The normal read-back digest still gates publication.
private struct Checkpoint: Codable {
    let pin: Pin
    let file: FileVersion

    struct Recovered {
        let url: URL
        let marker: URL
        let markerVersion: FileVersion

        func removeMarker() {
            guard (try? FileVersion.read(marker)) == markerVersion else { return }
            _ = unlink(marker.path)
            // Never recursively remove a directory from an earlier session.
            _ = rmdir(marker.deletingLastPathComponent().path)
        }
    }

    static func record(pin: Pin, at url: URL) throws {
        guard let version = try FileVersion.read(url), version.size == pin.sizeBytes else {
            throw InstallationError("The staged file changed. Run setup again.")
        }
        let checkpoint = Checkpoint(pin: pin, file: version)
        try JSONEncoder().encode(checkpoint).write(to: url.appendingPathExtension("json"), options: .withoutOverwriting)
    }

    static func find(pin: Pin, in models: URL) throws -> Recovered? {
        let prefix = ".mference-install-"
        let names = try FileManager.default.contentsOfDirectory(atPath: models.path)
        for name in names where name.hasPrefix(prefix) && UUID(uuidString: String(name.dropFirst(prefix.count))) != nil {
            try Task.checkCancellation()
            let folder = models.appending(path: name)
            let url = folder.appending(path: pin.fileName + ".partial")
            let marker = url.appendingPathExtension("json")
            var info = stat()
            guard lstat(folder.path, &info) == 0, info.st_uid == geteuid(),
                  info.st_mode & S_IFMT == S_IFDIR, info.st_mode & 0o777 == 0o700,
                  info.st_flags & UInt32(SF_DATALESS) == 0,
                  let markerVersion = try? FileVersion.read(marker),
                  let saved = try? JSONDecoder().decode(Checkpoint.self, from: FileVersion.data(marker)),
                  saved.pin == pin, saved.file.size == pin.sizeBytes,
                  (try? FileVersion.read(url)) == saved.file else { continue }
            return Recovered(url: url, marker: marker, markerVersion: markerVersion)
        }
        return nil
    }
}

private struct FileVersion: Equatable, Codable {
    let device: dev_t
    let inode: ino_t
    let size: UInt64
    let seconds, nanos: Int
    let modifiedSeconds, modifiedNanos: Int

    static func read(_ url: URL, directory: Bool = false) throws -> Self? {
        var info = stat()
        if lstat(url.path, &info) != 0 {
            if errno == ENOENT { return nil }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        guard info.st_flags & UInt32(SF_DATALESS) == 0 else {
            throw InstallationError("Keep \(url.lastPathComponent) downloaded on this Mac and try again.",
                                    fileToShow: url)
        }
        guard info.st_mode & S_IFMT == (directory ? S_IFDIR : S_IFREG), info.st_size >= 0 else {
            throw InstallationError("\(url.lastPathComponent) is a link or has an unexpected type. Check it before installing.")
        }
        return Self(device: info.st_dev, inode: info.st_ino, size: UInt64(info.st_size),
                    seconds: info.st_ctimespec.tv_sec, nanos: info.st_ctimespec.tv_nsec,
                    modifiedSeconds: info.st_mtimespec.tv_sec, modifiedNanos: info.st_mtimespec.tv_nsec)
    }

    /// Avoid blocking on named pipes or following a file replaced after
    /// lstat. Never request hydration from a cloud-backed file provider.
    func openRegularFile(_ url: URL) throws -> FileHandle {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
              info.st_flags & UInt32(SF_DATALESS) == 0, info.st_dev == device, info.st_ino == inode else {
            close(fd)
            throw InstallationError("The file changed. Check that it is available on this Mac and retry.")
        }
        return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }

    static func data(_ url: URL, maximum: UInt64 = 16_384) throws -> Data {
        let problem = InstallationError("Could not read \(url.lastPathComponent). Check the file and try again.")
        guard let start = try read(url), start.size > 0, start.size <= maximum else { throw problem }
        let file = try start.openRegularFile(url)
        defer { try? file.close() }
        let count = Int(start.size)
        var bytes = Data(capacity: count)
        while bytes.count < count {
            try Task.checkCancellation()
            guard let part = try file.read(upToCount: count - bytes.count), !part.isEmpty else { throw problem }
            bytes.append(part)
        }
        guard try read(url) == start else { throw problem }
        return bytes
    }

    func matchesIdentity(of other: Self) -> Bool {
        device == other.device && inode == other.inode && size == other.size &&
            modifiedSeconds == other.modifiedSeconds && modifiedNanos == other.modifiedNanos
    }
}

// Keep this compatible with DownloadManager.FileStamp, including ctime AFTER
// publishing the file. The main app may invalidate this at any time.
private struct Stamp: Codable {
    let pin: String
    let device: dev_t
    let inode: ino_t
    let seconds, nanos: Int

    init(pin: String, file: FileVersion) {
        self.pin = pin
        device = file.device
        inode = file.inode
        seconds = file.seconds
        nanos = file.nanos
    }
}
