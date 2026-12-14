import Foundation
import MferenceRepackCore
@preconcurrency import Network
import Synchronization

// The only file in the app that imports `MferenceRepackCore`, the native
// model installer; everything else talks to `NativeInstallManager`.

extension NativeInstallSource {
    /// The installer's pinned source for each native product model. The
    /// names are the ones `MferenceRepack --model` takes; the sizes are the
    /// installer's own.
    static let installerSources: [AppModel: SupportedModelSource] = [
        .minicpm5: .minicpm5,
        .minicpm5_1b: .minicpm51B,
        .maple: .maple,
        .inkling2Mini: .inkling2Mini,
    ]

    /// The native models Settings > Models installs.
    public static let product: [AppModel: NativeInstallSource] = Dictionary(
        uniqueKeysWithValues: installerSources.map { model, supported in
            (model, NativeInstallSource(model: model, installerName: supported.name,
                                        downloadBytes: supported.approximateDownloadBytes,
                                        installedBytes: supported.installedBytes))
        })
}

/// `NativeInstalling` over `RemoteStreamingRepacker`, the installer
/// `MferenceRepack` runs, in this process. It streams bounded byte ranges
/// from Hugging Face, keeps a resumable checkpoint beside the install folder
/// (`<name>.gturbo.partial`, `<name>.gturbo.resume.json`), and writes the
/// verified install receipt, exactly as the command does without flags.
public struct RepackNativeInstaller: NativeInstalling {
    /// Whether this Mac has a network path now. An install that is about to
    /// start fails at once without one; once running, the installer's session
    /// waits through a short drop.
    let hasNetwork: @Sendable () async -> Bool

    public init(hasNetwork: @escaping @Sendable () async -> Bool = RepackNativeInstaller.systemHasNetwork) {
        self.hasNetwork = hasNetwork
    }

    func supported(_ source: NativeInstallSource) throws -> SupportedModelSource {
        guard let supported = NativeInstallSource.installerSources[source.model],
              supported.name == source.installerName else {
            throw NativeInstallError.failed("\(source.model.name) cannot be installed from the app.")
        }
        return supported
    }

    func outputDirectory(_ source: NativeInstallSource, in destination: URL) -> URL {
        destination.appending(path: source.directoryName, directoryHint: .isDirectory)
    }

    /// The options `MferenceRepack --model <name> --output <folder>` uses,
    /// with `--resume` when `resume`, no Hugging Face token, and a download
    /// session that refuses every host outside Hugging Face. The session keeps
    /// the installer's stall-tolerant policy, waiting through a short network
    /// drop; `install` checks for a network before it starts instead.
    func options(_ source: NativeInstallSource, in destination: URL, resume: Bool) throws
        -> RemoteStreamingRepackOptions {
        try supported(source).installOptions(
            outputDirectory: outputDirectory(source, in: destination),
            overwrite: false,
            token: nil,
            resume: resume,
            downloadSession: RemoteDownloadSession(protocolClasses: NativeInstallHostGuard.protocolClasses))
    }

    /// The system's current network path, read once (NWPathMonitor reports
    /// it as soon as it starts). Assumes a network if no answer comes within
    /// two seconds, so a slow report never blocks an install.
    public static func systemHasNetwork() async -> Bool {
        await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
            let answered = Mutex(false)
            let monitor = NWPathMonitor()
            let answer: @Sendable (Bool) -> Void = { value in
                let first = answered.withLock { done in
                    defer { done = true }
                    return !done
                }
                guard first else { return }
                monitor.cancel()
                continuation.resume(returning: value)
            }
            // `.requiresConnection` (a VPN on demand, a link not up yet) is
            // one URLSession brings up, so only `.unsatisfied` is offline.
            monitor.pathUpdateHandler = { path in answer(path.status != .unsatisfied) }
            monitor.start(queue: DispatchQueue(label: "ai.mference.install.network"))
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) { answer(true) }
        }
    }

    /// Whether an interrupted install left anything: a partial folder or a
    /// checkpoint (the names `RemoteInstallPaths` gives them). A plain file
    /// check, because the installer's own check creates the parent folder
    /// and a lock file, and reading state must not touch the disk.
    func hasSavedFiles(_ source: NativeInstallSource, in destination: URL) -> Bool {
        let output = outputDirectory(source, in: destination).path
        let files = FileManager.default
        return files.fileExists(atPath: output + ".partial") || files.fileExists(atPath: output + ".resume.json")
    }

    /// Both the partial folder and the checkpoint: the only save the
    /// installer resumes (one alone is its "corrupt" state).
    public func hasResumableSave(_ source: NativeInstallSource, in destination: URL) -> Bool {
        let output = outputDirectory(source, in: destination).path
        var isDirectory: ObjCBool = false
        let files = FileManager.default
        return files.fileExists(atPath: output + ".partial", isDirectory: &isDirectory) && isDirectory.boolValue
            && files.fileExists(atPath: output + ".resume.json")
    }

    public func savedInstall(_ source: NativeInstallSource, in destination: URL) throws -> SavedNativeInstall? {
        let supported = try supported(source)
        guard hasSavedFiles(source, in: destination) else { return nil }
        let output = outputDirectory(source, in: destination).path
        let checkpoint: RemoteInstallCheckpoint?
        do {
            checkpoint = try RemoteStreamingRepacker.inspectPersistentInstall(
                outputDirectory: output,
                repoID: supported.repoID, requestedRevision: supported.revision ?? "main")
        } catch RepackError.installStateCorrupt where (try? Self.orphan(at: output)) != nil {
            throw NativeInstallError.interrupted
        } catch {
            throw NativeInstallError.failed(Self.message(error))
        }
        guard let checkpoint else { return nil }
        let completed = checkpoint.completedRanges.reduce(UInt64(0)) { $0 + $1.sourceBytes }
        return SavedNativeInstall(completedBytes: min(completed, checkpoint.totalSourceBytes),
                                  totalBytes: checkpoint.totalSourceBytes)
    }

    /// A crash before the first checkpoint may leave just the staging
    /// directory. Never displace a complete install or a paired save, even
    /// if that save belongs to a different revision or failed validation.
    private static func orphan(at output: String) throws -> String? {
        guard try Posix.entryKind(output) == .absent else { return nil }
        let partial = output + ".partial"
        let checkpoint = output + ".resume.json"
        switch try (Posix.entryKind(partial), Posix.entryKind(checkpoint)) {
        case (.directory, .absent): return partial
        case (.absent, .regular): return checkpoint
        default: return nil
        }
    }

    /// Only an approved fresh install may move staging files. Recheck
    /// under the same lock the command-line installer uses. The extra
    /// directory keeps the backup out of top-level model discovery.
    static func preserveInterruptedSave(at output: String) throws {
        let lock = try InstallLock.acquire(outputDirectory: output)
        defer { withExtendedLifetime(lock) {} }
        let paths = lock.paths
        guard let orphan = try orphan(at: paths.finalDirectory) else { return }
        let backup = URL(fileURLWithPath: paths.parentDirectory)
            .appending(path: "Interrupted install \(UUID().uuidString)", directoryHint: .isDirectory)
        let files = FileManager.default
        try files.createDirectory(at: backup, withIntermediateDirectories: false)
        let original = URL(fileURLWithPath: orphan)
        try files.moveItem(at: original, to: backup.appending(path: original.lastPathComponent))
        try Posix.fsyncDirectory(backup.path)
        try Posix.fsyncDirectory(paths.parentDirectory)
    }

    public func install(_ source: NativeInstallSource, in destination: URL, resume: Bool,
                        progress: @escaping @Sendable (NativeInstallEvent) -> Void) async throws {
        let options = try options(source, in: destination, resume: resume)
        guard await hasNetwork() else { throw NativeInstallError.failed(Self.offlineMessage) }
        do {
            try Task.checkCancellation()
            try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
            if !resume, hasSavedFiles(source, in: destination) {
                try Self.preserveInterruptedSave(at: outputDirectory(source, in: destination).path)
            }
            _ = try await RemoteStreamingRepacker(options: options).run { event in
                if let mapped = Self.event(event) { progress(mapped) }
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // The installer surfaces a cancelled transfer as a URL error.
            if Task.isCancelled { throw CancellationError() }
            throw NativeInstallError.failed(Self.message(error))
        }
    }

    /// Removes whatever was saved, also a state the installer cannot
    /// continue (a checkpoint without its folder, or one of another source):
    /// that is what the row's Cancel is for.
    public func discardSaved(_ source: NativeInstallSource, in destination: URL) throws {
        _ = try supported(source)
        guard hasSavedFiles(source, in: destination) else { return }
        do {
            try RemoteStreamingRepacker.discardPartial(outputDirectory: outputDirectory(source, in: destination).path)
        } catch {
            throw NativeInstallError.failed(Self.message(error))
        }
    }

    static func event(_ progress: ModelInstallProgress) -> NativeInstallEvent? {
        switch progress {
        case .downloadingMetadata, .planning, .checkingDisk, .reservingOutput:
            .preparing
        case .copyingPayload(let reused, let downloaded, let total):
            .copying(completedBytes: min(reused + downloaded, total), totalBytes: total)
        case .hashingOutput, .finalizing:
            .verifying
        }
    }

    static let offlineMessage = "This Mac is not connected to the internet. Connect, then Retry."
    static let unreachableMessage = "Hugging Face could not be reached. Check this Mac's connection, then Retry."

    /// The installer's error, in the app's words where it has them.
    static func message(_ error: Error) -> String {
        if let host = NativeInstallHostGuard.refusedHost(error) {
            return DownloadError.hostNotAllowed(host).userMessage
        }
        guard let error = error as? RepackError else {
            if let error = error as? URLError {
                switch error.code {
                case .notConnectedToInternet, .networkConnectionLost, .cannotFindHost, .cannotConnectToHost,
                     .dnsLookupFailed, .dataNotAllowed, .internationalRoamingOff:
                    // Seen mid-install: the Mac may be online and Hugging
                    // Face unreachable (DNS, a proxy, an outage).
                    return unreachableMessage
                default:
                    return DownloadError.network(error.localizedDescription).userMessage
                }
            }
            return "The install stopped: \(error.localizedDescription)"
        }
        switch error {
        case .diskSpaceInsufficient(_, let required, let available):
            return DownloadError.insufficientDisk(neededBytes: required, availableBytes: available).userMessage
        case .installBusy:
            return "Another install of this model is running (perhaps MferenceRepack in a terminal). Try again when it ends."
        case .configurationInvalid(let detail) where detail.hasPrefix("output directory already exists"):
            return "A folder with this model's name is already in ~/llm-models but the app does not list it. "
                + "Move it away or check it with MferenceRepack --verify-install, then try again."
        case .installStateCorrupt, .installStateIncompatible:
            return "A saved install of this model can't be continued. Cancel it to start over."
        case .remoteHTTPStatus(_, let status), .remoteHTTPResponse(_, let status, _):
            return DownloadError.http(status).userMessage
        case .remoteRangeStalled, .remoteBodyTruncated, .remoteRedirectRejected:
            return DownloadError.network(error.description).userMessage
        case .sourceFingerprintRejected:
            return "The model on Hugging Face no longer matches the version Mference installs. Nothing was installed."
        default:
            return "The install stopped: \(error.description)"
        }
    }
}

/// Refuses every request to a host outside Hugging Face (G-A8), redirects
/// included: URLSession asks the registered protocols about each request it
/// makes, and this one claims, then fails, the requests it refuses. Allowed
/// requests fall through to the system's own protocols.
final class NativeInstallHostGuard: URLProtocol, @unchecked Sendable {
    static let errorDomain = "ai.mference.install.host"

    /// The protocol list for an install session: this guard, then the
    /// system's defaults.
    static var protocolClasses: [AnyClass] {
        [NativeInstallHostGuard.self] + (URLSessionConfiguration.ephemeral.protocolClasses ?? [])
    }

    /// HTTPS to Hugging Face and its CDN (`DownloadSource.allowedHosts`), as
    /// for the GGUF downloads.
    static func isAllowed(_ url: URL?) -> Bool {
        url?.scheme?.lowercased() == "https"
            && DownloadSource.isAllowed(host: url?.host, allowedHosts: DownloadSource.allowedHosts)
    }

    /// The host a refused request named, when `error` is this guard's.
    static func refusedHost(_ error: Error) -> String? {
        let error = error as NSError
        guard error.domain == errorDomain else { return nil }
        return error.userInfo["host"] as? String ?? "an unknown host"
    }

    override class func canInit(with request: URLRequest) -> Bool { !isAllowed(request.url) }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let host = request.url?.host ?? request.url?.absoluteString ?? "an unknown host"
        client?.urlProtocol(self, didFailWithError: NSError(
            domain: Self.errorDomain, code: 1,
            userInfo: ["host": host, NSLocalizedDescriptionKey: "Mference does not contact \(host)."]))
    }

    override func stopLoading() {}
}
