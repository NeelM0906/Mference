import CryptoKit
import Darwin
import Foundation
import Synchronization

/// Where one model's download stands.
public enum DownloadState: Sendable, Hashable {
    case notStarted
    case downloading(receivedBytes: UInt64, totalBytes: UInt64)
    /// Stopped with the bytes so far kept; `download` continues from here.
    case paused(receivedBytes: UInt64, totalBytes: UInt64)
    /// Checking a file on disk, including an existing split member.
    case verifying
    case installed(URL)
    case failed(String)

    /// 0...1 while bytes are known.
    public var fraction: Double? {
        switch self {
        case .downloading(let received, let total), .paused(let received, let total):
            total > 0 ? min(1, Double(received) / Double(total)) : nil
        case .verifying, .installed: 1
        case .notStarted, .failed: nil
        }
    }
}

public enum DownloadError: Error, Sendable, Hashable {
    case noSource(AppModel)
    case approvalMismatch
    case offline
    case notOffered(String)
    case insufficientDisk(neededBytes: UInt64, availableBytes: UInt64)
    case hostNotAllowed(String)
    case http(Int)
    case sizeMismatch(expected: UInt64, actual: UInt64)
    case checksumMismatch
    case existingFile(String)
    case file(String)
    case network(String)

    public var userMessage: String {
        switch self {
        case .noSource(let model): "\(model.name) cannot be downloaded from the app."
        case .approvalMismatch: "The download you approved does not match this model. Try again."
        case .offline: "Offline mode is on. Turn it off in Settings to download."
        case .notOffered(let reason): reason
        case .insufficientDisk(let needed, let available):
            "Not enough free space: \(Self.gigabytes(needed)) needed, \(Self.gigabytes(available)) free."
        case .hostNotAllowed(let host): "The download was redirected to \(host), which Mference does not contact."
        case .http(let code): "The download server answered \(code). Try again later."
        case .sizeMismatch: "The downloaded file has the wrong size. It was removed; try again."
        case .checksumMismatch: "The downloaded file did not match its checksum. It was removed; try again."
        case .existingFile(let name):
            "\(name) could not be verified. It was left in place. Move it out of the models folder, then retry."
        case .file(let message): "The file could not be saved: \(message)"
        case .network(let message): "The download stopped: \(message)"
        }
    }

    static func gigabytes(_ bytes: UInt64) -> String {
        String(format: "%.1f GB", Double(bytes) / 1e9)
    }
}

/// Downloads the GGUF product models into `~/llm-models/gguf` (spec 4.4,
/// decision L4).
///
/// - **Approval first.** `download` takes a `DownloadApproval` the UI makes
///   from the confirmation dialog; nothing starts without one. Offline mode
///   and the memory gate (each model's floor) refuse before any request.
/// - **Resumable.** Bytes go to `<file>.part`; a later `download` (also
///   after a relaunch) asks for the rest with an HTTP `Range` request and
///   hashes the bytes already there first.
/// - **Verified.** Size and SHA-256 are checked before the file is moved to
///   its final name, so the engine never sees a partial or wrong file; a
///   mismatch removes it.
/// - **Split files last part first.** A split GGUF's other parts download
///   (each verified) before its main file, the part the engine lists the
///   model by, so the engine only sees the model once every part is there.
/// - **Bounded memory.** Bytes stream to disk and into the hash as they
///   arrive; existing bytes are hashed in fixed-size chunks.
/// - **Allowed hosts only.** Redirects to any host outside `allowedHosts`
///   are refused (G-A8).
public actor DownloadManager {
    public struct Policy: Sendable {
        /// Offline mode on: no download may start.
        public var isOffline: @Sendable () async -> Bool
        public var memoryFit: MemoryFit

        public init(isOffline: @escaping @Sendable () async -> Bool = { false },
                    memoryFit: MemoryFit = MemoryFit()) {
            self.isOffline = isOffline
            self.memoryFit = memoryFit
        }
    }

    public nonisolated let destination: URL
    private let sources: [AppModel: DownloadSource]
    private let allowedHosts: [String]
    private let policy: Policy
    private let sessionConfiguration: URLSessionConfiguration
    private let availableBytes: @Sendable (URL) -> UInt64?
    private let onInstalled: @Sendable (AppModel) async -> Void

    private var states: [AppModel: DownloadState] = [:]
    private var active: [AppModel: (source: DownloadSource, task: Task<URL, Error>)] = [:]
    private var checked: [URL: FileStamp] = [:]
    private var subscribers: [UUID: AsyncStream<[AppModel: DownloadState]>.Continuation] = [:]

    /// Bytes read per step when hashing what is already on disk.
    static let hashChunkBytes = 8 << 20
    /// Kept free beyond the download itself.
    static let diskMarginBytes: UInt64 = 1 << 30

    public init(destination: URL = DownloadSource.defaultDestination,
                sources: [AppModel: DownloadSource] = DownloadSource.product,
                allowedHosts: [String] = DownloadSource.allowedHosts,
                policy: Policy = Policy(),
                sessionConfiguration: URLSessionConfiguration = .ephemeral,
                availableBytes: @escaping @Sendable (URL) -> UInt64? = DownloadManager.availableCapacity,
                onInstalled: @escaping @Sendable (AppModel) async -> Void = { _ in }) {
        self.destination = destination
        self.sources = sources
        self.allowedHosts = allowedHosts
        self.policy = policy
        self.sessionConfiguration = sessionConfiguration
        self.availableBytes = availableBytes
        self.onInstalled = onInstalled
    }

    /// What a new download fetches.
    public nonisolated func source(for model: AppModel) -> DownloadSource? { sources[model] }

    /// The files `model` uses in `destination`, or would download there.
    nonisolated func selectedSource(for model: AppModel) -> DownloadSource? {
        sources[model].map { Self.selected($0, in: destination) }
    }

    /// llama.cpp probes the numbered shard whenever present. Verify it
    /// even beside a good compact file. A paused transfer resumes with
    /// the original approval when neither table has been installed.
    static func selected(_ source: DownloadSource, in directory: URL) -> DownloadSource {
        guard let earlier = source.earlier else { return source }
        func isPresent(_ source: DownloadSource) -> Bool {
            source.parts.contains { LocalModelFile.isPresent(directory.appending(path: $0.localFileName)) }
        }
        if isPresent(earlier) { return earlier }
        if isPresent(source) { return source }
        let isPaused = pinnedFiles(earlier, in: directory).dropFirst().contains { file in
            SplitStage.candidates(file).contains { stage in
                stage.owned.map { $0.size > 0 && $0.size <= file.size } ?? false
            }
        }
        return isPaused ? earlier : source
    }

    // MARK: State

    /// The state, including a partial file left by an earlier session.
    public func state(of model: AppModel) -> DownloadState {
        if let state = states[model] {
            switch state {
            case .installed: break
            case .paused where sources[model]?.parts.isEmpty == false: break
            default: return state
            }
        }
        guard let source = selectedSource(for: model) else { return .notStarted }
        let files = pinnedFiles(source)
        let existing = files.filter { LocalModelFile.isPresent($0.destination) }
        for file in existing where (try? file.stamp()) == nil {
            return .failed(DownloadError.existingFile(file.destination.lastPathComponent).userMessage)
        }
        if existing.count == files.count {
            if isVerified(source) { return .installed(finalURL(source)) }
            // A local pair awaiting its first check has not failed a transfer.
            if source.model == .swiftQwen4, !source.parts.isEmpty { return .notStarted }
            return .failed("The existing files need verification. Choose Retry to check them without replacing them.")
        }
        let partial = partialBytes(source)
        return partial > 0 ? .paused(receivedBytes: partial, totalBytes: source.totalBytes) : .notStarted
    }

    /// Every downloadable model's state; yields the current states first.
    public func updates() -> AsyncStream<[AppModel: DownloadState]> {
        let (stream, continuation) = AsyncStream<[AppModel: DownloadState]>.makeStream(
            bufferingPolicy: .bufferingNewest(1))
        let id = UUID()
        subscribers[id] = continuation
        continuation.yield(allStates())
        continuation.onTermination = { [weak self] _ in
            Task { await self?.removeSubscriber(id) }
        }
        return stream
    }

    private func removeSubscriber(_ id: UUID) { subscribers[id] = nil }

    private func allStates() -> [AppModel: DownloadState] {
        Dictionary(uniqueKeysWithValues: sources.keys.map { ($0, state(of: $0)) })
    }

    private func setState(_ state: DownloadState, for model: AppModel) {
        guard states[model] != state else { return }
        states[model] = state
        let snapshot = allStates()
        for continuation in subscribers.values { continuation.yield(snapshot) }
    }

    // MARK: Control

    /// Downloads (or continues) the approved model and returns the installed
    /// file. Throws `CancellationError` when paused or discarded, and a
    /// `DownloadError` otherwise. A second call while one runs joins it: the
    /// running download is reserved before the first suspension, so two
    /// transfers never write one partial file.
    @discardableResult
    public func download(_ approval: DownloadApproval) async throws -> URL {
        try await download(approval, quotedBytes: nil)
    }

    @discardableResult
    func download(_ approval: DownloadApproval, quotedBytes: UInt64?, resuming: Bool = false) async throws -> URL {
        let model = approval.source.model
        guard let known = sources[model] else { throw DownloadError.noSource(model) }
        let source = approval.source
        guard source == known || source == known.earlier else { throw DownloadError.approvalMismatch }
        if let running = active[model] {
            guard running.source == source else { throw DownloadError.approvalMismatch }
            return try await running.task.value
        }

        let task = Task { try await self.checkPolicyAndRun(source, quotedBytes: quotedBytes, resuming: resuming) }
        active[model] = (source, task)
        defer { active[model] = nil }
        do {
            let url = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                task.cancel()
            }
            // The engine sees the file before the row says installed.
            await onInstalled(model)
            setState(.installed(url), for: model)
            return url
        } catch is CancellationError {
            if case .failed = states[model] {} else {
                let received = partialBytes(source)
                setState(received > 0 ? .paused(receivedBytes: received, totalBytes: source.totalBytes)
                                      : .notStarted, for: model)
            }
            throw CancellationError()
        } catch {
            let downloadError = error as? DownloadError ?? .network(String(describing: error))
            setState(.failed(downloadError.userMessage), for: model)
            throw downloadError
        }
    }

    private func checkPolicyAndRun(_ source: DownloadSource, quotedBytes: UInt64?, resuming: Bool) async throws -> URL {
        // Checking files that are all here already needs no network.
        let needsNetwork = !pinnedFiles(source).allSatisfy { FileManager.default.fileExists(atPath: $0.destination.path) }
        if needsNetwork, await policy.isOffline() { throw DownloadError.offline }
        if let reason = policy.memoryFit.notOfferedReason(source.model) { throw DownloadError.notOffered(reason) }
        if !source.parts.isEmpty {
            // The files here changed since the approval: ask again rather
            // than fetch other ones.
            guard selectedSource(for: source.model) == source else { throw DownloadError.approvalMismatch }
            if resuming, !splitProgress(source).resumable { throw DownloadError.approvalMismatch }
            return try await runSplit(source, quotedBytes: quotedBytes)
        }
        return try await run(source)
    }

    /// Stops the download and keeps the bytes so far.
    public func pause(_ model: AppModel) {
        active[model]?.task.cancel()
    }

    /// Pauses every running download, keeping the bytes so far: offline
    /// mode was turned on. Each shows as paused and continues from where it
    /// stopped once the person starts it again.
    public func pauseAll() {
        for running in active.values { running.task.cancel() }
    }

    /// Stops the download and removes the partial file. Until the main file
    /// is in place, also remove companions this same transfer published.
    public func discard(_ model: AppModel) async {
        if let task = active[model]?.task {
            task.cancel()
            _ = try? await task.value
        }
        guard let source = sources[model] else { return }
        if source.parts.isEmpty {
            try? FileManager.default.removeItem(at: partURL(source))
            try? FileManager.default.removeItem(at: partSourceURL(source))
        } else {
            discardSplit(source)
        }
        states[model] = nil
        setState(state(of: model), for: model)
    }

    /// Deletes an installed file (an image-understanding add-on the person
    /// removed), then tells `onInstalled` so the engine's catalog drops it.
    /// A running download of it is discarded first. `file` is the file the
    /// engine actually paired, when known (it may carry the repository's name
    /// rather than the download's); it must be in `destination`, since the
    /// app never deletes a file it does not keep.
    public func remove(_ model: AppModel, file paired: URL? = nil) async throws {
        await discard(model)
        guard let source = selectedSource(for: model) else { throw DownloadError.noSource(model) }
        if let paired, !isInDestination(paired) {
            throw DownloadError.file("\(paired.lastPathComponent) is outside the Mference models folder")
        }
        let file = paired ?? finalURL(source)
        if !source.parts.isEmpty {
            guard file == finalURL(source), isVerified(source) else {
                throw DownloadError.existingFile(file.lastPathComponent)
            }
        }
        // The main file first, so the engine never lists a model whose other
        // parts are already gone.
        for file in [file] + source.parts.map({ pinnedFile($0).destination })
        where FileManager.default.fileExists(atPath: file.path) {
            do {
                try FileManager.default.removeItem(at: file)
            } catch {
                throw DownloadError.file(error.localizedDescription)
            }
        }
        states[model] = nil
        if file == finalURL(source) {
            let receipt = VerificationReceipt(Self.receiptURL(source, in: destination))
            receipt.remove(for: pinnedFiles(source).map(\.sha256))
        }
        await onInstalled(model)
        setState(state(of: model), for: model)
    }

    /// Whether `file` sits directly in the folder downloads go to.
    public nonisolated func isInDestination(_ file: URL) -> Bool {
        file.standardizedFileURL.resolvingSymlinksInPath().deletingLastPathComponent().path
            == destination.standardizedFileURL.resolvingSymlinksInPath().path
    }

    // MARK: Download

    private func finalURL(_ source: DownloadSource) -> URL {
        destination.appending(path: source.localFileName)
    }

    private func partURL(_ source: DownloadSource) -> URL {
        destination.appending(path: source.localFileName + ".part")
    }

    /// Names the source the partial file belongs to (its SHA-256), so bytes
    /// of another revision are never resumed.
    private func partSourceURL(_ source: DownloadSource) -> URL {
        destination.appending(path: source.localFileName + ".part.sha256")
    }

    private func partBelongs(to source: DownloadSource) -> Bool {
        let recorded = try? String(contentsOf: partSourceURL(source), encoding: .utf8)
        return recorded?.trimmingCharacters(in: .whitespacesAndNewlines) == source.sha256
    }

    /// A split file's other part as a pinned file in `destination`.
    private func pinnedFile(_ part: DownloadSource.Part) -> PinnedFile {
        PinnedFile(url: part.url, destination: destination.appending(path: part.localFileName),
                   size: part.sizeBytes, sha256: part.sha256)
    }

    private static func pinnedFiles(_ source: DownloadSource, in directory: URL) -> [PinnedFile] {
        [PinnedFile(url: source.url, destination: directory.appending(path: source.localFileName),
                    size: source.sizeBytes, sha256: source.sha256)]
            + source.parts.map { part in
                PinnedFile(url: part.url, destination: directory.appending(path: part.localFileName),
                           size: part.sizeBytes, sha256: part.sha256)
            }
    }

    private func pinnedFiles(_ source: DownloadSource) -> [PinnedFile] {
        Self.pinnedFiles(source, in: destination)
    }

    /// The main file and every known part, in use or not.
    private static func knownFiles(_ source: DownloadSource, in directory: URL) -> [PinnedFile] {
        pinnedFiles(source, in: directory)
            + (source.earlier.map { Array(pinnedFiles($0, in: directory).dropFirst()) } ?? [])
    }

    private static func receiptURL(_ source: DownloadSource, in directory: URL) -> URL {
        directory.appending(path: "." + source.localFileName + ".verified.json")
    }

    /// The offline installer and downloads leave a verification receipt.
    /// For unreceipted imports and files in other libraries, verify content
    /// on the background discovery worker before exposing the model.
    static func discoveryProblem(_ source: DownloadSource, at url: URL,
                                 in directory: URL = DownloadSource.defaultDestination,
                                 cache: DiscoveryCache? = nil) -> String? {
        let actual = url.deletingLastPathComponent()
        let chosen = selected(source, in: actual)
        let files = pinnedFiles(chosen, in: actual)
        guard url.lastPathComponent == source.localFileName,
              let stamps = try? files.map({ try $0.stamp() }) else {
            return "The installed files are incomplete. Check them in Settings > Models."
        }
        let managed = actual.standardizedFileURL.path == directory.standardizedFileURL.path
        let receipt = managed ? VerificationReceipt(receiptURL(source, in: actual)) : nil
        if receipt?.recorded == stamps || cache?.matches(url, stamps) == true { return nil }
        guard (try? files.map({ try $0.verifyBytes() })) == stamps,
              (try? files.map({ try $0.stamp() })) == stamps,
              selected(source, in: actual) == chosen else {
            return "The installed files changed. Choose Retry in Settings > Models to verify them."
        }
        cache?.record(url, stamps)
        receipt?.save(stamps, source: source)
        return nil
    }

    /// Status updates never read gigabytes of model data. An approved retry
    /// always checks the bytes, regardless of the discovery receipt.
    private func isVerified(_ source: DownloadSource) -> Bool {
        let files = pinnedFiles(source)
        guard let stamps = try? files.map({ try $0.stamp() }) else { return false }
        if zip(files, stamps).allSatisfy({ checked[$0.0.destination] == $0.1 }) { return true }
        let receipt = VerificationReceipt(Self.receiptURL(source, in: destination))
        guard receipt.recorded == stamps else { return false }
        for (file, stamp) in zip(files, stamps) { checked[file.destination] = stamp }
        return true
    }

    private func recordVerified(_ source: DownloadSource, receipt: VerificationReceipt) throws {
        let stamps = try pinnedFiles(source).map { file in
            let current = try file.stamp()
            guard checked[file.destination] == current else {
                throw DownloadError.existingFile(file.destination.lastPathComponent)
            }
            return current
        }
        receipt.save(stamps, source: sources[source.model])
    }

    /// A tagged partial belongs to this pin. Never adopt or remove a different
    /// file just because it occupies the usual staging name.
    struct SplitStage: Hashable, Sendable {
        let body: URL
        let pin: String
        var tag: URL { body.appendingPathExtension("sha256") }

        static func candidates(_ file: PinnedFile) -> [Self] {
            let alternate = file.destination.appendingPathExtension(file.sha256 + ".part")
            return [file.partURL, alternate].map { Self(body: $0, pin: file.sha256) }
        }

        private func vacant(_ url: URL) -> Bool { !LocalModelFile.isPresent(url) }

        var available: Bool { vacant(body) && vacant(tag) }

        // Older versions wrote just the pin. Bind new tags to the staging
        // inode as well, so an atomic replacement does not inherit ownership.
        private func identity(_ file: LocalModelFile) -> Data {
            Data("\(pin) \(file.device) \(file.inode)".utf8)
        }

        var owned: LocalModelFile? {
            guard let marker = LocalModelFile(tag), marker.size > 0, marker.size <= 256,
                  marker.owner == geteuid(), marker.links == 1,
                  let file = LocalModelFile(body), file.owner == geteuid(), file.links == 1,
                  let handle = try? marker.openForReading(tag) else { return nil }
            defer { try? handle.close() }
            guard let data = try? handle.read(upToCount: Int(marker.size)),
                  data.count == Int(marker.size), data == identity(file) || data == Data(pin.utf8),
                  LocalModelFile(tag) == marker else { return nil }
            return file
        }

        func prepare() throws -> LocalModelFile {
            if available {
                try Data().write(to: body, options: .withoutOverwriting)
                guard let file = LocalModelFile(body) else { throw DownloadError.file(body.lastPathComponent) }
                do {
                    try identity(file).write(to: tag, options: .withoutOverwriting)
                } catch {
                    if LocalModelFile(body) == file { _ = unlink(body.path) }
                    throw error
                }
            }
            guard let file = owned else { throw DownloadError.existingFile(body.lastPathComponent) }
            return file
        }

        func clearTagIfMovedOrRejected(_ original: LocalModelFile?) {
            guard let original, vacant(body), LocalModelFile(tag) == original else { return }
            _ = unlink(tag.path)
        }

        func discard() {
            guard let marker = LocalModelFile(tag), let file = owned, LocalModelFile(body) == file,
                  unlink(body.path) == 0, LocalModelFile(tag) == marker else { return }
            _ = unlink(tag.path)
        }
    }

    /// Bind an unfinished download's published companion to the main pin
    /// and its own file identity. A verification cache entry is not ownership.
    private func pending(_ file: PinnedFile, _ source: DownloadSource) -> VerificationReceipt {
        Self.pending(file, source, in: destination)
    }

    private static func pending(_ file: PinnedFile, _ source: DownloadSource, in destination: URL) -> VerificationReceipt {
        VerificationReceipt(destination.appending(path: ".\(file.destination.lastPathComponent).\(source.sha256).pending"))
    }

    /// An explicit import can reuse identical bytes without replacing the
    /// inode. Retire the unfinished-download claim before returning success.
    static func adoptImportedCompanion(_ url: URL, from source: DownloadSource, in directory: URL) throws {
        guard let file = knownFiles(source, in: directory).dropFirst().first(where: { $0.destination == url }),
              let stamp = try? file.stamp() else { return }
        let claim = pending(file, source, in: directory)
        guard claim.recorded == [stamp] else { return }
        claim.remove(for: [file.sha256])
        guard pending(file, source, in: directory).recorded != [stamp], (try? file.stamp()) == stamp else {
            throw ModelImportError.file("The saved download changed. Check the local files before trying again.")
        }
    }

    func hasSplitTransfer(_ model: AppModel) -> Bool {
        guard let source = selectedSource(for: model), !source.parts.isEmpty else { return false }
        return splitProgress(source).resumable
    }

    func refreshAfterSplitImport(_ model: AppModel) {
        guard active[model] == nil, sources[model]?.parts.isEmpty == false else { return }
        states[model] = nil
        setState(state(of: model), for: model)
    }

    private func discardSplit(_ source: DownloadSource) {
        let unfinished = !FileManager.default.fileExists(atPath: finalURL(source).path)
        for file in Self.knownFiles(source, in: destination) {
            for stage in SplitStage.candidates(file) { stage.discard() }
            guard file.destination != finalURL(source) else { continue }
            let marker = pending(file, source)
            if unfinished, let stamp = try? file.stamp(), marker.recorded == [stamp],
               (try? file.stamp()) == stamp, unlink(file.destination.path) == 0 {
                checked[file.destination] = nil
            }
            marker.remove(for: [file.sha256])
        }
    }

    /// Count a local file for planning only. Run verifies all existing
    /// files before fetching a missing one, even when the estimate is zero.
    private func splitProgress(_ source: DownloadSource) -> (present: UInt64, resumable: Bool) {
        var present: UInt64 = 0
        var resumable = false
        for file in pinnedFiles(source) {
            if let stamp = try? file.stamp() {
                present += file.size
                if file.destination != finalURL(source), pending(file, source).recorded == [stamp] {
                    resumable = true
                }
            } else if let partial = SplitStage.candidates(file).compactMap({ $0.owned }).first,
                      partial.size > 0, partial.size <= file.size {
                present += partial.size
                resumable = true
            }
        }
        return (present, resumable)
    }

    func remainingSplitBytes(for model: AppModel) -> UInt64? { splitQuote(for: model)?.remaining }

    /// What an approval covers: the files, and the bytes still missing.
    func splitQuote(for model: AppModel) -> (source: DownloadSource, remaining: UInt64)? {
        guard let source = selectedSource(for: model), !source.parts.isEmpty else { return nil }
        return (source, source.totalBytes - splitProgress(source).present)
    }

    private func partialBytes(_ source: DownloadSource) -> UInt64 {
        if source.parts.isEmpty {
            return partBelongs(to: source) ? Self.fileSize(partURL(source)) : 0
        }
        let progress = splitProgress(source)
        return progress.resumable ? progress.present : 0
    }

    private func runSplit(_ source: DownloadSource, quotedBytes: UInt64?) async throws -> URL {
        let files = pinnedFiles(source)
        let receipt = VerificationReceipt(Self.receiptURL(source, in: destination))
        let manager = FileManager.default
        let model = source.model
        let total = source.totalBytes
        var missing: [(PinnedFile, SplitStage, LocalModelFile?)] = []
        var remaining: UInt64 = 0
        // Existing names win. Never replace a failed digest with a download.
        for file in files {
            try Task.checkCancellation()
            if LocalModelFile.isPresent(file.destination) {
                setState(.verifying, for: model)
                checked[file.destination] = try await file.verifyExisting()
                continue
            }
            let stages = SplitStage.candidates(file)
            guard let stage = stages.first(where: { $0.owned != nil }) ?? stages.first(where: { $0.available })
            else { throw DownloadError.existingFile(file.partURL.lastPathComponent) }
            let prior = stage.owned
            let count = prior?.size ?? 0
            guard count <= file.size else { throw DownloadError.existingFile(stage.body.lastPathComponent) }
            remaining += file.size - count
            missing.append((file, stage, prior))
        }
        if let quotedBytes, remaining > quotedBytes { throw DownloadError.approvalMismatch }
        if remaining > 0 { try checkDisk(needed: remaining + Self.diskMarginBytes) }
        try manager.createDirectory(at: destination, withIntermediateDirectories: true)
        var done = total - remaining
        // The main file is first in the manifest and must be published last.
        for (item, stage, prior) in missing.reversed() {
            var file = item
            try Task.checkCancellation()
            guard stage.owned == prior else { throw DownloadError.approvalMismatch }
            let partial = try stage.prepare()
            guard (prior == nil ? partial.size == 0 : prior == partial) else { throw DownloadError.approvalMismatch }
            let tag = LocalModelFile(stage.tag)
            defer { stage.clearTagIfMovedOrRejected(tag) }
            file.splitStage = stage
            let base = done - partial.size
            setState(.downloading(receivedBytes: base + partial.size, totalBytes: total), for: model)
            try await Self.fetchPinned(file, allowedHosts: allowedHosts, configuration: sessionConfiguration) { received in
                Task { await self.reportProgress(model: model, received: base + received, total: total) }
            }
            let stamp = try file.stamp()
            guard stamp.device == partial.device, stamp.inode == partial.inode else {
                throw DownloadError.existingFile(file.destination.lastPathComponent)
            }
            checked[file.destination] = stamp
            if file.destination != finalURL(source) { pending(file, source).save([stamp]) }
            done = base + file.size
        }
        guard selectedSource(for: model) == source else { throw DownloadError.approvalMismatch }
        try recordVerified(source, receipt: receipt)
        for file in files.dropFirst() { pending(file, source).remove(for: [file.sha256]) }
        // An imported compact table can supersede a paused older transfer.
        // Retire only our unfinished staging bytes after the new download succeeds.
        if !missing.isEmpty, let earlier = source.earlier {
            for file in pinnedFiles(earlier).dropFirst() {
                for stage in SplitStage.candidates(file) where (stage.owned?.size ?? file.size) < file.size {
                    stage.discard()
                }
            }
        }
        return finalURL(source)
    }

    private func run(_ source: DownloadSource) async throws -> URL {
        let receipt = VerificationReceipt(Self.receiptURL(source, in: destination))
        let final = finalURL(source)
        let part = partURL(source)
        let manager = FileManager.default
        let main = pinnedFiles(source)[0]
        let hasMain = manager.fileExists(atPath: final.path)
        if hasMain {
            setState(.verifying, for: source.model)
            checked[final] = try await main.verifyExisting()
            try recordVerified(source, receipt: receipt)
            return final
        }
        // A link to a drive that is away keeps its name: stop before
        // gigabytes arrive that could not be put in place.
        if (try? manager.destinationOfSymbolicLink(atPath: final.path)) != nil {
            throw DownloadError.file("\(final.lastPathComponent) is a link to a file that isn’t there. "
                + "Reconnect its drive, or move the link away and download again")
        }
        do {
            try manager.createDirectory(at: destination, withIntermediateDirectories: true)
            // Bytes left by another revision of this file start over.
            if manager.fileExists(atPath: part.path), !partBelongs(to: source) {
                try manager.removeItem(at: part)
            }
            if !manager.fileExists(atPath: part.path) {
                guard manager.createFile(atPath: part.path, contents: nil) else {
                    throw DownloadError.file("cannot create \(part.lastPathComponent)")
                }
            }
            try Data(source.sha256.utf8).write(to: partSourceURL(source), options: .atomic)
        } catch let error as DownloadError {
            throw error
        } catch {
            throw DownloadError.file(error.localizedDescription)
        }

        var existing = Self.fileSize(part)
        if existing > source.sizeBytes {
            try? manager.removeItem(at: part)
            _ = manager.createFile(atPath: part.path, contents: nil)
            existing = 0
        }
        if existing < source.sizeBytes { try checkDisk(needed: source.sizeBytes - existing + Self.diskMarginBytes) }

        setState(.downloading(receivedBytes: existing, totalBytes: source.totalBytes), for: source.model)
        // Hash what is already on disk off the actor, so pause and status
        // stay responsive while a large partial file is read back.
        let resumeLength = existing
        let hashing = Task.detached {
            var hasher = SHA256()
            try Self.hash(file: part, length: resumeLength, into: &hasher)
            return hasher
        }
        let hasher = try await withTaskCancellationHandler {
            try await hashing.value
        } onCancel: {
            hashing.cancel()
        }
        try Task.checkCancellation()

        let model = source.model
        let total = source.totalBytes
        let outcome: RangeDownload.Outcome
        if existing == source.sizeBytes {
            outcome = RangeDownload.Outcome(length: existing,
                                            sha256: hasher.finalize().map { String(format: "%02x", $0) }.joined())
        } else {
            outcome = try await RangeDownload.run(
                url: source.url, file: part, offset: existing, hasher: hasher,
                allowedHosts: allowedHosts, configuration: sessionConfiguration,
                progress: { received in
                    Task { await self.reportProgress(model: model, received: received, total: total) }
                })
        }

        setState(.verifying, for: source.model)
        guard outcome.length == source.sizeBytes else {
            try? manager.removeItem(at: part)
            throw DownloadError.sizeMismatch(expected: source.sizeBytes, actual: outcome.length)
        }
        guard outcome.sha256 == source.sha256 else {
            try? manager.removeItem(at: part)
            throw DownloadError.checksumMismatch
        }
        do {
            try manager.moveItem(at: part, to: final)
        } catch {
            throw DownloadError.file(error.localizedDescription)
        }
        try? manager.removeItem(at: partSourceURL(source))
        checked[final] = try main.stamp()
        try recordVerified(source, receipt: receipt)
        return final
    }

    private func checkDisk(needed: UInt64) throws {
        if let available = availableBytes(destination), available < needed {
            throw DownloadError.insufficientDisk(neededBytes: needed, availableBytes: available)
        }
    }

    private func reportProgress(model: AppModel, received: UInt64, total: UInt64) {
        guard case .downloading = states[model] else { return }
        setState(.downloading(receivedBytes: received, totalBytes: total), for: model)
    }

    // MARK: Files

    static func fileSize(_ url: URL) -> UInt64 {
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.uint64Value
        return size ?? 0
    }

    /// Hashes the first `length` bytes of `file` in fixed-size chunks.
    static func hash(file: URL, length: UInt64, into hasher: inout SHA256) throws {
        guard length > 0 else { return }
        do {
            guard let info = LocalModelFile(file) else { throw DownloadError.existingFile(file.lastPathComponent) }
            let handle = try info.openForReading(file)
            defer { try? handle.close() }
            var remaining = length
            while remaining > 0 {
                try Task.checkCancellation()
                let count = Int(min(UInt64(hashChunkBytes), remaining))
                guard let data = try handle.read(upToCount: count), !data.isEmpty else {
                    throw DownloadError.file("partial file is shorter than expected")
                }
                hasher.update(data: data)
                remaining -= UInt64(data.count)
            }
        } catch let error as DownloadError {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw DownloadError.file(error.localizedDescription)
        }
    }

    public static let availableCapacity: @Sendable (URL) -> UInt64? = { url in
        var probe = url
        while !FileManager.default.fileExists(atPath: probe.path), probe.pathComponents.count > 1 {
            probe = probe.deletingLastPathComponent()
        }
        let values = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage.map { UInt64(max(0, $0)) }
    }
}

/// One HTTP GET from `offset` to the end, appended to `file` and hashed as
/// it arrives, on the delegate's serial queue so memory stays bounded by
/// what URLSession buffers.
enum RangeDownload {
    struct Outcome: Sendable {
        /// Bytes in the file at the end.
        var length: UInt64
        var sha256: String
    }

    static func run(url: URL, file: URL, offset: UInt64, hasher: SHA256, allowedHosts: [String],
                    configuration: URLSessionConfiguration,
                    progress: @escaping @Sendable (UInt64) -> Void) async throws -> Outcome {
        guard DownloadSource.isAllowed(host: url.host(), allowedHosts: allowedHosts) else {
            throw DownloadError.hostNotAllowed(url.host() ?? url.absoluteString)
        }
        let handle: FileHandle
        do {
            handle = try FileHandle(forWritingTo: file)
            try handle.seek(toOffset: offset)
        } catch {
            throw DownloadError.file(error.localizedDescription)
        }
        let delegate = Delegate(handle: handle, offset: offset, hasher: hasher, allowedHosts: allowedHosts,
                                progress: progress)
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        let session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: queue)
        defer {
            session.invalidateAndCancel()
            try? handle.close()
        }
        var request = URLRequest(url: url)
        if offset > 0 { request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
        let task = session.dataTask(with: request)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                delegate.setContinuation(continuation)
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    /// Mutable state lives in `state` and is touched on the session's serial
    /// delegate queue; the lock makes that explicit for the checker.
    final class Delegate: NSObject, URLSessionDataDelegate, Sendable {
        private struct State {
            var handle: FileHandle
            var length: UInt64
            var hasher: SHA256
            var continuation: CheckedContinuation<Outcome, Error>?
            /// The outcome when the task finished before the continuation was
            /// set (a pause right at the start).
            var pending: Result<Outcome, Error>?
            var failure: (any Error)?
            var lastReported: UInt64 = 0
        }

        private let state: Mutex<State>
        private let allowedHosts: [String]
        private let progress: @Sendable (UInt64) -> Void
        /// Report at most every this many bytes.
        private let reportStride: UInt64 = 4 << 20

        init(handle: FileHandle, offset: UInt64, hasher: SHA256, allowedHosts: [String],
             progress: @escaping @Sendable (UInt64) -> Void) {
            state = Mutex(State(handle: handle, length: offset, hasher: hasher))
            self.allowedHosts = allowedHosts
            self.progress = progress
        }

        func setContinuation(_ continuation: CheckedContinuation<Outcome, Error>) {
            let pending = state.withLock { s -> Result<Outcome, Error>? in
                if let pending = s.pending {
                    s.pending = nil
                    return pending
                }
                s.continuation = continuation
                return nil
            }
            if let pending { continuation.resume(with: pending) }
        }

        /// The first byte of a 206 body, from `Content-Range: bytes a-b/n`.
        static func rangeStart(_ header: String?) -> UInt64? {
            guard let header, header.lowercased().hasPrefix("bytes "),
                  let dash = header.firstIndex(of: "-") else { return nil }
            return UInt64(header[header.index(header.startIndex, offsetBy: 6)..<dash])
        }

        private func fail(_ error: any Error) {
            state.withLock { if $0.failure == nil { $0.failure = error } }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            let host = request.url?.host()
            if DownloadSource.isAllowed(host: host, allowedHosts: allowedHosts) {
                completionHandler(request)
            } else {
                fail(DownloadError.hostNotAllowed(host ?? "an unknown host"))
                completionHandler(nil)
                task.cancel()
            }
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                        completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
            let http = response as? HTTPURLResponse
            let code = http?.statusCode ?? 0
            let contentRange = http?.value(forHTTPHeaderField: "Content-Range")
            let location = http?.value(forHTTPHeaderField: "Location").flatMap { URL(string: $0) }
            let allowedHosts = self.allowedHosts
            let disposition: URLSession.ResponseDisposition = state.withLock { s in
                switch code {
                case 300..<400:
                    // A redirect that reached us unfollowed is never content;
                    // one pointing outside the allowed hosts is refused as such.
                    if let location, !DownloadSource.isAllowed(host: location.host(), allowedHosts: allowedHosts) {
                        s.failure = DownloadError.hostNotAllowed(location.host() ?? location.absoluteString)
                    } else {
                        s.failure = DownloadError.http(code)
                    }
                    return .cancel
                case 206:
                    // The body must continue exactly where the file ends.
                    guard Self.rangeStart(contentRange) == s.length else {
                        s.failure = DownloadError.network("the server sent a different part of the file")
                        return .cancel
                    }
                    return .allow
                case 200:
                    // The server ignored the range: start the file over.
                    do {
                        try s.handle.truncate(atOffset: 0)
                        s.length = 0
                        s.hasher = SHA256()
                        return .allow
                    } catch {
                        s.failure = DownloadError.file(error.localizedDescription)
                        return .cancel
                    }
                case 416:
                    // Nothing left to send: the file is already complete.
                    return .cancel
                default:
                    s.failure = DownloadError.http(code)
                    return .cancel
                }
            }
            if code == 416 { state.withLock { $0.failure = RangeComplete() } }
            completionHandler(disposition)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            let report: UInt64? = state.withLock { s in
                guard s.failure == nil else { return nil }
                do {
                    try s.handle.write(contentsOf: data)
                } catch {
                    s.failure = DownloadError.file(error.localizedDescription)
                    dataTask.cancel()
                    return nil
                }
                s.hasher.update(data: data)
                s.length += UInt64(data.count)
                guard s.length - s.lastReported >= reportStride else { return nil }
                s.lastReported = s.length
                return s.length
            }
            if let report { progress(report) }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
            let (continuation, result) = state.withLock { s -> (CheckedContinuation<Outcome, Error>?, Result<Outcome, Error>) in
                defer { s.continuation = nil }
                let finished: Result<Outcome, Error>
                if s.failure is RangeComplete || (s.failure == nil && error == nil) {
                    do {
                        try s.handle.synchronize()
                        let digest = s.hasher.finalize().map { String(format: "%02x", $0) }.joined()
                        finished = .success(Outcome(length: s.length, sha256: digest))
                    } catch {
                        finished = .failure(DownloadError.file(error.localizedDescription))
                    }
                } else if let failure = s.failure {
                    finished = .failure(failure)
                } else if let urlError = error as? URLError, urlError.code == .cancelled {
                    finished = .failure(CancellationError())
                } else {
                    finished = .failure(DownloadError.network(error?.localizedDescription ?? "unknown error"))
                }
                if s.continuation == nil { s.pending = finished }
                return (s.continuation, finished)
            }
            if case .success(let outcome) = result { progress(outcome.length) }
            continuation?.resume(with: result)
        }
    }

    /// The server answered 416: the bytes on disk are the whole file.
    struct RangeComplete: Error {}
}
