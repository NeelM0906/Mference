import Foundation

/// A native model the app installs with Mference's own installer (MiniCPM5 2B
/// and 1B, Maple, Inkling 2 Mini): the installer streams the
/// pinned Hugging Face checkpoint into a `.gturbo` folder. The pins, sizes
/// and the transform live in the installer (`NativeInstallSource.product`
/// reads them from it); the app adds only where the folder goes.
public struct NativeInstallSource: Sendable, Hashable {
    public let model: AppModel
    /// The installer's model name (`MferenceRepack --model <name>`), which is
    /// also the install folder's label.
    public let installerName: String
    /// About what the installer reads from Hugging Face.
    public let downloadBytes: UInt64
    /// What the finished install takes on disk.
    public let installedBytes: UInt64

    public init(model: AppModel, installerName: String, downloadBytes: UInt64, installedBytes: UInt64) {
        self.model = model
        self.installerName = installerName
        self.downloadBytes = downloadBytes
        self.installedBytes = installedBytes
    }

    /// `maple.gturbo`, the name `MferenceRepack` installs use.
    public var directoryName: String { installerName + ".gturbo" }

    /// Where the app puts native installs: `~/llm-models`, a folder the
    /// engine's discovery already scans.
    public static var defaultDestination: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "llm-models", directoryHint: .isDirectory)
    }
}

/// The person's go-ahead for one native install, made only from the
/// confirmation dialog that names the model and its sizes.
public struct NativeInstallApproval: Sendable, Hashable {
    public let source: NativeInstallSource
    public let approvedAt: Date

    public init(confirming source: NativeInstallSource, at date: Date = .now) {
        self.source = source
        self.approvedAt = date
    }
}

/// What a running install reports.
public enum NativeInstallEvent: Sendable, Equatable {
    /// Reading the checkpoint's metadata, planning, checking the disk.
    case preparing
    /// Source bytes copied so far, including those an earlier run saved.
    case copying(completedBytes: UInt64, totalBytes: UInt64)
    /// Hashing the written files and recording the install receipt.
    case verifying
}

/// What an interrupted install left: the source bytes it finished.
public struct SavedNativeInstall: Sendable, Hashable {
    public let completedBytes: UInt64
    public let totalBytes: UInt64

    public init(completedBytes: UInt64, totalBytes: UInt64) {
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
    }
}

public enum NativeInstallError: Error, Sendable, Hashable {
    /// Only one half of a save exists. An approved fresh install can
    /// preserve the orphan and start in a clean staging location.
    case interrupted
    /// The installer stopped; the message is for the person.
    case failed(String)
}

/// The installer, behind a seam so tests never reach the network or write a
/// model. `RepackNativeInstaller` is the app's.
public protocol NativeInstalling: Sendable {
    /// What an interrupted install of `source` in `destination` saved; nil
    /// when nothing is saved. Throws when the saved state is unusable.
    func savedInstall(_ source: NativeInstallSource, in destination: URL) throws -> SavedNativeInstall?
    /// Installs `source` into `destination/<directoryName>`, continuing what
    /// was saved when `resume` is true. Throws `CancellationError` when the
    /// task is cancelled; completed ranges stay saved for a later resume.
    func install(_ source: NativeInstallSource, in destination: URL, resume: Bool,
                 progress: @escaping @Sendable (NativeInstallEvent) -> Void) async throws
    /// Removes what an interrupted install saved.
    func discardSaved(_ source: NativeInstallSource, in destination: URL) throws
    /// Whether a complete save (one an install can resume) is on disk,
    /// without the installer's lock or parsing: safe to call from the main
    /// actor while an install runs. No default: an implementation must not
    /// fall back to `savedInstall`, which may take the lock.
    func hasResumableSave(_ source: NativeInstallSource, in destination: URL) -> Bool
}

/// An installer that never installs: previews and tests that build
/// `AppServices.preview`. Every install fails with `message`.
public struct UnavailableNativeInstaller: NativeInstalling {
    public let message: String

    public init(message: String = "Installs are off in this preview.") {
        self.message = message
    }

    public func savedInstall(_ source: NativeInstallSource, in destination: URL) throws -> SavedNativeInstall? { nil }

    public func install(_ source: NativeInstallSource, in destination: URL, resume: Bool,
                        progress: @escaping @Sendable (NativeInstallEvent) -> Void) async throws {
        throw NativeInstallError.failed(message)
    }

    public func discardSaved(_ source: NativeInstallSource, in destination: URL) throws {}

    public func hasResumableSave(_ source: NativeInstallSource, in destination: URL) -> Bool { false }
}

/// Installs the native product models into `~/llm-models` (the counterpart
/// of `DownloadManager` for the GGUF models), with the same rules:
///
/// - **Approval first.** `install` takes a `NativeInstallApproval` the UI
///   makes from the confirmation dialog; nothing starts without one. Offline
///   mode and the memory gate (Inkling 2 Mini from 32 GB) refuse before the
///   installer runs.
/// - **Resumable.** Pausing cancels the install; the installer keeps every
///   verified range, and a later `install` (also after a relaunch) continues.
/// - **Bounded memory and allowed hosts** come from the installer and the
///   host guard `RepackNativeInstaller` gives it.
public actor NativeInstallManager {
    public nonisolated let destination: URL
    private let sources: [AppModel: NativeInstallSource]
    private let installer: any NativeInstalling
    private let policy: DownloadManager.Policy
    private let availableBytes: @Sendable (URL) -> UInt64?
    private let onInstalled: @Sendable (AppModel) async -> Void
    private let progressInterval: Duration

    private var states: [AppModel: DownloadState] = [:]
    private var active: [AppModel: Task<URL, Error>] = [:]
    private var lastProgress: [AppModel: ContinuousClock.Instant] = [:]
    private var subscribers: [UUID: AsyncStream<[AppModel: DownloadState]>.Continuation] = [:]
    /// How many `install` calls joined one already running (tests wait on it).
    private(set) var joinedInstalls = 0

    public init(destination: URL = NativeInstallSource.defaultDestination,
                sources: [AppModel: NativeInstallSource],
                installer: any NativeInstalling,
                policy: DownloadManager.Policy = DownloadManager.Policy(),
                availableBytes: @escaping @Sendable (URL) -> UInt64? = DownloadManager.availableCapacity,
                progressInterval: Duration = .milliseconds(250),
                onInstalled: @escaping @Sendable (AppModel) async -> Void = { _ in }) {
        self.destination = destination
        self.sources = sources
        self.installer = installer
        self.policy = policy
        self.availableBytes = availableBytes
        self.progressInterval = progressInterval
        self.onInstalled = onInstalled
    }

    public nonisolated func source(for model: AppModel) -> NativeInstallSource? { sources[model] }

    /// Whether an interrupted install of `model` left something to resume.
    /// Two file checks, without the installer's lock: never races a running
    /// install or this actor's own reads.
    public nonisolated func hasSavedInstall(_ model: AppModel) -> Bool {
        guard let source = sources[model] else { return false }
        return installer.hasResumableSave(source, in: destination)
    }

    // MARK: State

    /// The state, including what an earlier session saved. A finished
    /// install is the engine's to report, so it is not checked here.
    public func state(of model: AppModel) -> DownloadState {
        if let state = states[model] { return state }
        guard let source = sources[model] else { return .notStarted }
        return savedState(source)
    }

    private func savedState(_ source: NativeInstallSource) -> DownloadState {
        do {
            guard let saved = try installer.savedInstall(source, in: destination) else { return .notStarted }
            return .paused(receivedBytes: saved.completedBytes, totalBytes: saved.totalBytes)
        } catch {
            return .failed(Self.message(error))
        }
    }

    /// Every installable model's state; yields the current states first.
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

    /// Installs (or continues) the approved model and returns its folder.
    /// Throws `CancellationError` when paused or discarded, and a
    /// `DownloadError` or `NativeInstallError` otherwise. A second call while
    /// one runs joins it: the install is reserved before the first
    /// suspension, so two installers never write one folder.
    @discardableResult
    public func install(_ approval: NativeInstallApproval) async throws -> URL {
        let model = approval.source.model
        guard let source = sources[model] else { throw DownloadError.noSource(model) }
        guard approval.source == source else { throw DownloadError.approvalMismatch }
        if let running = active[model] {
            joinedInstalls += 1
            return try await running.value
        }

        let task = Task { try await self.checkPolicyAndRun(source) }
        active[model] = task
        defer { active[model] = nil }
        do {
            let url = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                task.cancel()
            }
            // The engine sees the install before the row says installed.
            await onInstalled(model)
            setState(.installed(url), for: model)
            return url
        } catch is CancellationError {
            if case .failed = states[model] {} else {
                states[model] = nil
                setState(savedState(source), for: model)
            }
            throw CancellationError()
        } catch {
            setState(.failed(Self.message(error)), for: model)
            throw error
        }
    }

    private func checkPolicyAndRun(_ source: NativeInstallSource) async throws -> URL {
        if await policy.isOffline() { throw DownloadError.offline }
        if let reason = policy.memoryFit.notOfferedReason(source.model) { throw DownloadError.notOffered(reason) }
        return try await run(source)
    }

    /// Stops the install and keeps what it saved.
    public func pause(_ model: AppModel) {
        active[model]?.cancel()
    }

    /// Pauses every running install: offline mode was turned on.
    public func pauseAll() {
        for task in active.values { task.cancel() }
    }

    /// Stops the install and removes what it saved.
    public func discard(_ model: AppModel) async {
        if let task = active[model] {
            task.cancel()
            _ = try? await task.value
        }
        guard let source = sources[model] else { return }
        states[model] = nil
        do {
            try installer.discardSaved(source, in: destination)
            setState(savedState(source), for: model)
        } catch {
            setState(.failed(Self.message(error)), for: model)
        }
    }

    // MARK: Install

    private func run(_ source: NativeInstallSource) async throws -> URL {
        let saved: SavedNativeInstall?
        do {
            saved = try installer.savedInstall(source, in: destination)
        } catch NativeInstallError.interrupted {
            saved = nil
        }
        // A fresh install needs its whole size free; a resumed one has
        // written part of it, and the installer checks the rest itself.
        if saved == nil {
            let needed = source.installedBytes + DownloadManager.diskMarginBytes
            if let available = availableBytes(destination), available < needed {
                throw DownloadError.insufficientDisk(neededBytes: needed, availableBytes: available)
            }
        }
        let model = source.model
        setState(.downloading(receivedBytes: saved?.completedBytes ?? 0,
                              totalBytes: saved?.totalBytes ?? source.downloadBytes), for: model)
        lastProgress[model] = nil
        try Task.checkCancellation()
        try await installer.install(source, in: destination, resume: saved != nil) { event in
            Task { await self.report(event, for: model) }
        }
        return destination.appending(path: source.directoryName, directoryHint: .isDirectory)
    }

    /// Progress from the installer's workers. Copy progress is throttled to
    /// `progressInterval`; a finished copy and phase changes always show.
    /// Reports that arrive after the install ended are dropped.
    private func report(_ event: NativeInstallEvent, for model: AppModel) {
        guard active[model] != nil else { return }
        switch event {
        case .preparing:
            return
        case .copying(let completed, let total):
            guard case .downloading = states[model] else { return }
            let now = ContinuousClock.now
            if completed < total, let last = lastProgress[model], now - last < progressInterval { return }
            lastProgress[model] = now
            setState(.downloading(receivedBytes: completed, totalBytes: total), for: model)
        case .verifying:
            setState(.verifying, for: model)
        }
    }

    static func message(_ error: Error) -> String {
        switch error {
        case let error as DownloadError: error.userMessage
        case NativeInstallError.interrupted:
            "The install was interrupted. Retry will keep the incomplete files in a separate folder and start over."
        case NativeInstallError.failed(let message): message
        default: String(describing: error)
        }
    }
}
