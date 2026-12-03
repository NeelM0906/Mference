import Foundation

/// Whether a model download or native install is moving bytes right now,
/// read without awaiting: an update's relaunch waits while one is
/// (App/docs/UPDATES.md section 2). Paused and failed transfers do not
/// count; they resume after the relaunch.
@MainActor
public final class ModelTransferActivity {
    private var active: [Int: Bool] = [:]
    private var watchers: [Task<Void, Never>] = []

    public init() {}

    public var isActive: Bool { active.values.contains(true) }

    /// Follows one manager's states (`DownloadManager.updates()`,
    /// `NativeInstallManager.updates()`).
    public func watch(_ updates: @escaping @Sendable () async -> AsyncStream<[AppModel: DownloadState]>) {
        let index = watchers.count
        watchers.append(Task { [weak self] in
            for await states in await updates() {
                guard let self else { return }
                self.active[index] = states.values.contains(where: \.isTransferring)
            }
        })
    }

    /// Stops following (tests).
    public func stop() {
        for watcher in watchers { watcher.cancel() }
    }
}

extension DownloadState {
    /// Bytes are arriving or being checked.
    var isTransferring: Bool {
        switch self {
        case .downloading, .verifying: true
        case .notStarted, .paused, .installed, .failed: false
        }
    }
}
