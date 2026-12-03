import Foundation
import Observation

/// A scripted updater for tests: records what `UpdateService` asks of it and
/// lets a test play Sparkle's callbacks through `events`. Never touches the
/// network or Sparkle.
@MainActor
public final class FakeUpdaterDriver: UpdaterDriving {
    public weak var events: (any UpdaterEvents)?
    /// Thrown by `start()` when set.
    public var startError: (any Error)?
    public private(set) var startCount = 0
    public private(set) var checkCount = 0
    public var automaticallyChecksForUpdates = false
    public var automaticallyDownloadsUpdates = false
    public var lastUpdateCheckDate: Date?
    public var sessionInProgress = false

    public init(startError: (any Error)? = nil) {
        self.startError = startError
    }

    public func start() throws {
        startCount += 1
        if let startError { throw startError }
    }

    public func checkForUpdates() {
        checkCount += 1
    }
}

/// An `UpdateServicing` for previews and view tests: every value settable,
/// every action recorded.
@MainActor
@Observable
public final class FakeUpdateService: UpdateServicing {
    public var status: UpdateStatus
    public var automaticallyChecks: Bool
    public var automaticallyDownloads = false
    public var includesBetaUpdates = false
    public var lastCheck: Date?
    public var hasAnsweredAutomaticChecks = false
    public var checkBlockedReason: String?
    public var pendingInstall: PendingUpdate?
    public private(set) var checks = 0
    public private(set) var installs = 0

    public init(status: UpdateStatus = .idle, automaticallyChecks: Bool = false, lastCheck: Date? = nil,
                checkBlockedReason: String? = nil, pendingInstall: PendingUpdate? = nil) {
        self.status = status
        self.automaticallyChecks = automaticallyChecks
        self.lastCheck = lastCheck
        self.checkBlockedReason = checkBlockedReason
        self.pendingInstall = pendingInstall
    }

    public func checkNow() {
        guard checkBlockedReason == nil else { return }
        checks += 1
    }

    public func answerAutomaticChecks(_ on: Bool) {
        automaticallyChecks = on
        hasAnsweredAutomaticChecks = true
    }

    public func installNow() {
        guard pendingInstall != nil else { return }
        installs += 1
        pendingInstall = nil
    }

    public func installLater() {
        guard pendingInstall?.installsAtQuit == false else { return }
        pendingInstall?.noticeDismissed = true
    }
}
