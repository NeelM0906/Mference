import Foundation
import Observation

/// What `UpdateService` drives: Sparkle's updater in the app
/// (`SparkleUpdaterDriver`), `FakeUpdaterDriver` in tests, and
/// `UnavailableUpdaterDriver` where nothing updates (previews, hand-built
/// services).
@MainActor
public protocol UpdaterDriving: AnyObject {
    /// Receives the updater's callbacks; set by `UpdateService` before `start()`.
    var events: (any UpdaterEvents)? { get set }
    /// Starts the updater. Throws `UpdaterUnavailable` when this copy cannot
    /// update itself.
    func start() throws
    var automaticallyChecksForUpdates: Bool { get set }
    var automaticallyDownloadsUpdates: Bool { get set }
    var lastUpdateCheckDate: Date? { get }
    /// True while a session is open (an update in Sparkle's window, a
    /// relaunch waiting): a check then only brings that window forward, and
    /// no cycle ends.
    var sessionInProgress: Bool { get }
    /// A check the person asked for: the updater shows what it finds.
    func checkForUpdates()
}

/// The updater's callbacks (Sparkle's delegate, translated), on the main actor.
@MainActor
public protocol UpdaterEvents: AnyObject {
    /// Whether a check may run now; false refuses it.
    func updaterMayCheck(userInitiated: Bool) -> Bool
    /// The appcast channels offered besides the default one.
    func updaterAllowedChannels() -> Set<String>
    func updaterDidFindUpdate(version: String)
    func updaterDidNotFindUpdate()
    func updaterDidFail(_ message: String)
    func updaterDidFinishCycle()
    /// Return true to postpone the relaunch; `install` goes on with it.
    func updaterShouldPostponeRelaunch(version: String, install: @escaping @MainActor () -> Void) -> Bool
    /// An automatically downloaded update installs as the app terminates
    /// (Sparkle does it).
    func updaterWillInstallOnQuit(version: String)
}

/// This copy does not update itself; `reason` is shown in Settings.
public struct UpdaterUnavailable: Error, Sendable, Equatable {
    public let reason: String

    public init(reason: String) { self.reason = reason }

    /// A build from source (bundle.sh keeps the feed only in Developer ID
    /// builds), a bare executable, or a missing key.
    public static let notASignedRelease = UpdaterUnavailable(
        reason: "This copy was built from source, so it doesn't update itself. The download from the Mference website does.")
}

/// Never starts: every copy built without an updater.
@MainActor
public final class UnavailableUpdaterDriver: UpdaterDriving {
    public weak var events: (any UpdaterEvents)?
    private let reason: UpdaterUnavailable
    public var automaticallyChecksForUpdates = false
    public var automaticallyDownloadsUpdates = false
    public var lastUpdateCheckDate: Date? { nil }
    public var sessionInProgress: Bool { false }

    public init(_ reason: UpdaterUnavailable = .notASignedRelease) { self.reason = reason }

    public func start() throws { throw reason }
    public func checkForUpdates() {}
}

/// The app's update service (App/docs/UPDATES.md section 2): the person's
/// choices in `AppSettings`, offline mode, channels, and the relaunch that
/// waits for an answer, a recording or a model download. Built once by
/// `AppServices`; views see it as `UpdateServicing`.
@MainActor
@Observable
public final class UpdateService: UpdateServicing, UpdaterEvents {
    public private(set) var status: UpdateStatus = .idle
    public private(set) var lastCheck: Date?
    public private(set) var pendingInstall: PendingUpdate?

    @ObservationIgnored private let driver: any UpdaterDriving
    @ObservationIgnored private let settings: AppSettings
    @ObservationIgnored private var activitySources: [@MainActor () -> [UpdateHold]]
    @ObservationIgnored private let pollInterval: Duration?
    @ObservationIgnored private var install: (@MainActor () -> Void)?
    @ObservationIgnored private var poll: Task<Void, Never>?
    @ObservationIgnored private var started = false
    /// The app is quitting: nothing relaunches from here on.
    @ObservationIgnored private var quitting = false

    /// `activity` says what is running now; a pending relaunch re-asks every
    /// `pollInterval` (nil: only `recheckPendingInstall()` re-asks).
    public init(driver: any UpdaterDriving, settings: AppSettings,
                activity: @escaping @MainActor () -> [UpdateHold] = { [] },
                pollInterval: Duration? = .seconds(2)) {
        self.driver = driver
        self.settings = settings
        activitySources = [activity]
        self.pollInterval = pollInterval
    }

    /// Starts the updater once with the person's choices. Nothing is
    /// checked unless automatic checks are on and offline mode is off.
    public func start() {
        guard !started else { return }
        started = true
        driver.events = self
        driver.automaticallyChecksForUpdates = settings.automaticUpdateChecks
        driver.automaticallyDownloadsUpdates = settings.automaticUpdateDownloads
        do {
            try driver.start()
            lastCheck = driver.lastUpdateCheckDate
            status = .idle
        } catch let unavailable as UpdaterUnavailable {
            status = .unavailable(unavailable.reason)
        } catch {
            status = .unavailable("Updates could not start: \(error.localizedDescription)")
        }
    }

    private var isAvailable: Bool {
        if case .unavailable = status { return false }
        return started
    }

    // MARK: Choices

    public var automaticallyChecks: Bool {
        get { settings.automaticUpdateChecks }
        set {
            settings.automaticUpdateChecks = newValue
            settings.hasAnsweredUpdateChecks = true
            driver.automaticallyChecksForUpdates = newValue
        }
    }

    public var automaticallyDownloads: Bool {
        get { settings.automaticUpdateDownloads }
        set {
            settings.automaticUpdateDownloads = newValue
            driver.automaticallyDownloadsUpdates = newValue
        }
    }

    public var includesBetaUpdates: Bool {
        get { settings.betaUpdates }
        set { settings.betaUpdates = newValue }
    }

    public var hasAnsweredAutomaticChecks: Bool { settings.hasAnsweredUpdateChecks }

    public func answerAutomaticChecks(_ on: Bool) {
        automaticallyChecks = on
    }

    // MARK: Checking

    public static let offlineReason = "Update checks are off while offline mode is on."

    public var checkBlockedReason: String? {
        if case .unavailable(let reason) = status { return reason }
        if settings.offlineMode { return Self.offlineReason }
        return nil
    }

    public func checkNow() {
        guard isAvailable, checkBlockedReason == nil, !quitting else { return }
        // With a session open, Sparkle only brings its window forward and
        // no cycle ends, so the status would stay "checking".
        if !driver.sessionInProgress { status = .checking }
        driver.checkForUpdates()
    }

    // MARK: Installing

    public func installNow() {
        guard let pending = pendingInstall else { return }
        if pending.installsAtQuit {
            // Sparkle shows the downloaded update, ready to install, in its
            // window; it keeps installing at quit otherwise.
            driver.checkForUpdates()
        } else {
            proceed()
        }
    }

    /// Adds work the composition root cannot see, such as a chat answer
    /// running a tool between generations (`AppRuntime` adds the chat).
    public func addActivity(_ source: @escaping @MainActor () -> [UpdateHold]) {
        activitySources.append(source)
    }

    /// Every source's holds, each once, in order.
    private func activity() -> [UpdateHold] {
        var holds: [UpdateHold] = []
        for hold in activitySources.flatMap({ $0() }) where !holds.contains(hold) {
            holds.append(hold)
        }
        return holds
    }

    /// Hides the notice; the relaunch still waits for the work and goes on
    /// when it ends.
    public func installLater() {
        guard var pending = pendingInstall, !pending.installsAtQuit else { return }
        pending.noticeDismissed = true
        pendingInstall = pending
    }

    /// The first quit step: a waiting relaunch is dropped, so work stopping
    /// for the quit never looks like work ending and the app never relaunches
    /// mid-quit. Sparkle may still install a ready update as the app
    /// terminates (SPUUserDriver.h), without relaunching it.
    public func shutdown() {
        quitting = true
        stopPolling()
        install = nil
        pendingInstall = nil
    }

    /// Drops a relaunch waiting on a finished session. A download waiting
    /// for the quit stays: Sparkle installs it as the app terminates.
    private func dropWaitingRelaunch() {
        guard pendingInstall?.installsAtQuit != true else { return }
        stopPolling()
        install = nil
        pendingInstall = nil
    }

    /// Sparkle's own window can change its settings (the "automatically
    /// download and install" checkbox writes Sparkle's defaults directly).
    /// Read back on every way out of that window, so Settings shows them and
    /// the next launch's `start()` does not undo them.
    private func adoptDriverChoices() {
        guard isAvailable else { return }
        if settings.automaticUpdateChecks != driver.automaticallyChecksForUpdates {
            settings.automaticUpdateChecks = driver.automaticallyChecksForUpdates
        }
        if settings.automaticUpdateDownloads != driver.automaticallyDownloadsUpdates {
            settings.automaticUpdateDownloads = driver.automaticallyDownloadsUpdates
        }
    }

    /// Re-asks what is running: the relaunch goes on once nothing is.
    public func recheckPendingInstall() {
        guard var pending = pendingInstall, !pending.installsAtQuit else {
            stopPolling()
            return
        }
        let holds = activity()
        if holds.isEmpty {
            proceed()
        } else if holds != pending.waitingFor {
            pending.waitingFor = holds
            pendingInstall = pending
        }
    }

    private func proceed() {
        let install = install
        self.install = nil
        pendingInstall = nil
        stopPolling()
        install?()
    }

    private func startPolling() {
        guard poll == nil, let pollInterval else { return }
        poll = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: pollInterval)
                guard !Task.isCancelled, let self else { return }
                self.recheckPendingInstall()
            }
        }
    }

    private func stopPolling() {
        poll?.cancel()
        poll = nil
    }

    // MARK: UpdaterEvents

    public func updaterMayCheck(userInitiated: Bool) -> Bool {
        !settings.offlineMode
    }

    public func updaterAllowedChannels() -> Set<String> {
        settings.betaUpdates ? ["beta"] : []
    }

    public func updaterDidFindUpdate(version: String) {
        status = .available(version: version)
    }

    public func updaterDidNotFindUpdate() {
        status = .upToDate
    }

    public func updaterDidFail(_ message: String) {
        status = .failed(message)
        dropWaitingRelaunch()
    }

    /// A cycle ends after its install or once it stops, so a waiting
    /// relaunch belongs to a finished session: it is dropped.
    public func updaterDidFinishCycle() {
        adoptDriverChoices()
        dropWaitingRelaunch()
        lastCheck = driver.lastUpdateCheckDate ?? lastCheck
        switch status {
        // An offered update the person dismissed or skipped is no longer
        // offered once the cycle ends.
        case .checking, .available: status = .idle
        default: break
        }
    }

    public func updaterShouldPostponeRelaunch(version: String, install: @escaping @MainActor () -> Void) -> Bool {
        adoptDriverChoices()
        // Quitting: held, and never run.
        guard !quitting else { return true }
        let holds = activity()
        guard !holds.isEmpty else { return false }
        self.install = install
        pendingInstall = PendingUpdate(version: version, waitingFor: holds)
        startPolling()
        return true
    }

    public func updaterWillInstallOnQuit(version: String) {
        adoptDriverChoices()
        guard !quitting else { return }
        pendingInstall = PendingUpdate(version: version, waitingFor: [], installsAtQuit: true)
    }
}
