import Foundation
import Sparkle

/// Sparkle 2's updater behind `UpdaterDriving`: the only file in the app
/// that imports Sparkle (App/CONTRACTS.md). Sparkle's standard windows show
/// a found update, its download and "up to date"; `UpdateService` decides
/// whether a check may run, which channels count, and when to relaunch.
///
/// Sparkle starts only in a signed release: an `.app` whose Info.plist has
/// `SUFeedURL` (bundle.sh keeps it only under `--developer-id`) and
/// `SUPublicEDKey`. Elsewhere `start()` throws `UpdaterUnavailable` and
/// Sparkle is never created.
@MainActor
public final class SparkleUpdaterDriver: NSObject, UpdaterDriving, SPUUpdaterDelegate {
    public weak var events: (any UpdaterEvents)?
    private let bundle: Bundle
    private var updater: SPUUpdater?
    private var userDriver: SPUStandardUserDriver?
    private var wantsAutomaticChecks = false
    private var wantsAutomaticDownloads = false

    public init(bundle: Bundle = .main) {
        self.bundle = bundle
    }

    /// Whether `bundle` is a release that can update itself.
    static func canUpdate(_ bundle: Bundle) -> Bool {
        guard bundle.bundleURL.pathExtension == "app" else { return false }
        return ["SUFeedURL", "SUPublicEDKey"].allSatisfy { key in
            !((bundle.object(forInfoDictionaryKey: key) as? String) ?? "").isEmpty
        }
    }

    public func start() throws {
        guard updater == nil else { return }
        guard Self.canUpdate(bundle) else { throw UpdaterUnavailable.notASignedRelease }
        let userDriver = SPUStandardUserDriver(hostBundle: bundle, delegate: nil)
        let updater = SPUUpdater(hostBundle: bundle, applicationBundle: bundle, userDriver: userDriver, delegate: self)
        updater.sendsSystemProfile = false
        updater.automaticallyChecksForUpdates = wantsAutomaticChecks
        updater.automaticallyDownloadsUpdates = wantsAutomaticDownloads
        try updater.start()
        self.userDriver = userDriver
        self.updater = updater
    }

    public var automaticallyChecksForUpdates: Bool {
        get { updater?.automaticallyChecksForUpdates ?? wantsAutomaticChecks }
        set {
            wantsAutomaticChecks = newValue
            updater?.automaticallyChecksForUpdates = newValue
        }
    }

    public var automaticallyDownloadsUpdates: Bool {
        get { updater?.automaticallyDownloadsUpdates ?? wantsAutomaticDownloads }
        set {
            wantsAutomaticDownloads = newValue
            updater?.automaticallyDownloadsUpdates = newValue
        }
    }

    public var lastUpdateCheckDate: Date? { updater?.lastUpdateCheckDate }

    public var canCheckForUpdates: Bool { updater?.canCheckForUpdates ?? false }

    public func checkForUpdates() {
        updater?.checkForUpdates()
    }

    // MARK: SPUUpdaterDelegate

    /// Sparkle's codes that are not failures: no update found (1001) and
    /// installation canceled by the person (4007) (`SUErrors.h`).
    static let quietErrorCodes: Set<Int> = [1001, 4007]

    public func updater(_ updater: SPUUpdater, mayPerform updateCheck: SPUUpdateCheck) throws {
        guard events?.updaterMayCheck(userInitiated: updateCheck == .updates) ?? false else {
            throw NSError(domain: "ai.mference.updates", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: UpdateService.offlineReason])
        }
    }

    public func allowedChannels(for updater: SPUUpdater) -> Set<String> {
        events?.updaterAllowedChannels() ?? []
    }

    /// The person chooses on first run and in Settings, never in Sparkle's
    /// own prompt.
    public func updaterShouldPromptForPermissionToCheck(forUpdates updater: SPUUpdater) -> Bool {
        false
    }

    public func updater(_ updater: SPUUpdater, didFindValidUpdate item: SUAppcastItem) {
        events?.updaterDidFindUpdate(version: item.displayVersionString)
    }

    public func updaterDidNotFindUpdate(_ updater: SPUUpdater, error: any Error) {
        events?.updaterDidNotFindUpdate()
    }

    public func updater(_ updater: SPUUpdater, didAbortWithError error: any Error) {
        let error = error as NSError
        guard !(error.domain == SUSparkleErrorDomain && Self.quietErrorCodes.contains(error.code)) else { return }
        events?.updaterDidFail(error.localizedDescription)
    }

    public func updater(_ updater: SPUUpdater, didFinishUpdateCycleFor updateCheck: SPUUpdateCheck,
                        error: (any Error)?) {
        events?.updaterDidFinishCycle()
    }

    public func updater(_ updater: SPUUpdater, shouldPostponeRelaunchForUpdate item: SUAppcastItem,
                        untilInvokingBlock installHandler: @escaping () -> Void) -> Bool {
        let handler = MainThreadBlock(run: installHandler)
        return events?.updaterShouldPostponeRelaunch(version: item.displayVersionString, install: { handler.run() })
            ?? false
    }

    public func updater(_ updater: SPUUpdater, willInstallUpdateOnQuit item: SUAppcastItem,
                        immediateInstallationBlock immediateInstallHandler: @escaping () -> Void) -> Bool {
        let handler = MainThreadBlock(run: immediateInstallHandler)
        return takeInstallOnQuit(version: item.displayVersionString) { handler.run() }
    }

    /// Hands an automatically downloaded update to Settings' Install Now.
    /// Sparkle's block works only when the delegate returns true
    /// (SPUUpdaterDelegate.h); either way Sparkle installs it as the app
    /// terminates.
    func takeInstallOnQuit(version: String, installNow: @escaping @MainActor () -> Void) -> Bool {
        guard let events else { return false }
        events.updaterWillInstallOnQuit(version: version, installNow: installNow)
        return true
    }
}

/// One of Sparkle's install blocks, kept until the relaunch goes on. Sparkle
/// hands it over on the main thread and it is only ever run there (from
/// `UpdateService`, a main-actor class).
private struct MainThreadBlock: @unchecked Sendable {
    let run: () -> Void
}
