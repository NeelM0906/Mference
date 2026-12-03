import Foundation
import Observation

/// Where the app's own update stands (App/docs/UPDATES.md section 2), for
/// Settings › Updates, the app menu and the "update ready" notice.
public enum UpdateStatus: Sendable, Hashable {
    /// This copy does not update itself; the reason is shown as is.
    case unavailable(String)
    case idle
    case checking
    case upToDate
    /// A newer version is offered; Sparkle's window asks what to do.
    case available(version: String)
    /// The last check or download stopped; the message is shown as is.
    case failed(String)
}

/// Work an update's relaunch waits for (spec 2, "Installing without
/// breaking work in progress").
public enum UpdateHold: String, Sendable, Hashable, CaseIterable {
    case generating, recording, installingModel

    /// "an answer", for "installs when an answer finishes".
    public var phrase: String {
        switch self {
        case .generating: "an answer"
        case .recording: "a recording"
        case .installingModel: "a model download"
        }
    }
}

/// An update downloaded and ready, whose relaunch is waiting.
public struct PendingUpdate: Sendable, Hashable {
    public var version: String
    /// What it waits for; empty once nothing runs.
    public var waitingFor: [UpdateHold]
    /// Downloaded automatically: Sparkle installs it as Mference quits.
    public var installsAtQuit: Bool
    /// The person chose Later on the notice: the relaunch still waits for
    /// the work and goes on when it ends.
    public var noticeDismissed: Bool

    public init(version: String, waitingFor: [UpdateHold], installsAtQuit: Bool = false,
                noticeDismissed: Bool = false) {
        self.version = version
        self.waitingFor = waitingFor
        self.installsAtQuit = installsAtQuit
        self.noticeDismissed = noticeDismissed
    }

    /// "Mference 0.3.1 installs when an answer and a model download finish."
    public var message: String {
        if installsAtQuit || waitingFor.isEmpty {
            return "Mference \(version) installs when you quit Mference."
        }
        let phrases = waitingFor.map(\.phrase)
        let joined = phrases.count == 1 ? phrases[0]
            : phrases.dropLast().joined(separator: ", ") + " and " + phrases[phrases.count - 1]
        return "Mference \(version) installs when \(joined) \(phrases.count == 1 ? "finishes" : "finish")."
    }
}

/// The app's update service as views see it. `UpdateService` is the one
/// implementation (over Sparkle in the app, a fake driver in tests);
/// `FakeUpdateService` serves previews and view tests. Only
/// `MferenceAppCore/Updates` talks to Sparkle.
@MainActor
public protocol UpdateServicing: AnyObject, Observable {
    var status: UpdateStatus { get }
    /// Check once a day in the background (off until the person chooses).
    var automaticallyChecks: Bool { get set }
    /// Download a found update in the background; it still installs only
    /// at quit or when the person says so (off by default).
    var automaticallyDownloads: Bool { get set }
    /// Also offer beta versions.
    var includesBetaUpdates: Bool { get set }
    /// When the last check finished, if ever.
    var lastCheck: Date? { get }
    /// The person answered the first-run question.
    var hasAnsweredAutomaticChecks: Bool { get }
    /// Why Check Now cannot run (offline mode, a copy that does not
    /// update itself); nil when it can.
    var checkBlockedReason: String? { get }
    /// A downloaded update waiting to relaunch, if any.
    var pendingInstall: PendingUpdate? { get }
    /// Checks now and shows the result in Sparkle's window.
    func checkNow()
    /// The first-run answer: turns automatic checks on or off.
    func answerAutomaticChecks(_ on: Bool)
    /// Installs the pending update now: the app quits through its normal
    /// quit steps and reopens.
    func installNow()
    /// Hides the "Update ready" notice; the relaunch still waits for the
    /// work and goes on when it ends.
    func installLater()
}

/// The plain words on what an update check sends (spec 2, "What a check
/// sends"), for the first-run card and Settings › Updates.
public enum UpdatePrivacy {
    public static let note = "A check downloads the list of versions from the Mference website on GitHub Pages; an update downloads from GitHub Releases. Like any web request, it carries the app's and Sparkle's version numbers and your preferred languages, and GitHub sees your IP address. Nothing else about you or this Mac is sent."
}
