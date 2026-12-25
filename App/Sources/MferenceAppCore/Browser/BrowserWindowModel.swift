import AppKit
import Observation

/// What the browser window shows of an errand, and what the person can do
/// about it. The agent's session implements it; the window only shows it and
/// passes the person's presses on. It never reads or acts on the page.
@MainActor
public protocol BrowserWindowModel: AnyObject, Observable {
    /// The open page, once there is one.
    var pageView: NSView? { get }
    /// The site's real name in plain letters: "xn--pypal-4ve.com" for a name
    /// that only looks like another.
    var site: String? { get }
    /// The rest of the address, without what follows a "?".
    var path: String { get }
    var isSecure: Bool { get }
    var canGoBack: Bool { get }
    /// "Booking a table for two", and "Friday, January 8 at 7 PM".
    var title: String { get }
    var detail: String? { get }
    /// Oldest first.
    var steps: [BrowserStep] { get }
    /// The numbers of the controls on screen, while Mference uses the page.
    var marks: [BrowserMark] { get }
    var phase: BrowserPhase { get }

    /// Only while the person has the page.
    func goBack()
    func takeOver()
    func handBack()
    /// Ends the errand at once. Closing the window does the same.
    func stop()
}

/// Whose turn it is.
public enum BrowserPhase: Sendable, Hashable {
    case working
    /// Something waits for the person's answer; Mference still has the page.
    case asking
    /// Between Take over and Hand back. Mference sees nothing of the page.
    case personHasPage
    /// The errand is over. The page stays open for the person.
    case finished, stopped

    public var isRunning: Bool { self == .working || self == .asking || self == .personHasPage }
    /// The person's clicks and keys go to the page.
    public var isPersonsPage: Bool { self != .working && self != .asking }
}

/// One line of what Mference did, in words for the person.
public struct BrowserStep: Sendable, Hashable, Identifiable {
    public enum State: Sendable, Hashable { case done, now, waiting, failed }

    public let id: Int
    public var text: String
    public var state: State

    public init(id: Int, text: String, state: State) {
        self.id = id
        self.text = text
        self.state = state
    }
}

/// The number of a control, drawn over the page where the control is.
public struct BrowserMark: Sendable, Hashable, Identifiable {
    public let number: Int
    /// The control's top left corner, from the page view's.
    public var corner: CGPoint
    /// The one Mference asks about or uses now.
    public var isCurrent: Bool
    public var id: Int { number }

    public init(number: Int, corner: CGPoint, isCurrent: Bool = false) {
        self.number = number
        self.corner = corner
        self.isCurrent = isCurrent
    }
}
