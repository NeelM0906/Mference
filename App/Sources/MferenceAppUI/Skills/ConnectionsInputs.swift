import Foundation
import Observation

// What the Connections screen shows, apart from where it comes from: the app
// fills it from `ConnectionLibrary` (`LiveConnectionsPage`), previews from
// `PreviewConnectionsPage`.

/// One service in the list.
public struct ConnectionRow: Sendable, Hashable, Identifiable {
    public var id: UUID
    public var title: String
    public var detail: String
    public var needsSignIn: Bool
    /// Tools that went off because the service changed them.
    public var changed: Int

    public init(id: UUID, title: String, detail: String, needsSignIn: Bool = false, changed: Int = 0) {
        self.id = id
        self.title = title
        self.detail = detail
        self.needsSignIn = needsSignIn
        self.changed = changed
    }
}

/// Everything about one service the person decides on.
public struct ConnectionCard: Sendable, Hashable {
    public enum Account: Sendable, Hashable {
        /// It never asked for a sign-in.
        case none
        case signedIn, needsSignIn
    }

    public struct Tool: Sendable, Hashable, Identifiable {
        public enum State: Sendable, Hashable {
            /// Asks before every call.
            case ask
            /// The person decided that it only reads.
            case allow
            case off
            /// Off because the service changed it.
            case changed
            case unavailable
        }

        public var id: String
        public var title: String
        public var detail: String
        public var state: State
        /// Whether the person can say that it only reads.
        public var mayAllow: Bool
        /// What the person reads before they turn it on.
        public var review: Review
        /// Which version of the tool this is, so that only what was read is
        /// turned on.
        public var version: String

        public init(id: String, title: String, detail: String, state: State, mayAllow: Bool = true,
                    review: Review = Review(says: ""), version: String = "") {
            self.id = id
            self.title = title
            self.detail = detail
            self.state = state
            self.mayAllow = mayAllow
            self.review = review
            self.version = version
        }

        public var isOn: Bool { state == .ask || state == .allow }
    }

    /// The service's own words about a tool, cleaned as the model reads them.
    public struct Review: Sendable, Hashable {
        public var says: String
        /// A line for each thing it accepts.
        public var accepts: [String]
        /// The same when it was last on, for a tool that changed.
        public var saidBefore: String?
        public var acceptedBefore: [String]?
        /// Why it cannot be turned on now.
        public var staysOff: String?

        public init(says: String, accepts: [String] = [], saidBefore: String? = nil, acceptedBefore: [String]? = nil,
                    staysOff: String? = nil) {
            self.says = says
            self.accepts = accepts
            self.saidBefore = saidBefore
            self.acceptedBefore = acceptedBefore
            self.staysOff = staysOff
        }
    }

    public var title: String
    public var host: String
    public var account: Account
    /// Why it cannot be used now.
    public var problem: String?
    public var isWorking: Bool
    public var tools: [Tool]

    public init(title: String, host: String, account: Account = .none, problem: String? = nil, isWorking: Bool = false,
                tools: [Tool] = []) {
        self.title = title
        self.host = host
        self.account = account
        self.problem = problem
        self.isWorking = isWorking
        self.tools = tools
    }
}

/// The Connections screen's state.
public protocol ConnectionsPage: AnyObject, Observable {
    var rows: [ConnectionRow] { get }
    /// Something the person has to know, such as a choice that was not saved.
    var problem: String? { get }
    func card(for id: ConnectionRow.ID) -> ConnectionCard?
    /// Asks one service again.
    func refresh(_ id: ConnectionRow.ID) async
    func add(name: String, address: String) async -> Result<ConnectionRow.ID, ConnectionAddError>
    func remove(_ id: ConnectionRow.ID) async
    /// Opens the service's page in the browser.
    func signIn(_ id: ConnectionRow.ID) async
    func signOut(_ id: ConnectionRow.ID) async
    /// Turns on `tool` as it is shown. False when it changed meanwhile.
    func turnOn(_ tool: ConnectionCard.Tool, of id: ConnectionRow.ID) -> Bool
    func turnOff(_ tool: ConnectionCard.Tool.ID, of id: ConnectionRow.ID)
    func setAllowed(_ allowed: Bool, for tool: ConnectionCard.Tool.ID, of id: ConnectionRow.ID)
}

public struct ConnectionAddError: Error, Hashable, Sendable {
    public var reason: String
    public init(_ reason: String) { self.reason = reason }
}
