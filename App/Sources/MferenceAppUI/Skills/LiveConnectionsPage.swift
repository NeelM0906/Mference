import Foundation
import MferenceAppCore
import Observation

/// The Connections screen over the app's `ConnectionLibrary`.
@Observable
public final class LiveConnectionsPage: ConnectionsPage {
    @ObservationIgnored let library: ConnectionLibrary

    public init(library: ConnectionLibrary) { self.library = library }

    public var rows: [ConnectionRow] {
        library.connections.map {
            Self.row($0, status: library.status[$0.id] ?? .idle, wantsSignIn: library.wantsSignIn($0.id))
        }
    }

    public var problem: String? { library.problem }

    public func card(for id: ConnectionRow.ID) -> ConnectionCard? {
        library.connection(id).map { connection in
            Self.card(connection, status: library.status[id] ?? .idle, wantsSignIn: library.wantsSignIn(id)) {
                library.reasonItStaysOff($0, of: id)
            }
        }
    }

    public func refresh(_ id: ConnectionRow.ID) async { await library.refresh(id) }

    public func add(name: String, address: String) async -> Result<ConnectionRow.ID, ConnectionAddError> {
        do {
            return .success(try await library.add(name: name, address: address))
        } catch {
            return .failure(ConnectionAddError(error.rawValue))
        }
    }

    public func remove(_ id: ConnectionRow.ID) async { await library.remove(id) }
    public func signIn(_ id: ConnectionRow.ID) async { await library.signIn(id) }
    public func signOut(_ id: ConnectionRow.ID) async { await library.signOut(id) }

    public func turnOn(_ tool: ConnectionCard.Tool, of id: ConnectionRow.ID) -> Bool {
        guard let now = library.connection(id)?.tools.first(where: { $0.id == tool.id }),
              now.found.fingerprint == tool.version else { return false }
        return library.turnOn(now, of: id)
    }

    public func turnOff(_ tool: ConnectionCard.Tool.ID, of id: ConnectionRow.ID) { library.turnOff(tool, of: id) }

    public func setAllowed(_ allowed: Bool, for tool: ConnectionCard.Tool.ID, of id: ConnectionRow.ID) {
        library.setAccess(allowed ? .allow : .ask, for: tool, of: id)
    }

    // MARK: Words

    /// `wantsSignIn`: also when the service lists its tools to anyone, and
    /// refused a call until the person signs in.
    static func row(_ connection: ConnectionLibrary.Connection, status: ConnectionLibrary.Status,
                    wantsSignIn: Bool = false) -> ConnectionRow {
        let count = "\(connection.tools.count { $0.isOn }) of \(connection.tools.count) tools on"
        let detail = switch status {
        case .needsSignIn: "Sign in to finish"
        case .working: "Connecting…"
        case .failed: "Can't be used now"
        case .connected, .idle: (connection.isOnThisMac ? "On this Mac · " : status == .connected ? "Connected · " : "") + count
        }
        return ConnectionRow(id: connection.id, title: connection.name, detail: detail,
                             needsSignIn: wantsSignIn || status == .needsSignIn,
                             changed: connection.tools.count { $0.changed != nil })
    }

    static func card(_ connection: ConnectionLibrary.Connection, status: ConnectionLibrary.Status, wantsSignIn: Bool = false,
                     staysOff: (ConnectionLibrary.Tool) -> String?) -> ConnectionCard {
        var problem: String?
        if case .failed(let reason) = status { problem = reason }
        return ConnectionCard(
            title: connection.name, host: connection.host,
            account: wantsSignIn || status == .needsSignIn ? .needsSignIn : connection.isSignedIn ? .signedIn : .none,
            problem: problem, isWorking: status == .working,
            tools: connection.tools.map { tool($0, of: connection.name, staysOff: $0.isOn ? nil : staysOff($0)) })
    }

    static func tool(_ tool: ConnectionLibrary.Tool, of service: String, staysOff: String?) -> ConnectionCard.Tool {
        let found = tool.found, marked = found.mayAllow
        let state: ConnectionCard.Tool.State = if tool.isOn { tool.access == .allow && marked ? .allow : .ask }
            else if found.problem != nil { .unavailable }
            else { tool.changed == nil ? .off : .changed }
        let hint = "Marked read-only by \(service)"
        let detail = switch state {
        case .unavailable: found.problem ?? ""
        case .changed: "Changed on " + (tool.changed?.noticed ?? .now)
            .formatted(.dateTime.month(.wide).day().locale(Locale(identifier: "en_US")))
        case .allow: hint + ". Only you can decide that it just reads."
        case .ask, .off:
            found.isMarkedDestructive ? "Deletes. Always asks" : marked ? hint : "May send or change something. Asks each time"
        }
        let before = tool.changed?.before
        return ConnectionCard.Tool(
            id: tool.id, title: found.title, detail: detail, state: state, mayAllow: marked,
            review: .init(says: found.words, accepts: found.accepts, saidBefore: before?.words,
                          acceptedBefore: before?.accepts, staysOff: staysOff),
            version: found.fingerprint)
    }
}
