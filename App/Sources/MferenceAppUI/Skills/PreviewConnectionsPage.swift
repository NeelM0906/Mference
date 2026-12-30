import Foundation
import Observation

/// The Connections board's content, for previews and snapshots.
@Observable
public final class PreviewConnectionsPage: ConnectionsPage {
    public var rows: [ConnectionRow]
    public var cards: [ConnectionRow.ID: ConnectionCard]
    public var problem: String?

    public init(rows: [ConnectionRow] = PreviewConnectionsPage.boardRows,
                cards: [ConnectionRow.ID: ConnectionCard] = PreviewConnectionsPage.boardCards) {
        self.rows = rows
        self.cards = cards
    }

    public func card(for id: ConnectionRow.ID) -> ConnectionCard? { cards[id] }
    public func refresh(_ id: ConnectionRow.ID) async {}
    public func add(name: String, address: String) async -> Result<ConnectionRow.ID, ConnectionAddError> {
        .failure(ConnectionAddError("This is not a web address."))
    }

    public func remove(_ id: ConnectionRow.ID) async { rows.removeAll { $0.id == id } }
    public func signIn(_ id: ConnectionRow.ID) async { cards[id]?.account = .signedIn }
    public func signOut(_ id: ConnectionRow.ID) async { cards[id]?.account = .needsSignIn }
    public func turnOn(_ tool: ConnectionCard.Tool, of id: ConnectionRow.ID) -> Bool { set(.ask, tool.id, id) }
    public func turnOff(_ tool: ConnectionCard.Tool.ID, of id: ConnectionRow.ID) { _ = set(.off, tool, id) }
    public func setAllowed(_ allowed: Bool, for tool: ConnectionCard.Tool.ID, of id: ConnectionRow.ID) {
        _ = set(allowed ? .allow : .ask, tool, id)
    }

    private func set(_ state: ConnectionCard.Tool.State, _ tool: String, _ id: ConnectionRow.ID) -> Bool {
        guard let index = cards[id]?.tools.firstIndex(where: { $0.id == tool }) else { return false }
        cards[id]?.tools[index].state = state
        return true
    }

    private static let ids = (1...3).map { UUID(uuidString: "00000000-0000-0000-0000-00000000000\($0)")! }
    public static let linear = ids[0]
    public static let notion = ids[1]

    public static let boardRows = [
        ConnectionRow(id: ids[0], title: "Linear", detail: "Connected · 3 of 12 tools on", changed: 1),
        ConnectionRow(id: ids[1], title: "Notion", detail: "Sign in to finish", needsSignIn: true),
        ConnectionRow(id: ids[2], title: "Home library", detail: "On this Mac · 2 of 2 tools on"),
    ]

    public static let boardCards = [
        ids[0]: ConnectionCard(title: "Linear", host: "mcp.linear.app", account: .signedIn, tools: [
            .init(id: "search_issues", title: "Search issues",
                  detail: "Marked read-only by Linear. Only you can decide that it just reads.", state: .allow),
            .init(id: "get_issue", title: "Read an issue", detail: "Marked read-only by Linear", state: .ask),
            .init(id: "create_comment", title: "Add a comment", detail: "May send or change something. Asks each time",
                  state: .ask),
            .init(id: "create_issue", title: "Create an issue", detail: "Changed on December 22", state: .changed,
                  review: .init(says: "Creates an issue in a team and tells everyone who follows the team.",
                                accepts: ["title: text, needed", "team: text, needed", "notify: yes or no"],
                                saidBefore: "Creates an issue in a team.",
                                acceptedBefore: ["title: text, needed", "team: text, needed"])),
            .init(id: "delete_issue", title: "Delete an issue", detail: "Deletes. Always asks", state: .off,
                  mayAllow: false, review: .init(says: "Deletes an issue for good.", accepts: ["id: text, needed"])),
            .init(id: "upload", title: "Upload a file",
                  detail: "Not supported yet: Mference can't check what it accepts", state: .unavailable),
        ]),
        ids[1]: ConnectionCard(title: "Notion", host: "mcp.notion.com", account: .needsSignIn),
    ]
}
