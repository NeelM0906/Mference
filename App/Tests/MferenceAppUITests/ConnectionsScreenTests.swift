import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// The Connections screen against its board, and the words it shows for the
/// library's connections.
@MainActor
@Suite(.serialized) struct ConnectionsScreenTests {
    private static let size = CGSize(width: 1074, height: 774)

    @Test(arguments: [ColorScheme.light, .dark])
    func theBoard(scheme: ColorScheme) throws {
        func snapshot(_ view: some View, _ name: String, _ size: CGSize = Self.size) throws {
            _ = try HarnessSnapshotTests.render(view, name: name + (scheme == .dark ? "-dark" : ""), size: size,
                                                colorScheme: scheme)
        }
        let page = PreviewConnectionsPage()
        try snapshot(ConnectionsScreen(page: page), "connections")
        try snapshot(ConnectionsScreen(page: page, reviewed: "create_issue"), "connections-changed",
                     CGSize(width: 1074, height: 1060))
        try snapshot(ConnectionsScreen(page: page, selected: PreviewConnectionsPage.notion), "connections-sign-in")
        try snapshot(ConnectionsScreen(page: PreviewConnectionsPage(rows: [], cards: [:])), "connections-empty")
        let unsaved = PreviewConnectionsPage()
        unsaved.problem = "Your last change to the connections could not be saved. After a restart, Mference would have "
            + "the earlier choices again. The disk is full."
        try snapshot(ConnectionsScreen(page: unsaved), "connections-not-saved")
        try snapshot(ConnectionsScreen(page: page, reviewed: "delete_issue"), "connections-narrow",
                     CGSize(width: 734, height: 900))
    }

    private static func tool(_ name: String = "search", says: String = "Finds issues.", readOnly: Bool = false,
                             destructive: Bool = false, on: ConnectionLibrary.Access? = nil,
                             before: ConnectionTool? = nil) -> ConnectionLibrary.Tool {
        let schema = ToolJSON.object(["type": .string("object"), "properties": .object([
            "text": .object(["type": .string("string"), "description": .string("What to find")]),
            "limit": .object(["type": .string("integer")]),
            "sort": .object(["type": .string("string"), "enum": .array([.string("new"), .string("old")])]),
        ]), "required": .array([.string("text")])])
        let found = ConnectionTool(name: name, title: nil, description: says, schema: schema, isMarkedReadOnly: readOnly,
                                   isMarkedDestructive: destructive)
        var tool = ConnectionLibrary.Tool(found: found)
        if let on { (tool.approved, tool.access) = (found, on) }
        tool.changed = before.map { .init(before: $0, noticed: Date(timeIntervalSince1970: 1_766_400_000)) }
        return tool
    }

    private static func shown(_ tool: ConnectionLibrary.Tool) -> ConnectionCard.Tool {
        LiveConnectionsPage.tool(tool, of: "Linear", staysOff: nil)
    }

    @Test func eachToolSaysWhatThePersonDecidesOn() {
        let off = Self.shown(Self.tool())
        #expect(off.state == .off && !off.mayAllow && off.detail == "May send or change something. Asks each time")
        #expect(off.review.says == "Finds issues.")
        #expect(off.review.accepts == ["limit: a number", "sort: one of new, old", "text: text, needed. What to find"])
        // The service's word is a hint: it still asks.
        let marked = Self.shown(Self.tool(readOnly: true, on: .ask))
        #expect(marked.state == .ask && marked.detail == "Marked read-only by Linear")
        #expect(Self.shown(Self.tool(readOnly: true, on: .allow)).detail
            == "Marked read-only by Linear. Only you can decide that it just reads.")
        #expect(Self.shown(Self.tool(on: .allow)).state == .ask)
        // Marked both ways, the stricter one counts.
        let deletes = Self.shown(Self.tool(readOnly: true, destructive: true))
        #expect(deletes.detail == "Deletes. Always asks" && !deletes.mayAllow)
        let changed = Self.shown(Self.tool(says: "Finds everything.", before: Self.tool().found))
        #expect(changed.state == .changed && changed.detail.hasPrefix("Changed on December 2"))
        #expect(changed.review.saidBefore == "Finds issues." && changed.review.says == "Finds everything.")
        #expect(Self.shown(Self.tool("bad name")).state == .unavailable)
    }

    @Test func aServiceSaysHowItIsDoing() {
        var connection = ConnectionLibrary.Connection(id: UUID(), name: "Linear", address: URL(string: "https://mcp.linear.app/mcp")!,
                                                      prefix: "linear")
        connection.tools = [Self.tool(on: .ask), Self.tool("other", before: Self.tool().found)]
        let row = LiveConnectionsPage.row(connection, status: .connected)
        #expect(row.detail == "Connected · 1 of 2 tools on" && row.changed == 1 && !row.needsSignIn)
        #expect(LiveConnectionsPage.row(connection, status: .idle).detail == "1 of 2 tools on")
        #expect(LiveConnectionsPage.row(connection, status: .needsSignIn).needsSignIn)
        // It lists its tools to anyone, and wants a sign-in for a call.
        #expect(LiveConnectionsPage.row(connection, status: .connected, wantsSignIn: true).needsSignIn)
        #expect(LiveConnectionsPage.card(connection, status: .connected, wantsSignIn: true) { _ in nil }.account == .needsSignIn)
        let card = LiveConnectionsPage.card(connection, status: .failed("Offline mode is on.")) { _ in nil }
        #expect(card.host == "mcp.linear.app" && card.problem == "Offline mode is on." && card.account == .none)
        connection = .init(id: UUID(), name: "Home", address: URL(string: "http://localhost:80")!, prefix: "home")
        #expect(LiveConnectionsPage.row(connection, status: .connected).detail == "On this Mac · 0 of 0 tools on")
    }

    @Test func settingsUseTheSameLibraryAsChats() throws {
        let base = AppServices.preview()
        let file = FileManager.default.temporaryDirectory.appending(path: "connections-\(UUID()).json")
        defer { try? FileManager.default.removeItem(at: file) }
        var connection = ConnectionLibrary.Connection(id: UUID(), name: "Linear", address: URL(string: "https://mcp.linear.app/mcp")!,
                                                      prefix: "linear")
        connection.tools = [Self.tool()]
        try JSONEncoder().encode([connection]).write(to: file)
        let library = ConnectionLibrary(file: file)
        let services = AppServices(engine: base.engine, settings: base.settings, permissions: base.permissions,
                                   modelContainer: base.modelContainer, connections: library)
        let models = ScreenModels.live(services: services)
        let page = try #require(models.settings?.mcpConnections)
        let tool = try #require(page.card(for: connection.id)?.tools.first)
        #expect(page.turnOn(tool, of: connection.id))
        #expect(library.plugins.flatMap(\.tools).map(\.name) == ["linear_search"])
        #expect(library.status.isEmpty)
        services.settings.offlineMode = true
        #expect(library.isOffline())
        #expect(!services.chatPlugins.contains { $0.id.hasPrefix("connection.") })
    }

    /// Only the version on the screen can be turned on.
    @Test func thePageTurnsOnWhatWasShown() async throws {
        let file = FileManager.default.temporaryDirectory.appending(path: "connections-\(UUID()).json")
        defer { try? FileManager.default.removeItem(at: file) }
        var connection = ConnectionLibrary.Connection(id: UUID(), name: "Linear", address: URL(string: "https://mcp.linear.app/mcp")!,
                                                      prefix: "linear")
        connection.tools = [Self.tool(readOnly: true)]
        try JSONEncoder().encode([connection]).write(to: file)
        let library = ConnectionLibrary(file: file)
        library.isOffline = { true }
        let page = LiveConnectionsPage(library: library)
        let tool = try #require(page.card(for: connection.id)?.tools.first)
        var other = tool
        other.version = "another"
        #expect(!page.turnOn(other, of: connection.id) && page.card(for: connection.id)?.tools.first?.state == .off)
        #expect(page.turnOn(tool, of: connection.id) && page.card(for: connection.id)?.tools.first?.state == .ask)
        page.setAllowed(true, for: tool.id, of: connection.id)
        #expect(page.card(for: connection.id)?.tools.first?.state == .allow)
        page.turnOff(tool.id, of: connection.id)
        #expect(page.card(for: connection.id)?.tools.first?.state == .off)
        await page.refresh(connection.id)
        #expect(page.card(for: connection.id)?.problem == "Offline mode is on.")
        guard case .failure(let refused) = await page.add(name: "Other", address: "http://example.com") else {
            return #expect(Bool(false))
        }
        #expect(refused.reason.hasPrefix("The address must start with https://"))
    }
}
