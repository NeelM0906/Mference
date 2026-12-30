import AppKit
import Foundation
import MCP
import Observation

/// The outside services the person connected (MCP), the tools of each, and
/// what the person decided about every tool. A tool is off until they turn it
/// on, asks each time until they say that it only reads, and goes off when
/// the service changes it.
@MainActor
@Observable
public final class ConnectionLibrary {
    public enum Access: String, Sendable, Hashable, Codable {
        /// Asks before every call.
        case ask
        /// The person decided that the tool only reads: it runs without asking.
        case allow
    }

    public struct Tool: Sendable, Hashable, Codable, Identifiable {
        /// As the service describes it now.
        public internal(set) var found: ConnectionTool
        /// As the person saw it when they turned it on; nil while it is off.
        public internal(set) var approved: ConnectionTool?
        public internal(set) var access: Access = .ask
        /// It was on, and the service changed it.
        public internal(set) var changed: Change?

        public struct Change: Sendable, Hashable, Codable {
            public let before: ConnectionTool
            public let noticed: Date
        }

        public var id: String { found.name }
        public var isOn: Bool { approved != nil }
    }

    public struct Connection: Sendable, Hashable, Codable, Identifiable {
        public let id: UUID
        public let name: String
        public let address: URL
        /// What its tools' names start with in a chat. Letters and digits.
        public let prefix: String
        public internal(set) var tools: [Tool] = []
        public internal(set) var isSignedIn = false
        /// Counts sign-ins and sign-outs: what a chat allowed for one account
        /// does not hold for another.
        var account = 0

        public var host: String { address.host() ?? address.absoluteString }
        public var isOnThisMac: Bool { ConnectionLibrary.isLoopback(address) }
    }

    public enum Status: Sendable, Hashable {
        /// Not asked since the app started.
        case idle
        case working
        case connected
        case needsSignIn
        case failed(String)
    }

    public private(set) var connections: [Connection] = []
    public private(set) var status: [Connection.ID: Status] = [:]
    /// Something the person has to know: a choice that could not be saved, or
    /// a sign-in that could not be deleted.
    public var problem: String? {
        let problems = [notSaved, leftBehind].compactMap { $0 }
        return problems.isEmpty ? nil : problems.joined(separator: " ")
    }
    private var notSaved: String?
    private var leftBehind: String?
    /// Connections that refused something until the person signs in, also
    /// when they list their tools to anyone.
    private var signInWanted: Set<Connection.ID> = []
    /// Called after anything a chat could notice changed.
    @ObservationIgnored public var onChange: @MainActor () -> Void = {}
    /// Offline mode: nothing here opens a connection while it is on.
    @ObservationIgnored public var isOffline: @MainActor () -> Bool = { false }

    @ObservationIgnored private let file: URL?
    @ObservationIgnored private let now: () -> Date
    @ObservationIgnored private let tokens: (UUID) -> any OAuthTokenStorage
    @ObservationIgnored private let transport: @Sendable (URL, any HTTPClientAuthorizer) -> any Transport
    @ObservationIgnored private let openBrowser: @Sendable (URL) async -> Bool
    @ObservationIgnored private let callLimit: Duration
    @ObservationIgnored private let openLimit: Duration
    @ObservationIgnored private var links: [Connection.ID: ConnectionLink] = [:]
    /// The sign-in the person is in the middle of. Signing out, removing the
    /// connection or starting again ends it.
    @ObservationIgnored private var signIns: [Connection.ID: SignIn] = [:]
    /// What each service last wanted a sign-in for.
    @ObservationIgnored private var challenges: [Connection.ID: HTTPAuthorizationChallenge] = [:]
    /// What is in the file.
    @ObservationIgnored private var saved: [Connection] = []

    @MainActor
    private final class SignIn {
        let browser: ConnectionBrowser
        var link: ConnectionLink?
        /// The person signed out or removed the connection meanwhile.
        var isRevoked = false

        init(_ browser: ConnectionBrowser) { self.browser = browser }

        func end() async {
            browser.stop()
            await link?.close()
        }
    }

    public convenience init(file: URL = AppStorageLocation.applicationSupport.appending(path: "Connections.json")) {
        self.init(file: file, tokens: { KeychainTokens(connection: $0) },
                  transport: { ConnectionTransport(endpoint: $0, authorizer: $1) },
                  openBrowser: { url in await MainActor.run { NSWorkspace.shared.open(url) } })
    }

    init(file: URL?, tokens: @escaping (UUID) -> any OAuthTokenStorage,
         transport: @escaping @Sendable (URL, any HTTPClientAuthorizer) -> any Transport,
         openBrowser: @escaping @Sendable (URL) async -> Bool = { _ in false },
         callLimit: Duration = ConnectionLink.callLimit, openLimit: Duration = ConnectionLink.openLimit,
         now: @escaping () -> Date = Date.init) {
        self.file = file
        self.tokens = tokens
        self.transport = transport
        self.openBrowser = openBrowser
        self.callLimit = callLimit
        self.openLimit = openLimit
        self.now = now
        connections = file.flatMap { try? Data(contentsOf: $0) }
            .flatMap { try? JSONDecoder().decode([Connection].self, from: $0) } ?? []
        saved = connections
    }

    public func connection(_ id: Connection.ID) -> Connection? { connections.first { $0.id == id } }

    // MARK: Adding and removing

    public enum AddError: String, Error, Hashable, Sendable {
        case noName = "Give the connection a name."
        case nameTaken = "There is already a connection with this name."
        case notAnAddress = "This is not a web address."
        case notSecure = "The address must start with https://. Only services on this Mac can use http://."
        case addressTaken = "This service is already connected."
    }

    /// Adds a service and asks it what it offers. Every tool starts off.
    @discardableResult
    public func add(name: String, address: String) async throws(AddError) -> Connection.ID {
        let name = ToolPresentation.line(name, limit: 40)
        guard !name.isEmpty else { throw .noName }
        let url = try Self.address(address)
        guard !connections.contains(where: { $0.address == url }) else { throw .addressTaken }
        guard !connections.contains(where: { $0.name.lowercased() == name.lowercased() }) else { throw .nameTaken }
        let connection = Connection(id: UUID(), name: name, address: url, prefix: prefix(for: name))
        connections.append(connection)
        changed()
        await refresh(connection.id)
        return connection.id
    }

    static func address(_ text: String) throws(AddError) -> URL {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: text.contains("://") ? text : "https://" + text), let host = url.host(), !host.isEmpty,
              url.user() == nil, url.password() == nil, url.query() == nil, url.fragment() == nil else { throw .notAnAddress }
        switch url.scheme?.lowercased() {
        case "https": return url
        case "http": if isLoopback(url) { return url } else { throw .notSecure }
        default: throw .notAnAddress
        }
    }

    nonisolated static func isLoopback(_ url: URL) -> Bool {
        ["localhost", "127.0.0.1", "::1", "[::1]"].contains(url.host()?.lowercased() ?? "")
    }

    /// Letters and digits only, so the first "_" of a tool's name always ends
    /// it, and never the name of one of the app's own areas.
    private func prefix(for name: String) -> String {
        let latin = name.applyingTransform(.toLatin, reverse: false)?
            .applyingTransform(.stripDiacritics, reverse: false) ?? name
        var base = String(latin.lowercased().unicodeScalars.filter { scalar in
            ("a"..."z").contains(scalar) || ("0"..."9").contains(scalar)
        }.map(Character.init).prefix(20))
        if base.first.map(\.isLetter) != true { base = "service" + base }
        let taken = Set(connections.map(\.prefix)).union(["browser", "mail", "shopping", "markets", "skills", "web", "files",
                                                          "calendar", "notes", "find", "use", "read", "create", "open"])
        guard taken.contains(base) else { return base }
        return (2...).lazy.map { base + "\($0)" }.first { !taken.contains($0) }!
    }

    /// Forgets the service, its sign-in and every choice about its tools.
    public func remove(_ id: Connection.ID) async {
        guard let connection = connection(id) else { return }
        connections.removeAll { $0.id == id }
        status[id] = nil
        challenges[id] = nil
        signInWanted.remove(id)
        let signIn = signIns.removeValue(forKey: id), link = links.removeValue(forKey: id)
        signIn?.isRevoked = true
        changed()
        await signIn?.end()
        await link?.close()
        do {
            try await tokens(id).clear(for: connection.address)
        } catch {
            leftBehind = "\(connection.name) was removed, but its sign-in is still in the Keychain. You can delete it there."
        }
    }

    // MARK: Asking the service

    private func link(_ connection: Connection) -> ConnectionLink {
        if let link = links[connection.id] { return link }
        let link = makeLink(connection)
        links[connection.id] = link
        return link
    }

    private var mayGoOut: @Sendable () async -> Bool {
        { [weak self] in await self?.isOffline() == false }
    }

    private func makeLink(_ connection: Connection, browser: ConnectionBrowser? = nil,
                          first: HTTPAuthorizationChallenge? = nil) -> ConnectionLink {
        let address = connection.address, transport = transport, id = connection.id
        let authorizer = ConnectionSignIn.authorizer(
            for: address, tokens: tokens(id), browser: browser, first: first, mayGoOut: mayGoOut,
            asked: { [weak self] challenge in await self?.wasAsked(challenge, by: id) })
        return ConnectionLink(callLimit: callLimit, openLimit: browser == nil ? openLimit : ConnectionLink.signInLimit) {
            transport(address, authorizer)
        }
    }

    private func wasAsked(_ challenge: HTTPAuthorizationChallenge, by id: Connection.ID) {
        if connection(id) != nil { challenges[id] = challenge }
    }

    /// Whether signing in would let the connection do more.
    public func wantsSignIn(_ id: Connection.ID) -> Bool { signInWanted.contains(id) || status[id] == .needsSignIn }

    /// Asks the service what it offers now. A tool that is on and is not as
    /// the person saw it goes off.
    public func refresh(_ id: Connection.ID) async { _ = await lookUp(id) }

    /// Whether the service answered, and the tools are as it says now.
    private func lookUp(_ id: Connection.ID) async -> Bool {
        guard let connection = connection(id) else { return false }
        let link = link(connection)
        // Signed out meanwhile, its answer is about a line that is gone.
        return await ask(id, over: link) { links[id] === link }
    }

    /// `counts`: whether the answer still matters when it comes. True when
    /// it came and did.
    @discardableResult
    private func ask(_ id: Connection.ID, over link: ConnectionLink, counts: () -> Bool) async -> Bool {
        guard !isOffline() else {
            status[id] = .failed("Offline mode is on.")
            return false
        }
        let before = status[id]
        status[id] = .working
        do {
            let found = try await link.tools()
            guard counts(), let index = connections.firstIndex(where: { $0.id == id }) else { return false }
            connections[index].tools = merged(connections[index].tools, with: found)
            status[id] = .connected
            changed()
            return true
        } catch {
            guard counts(), connection(id) != nil else { return false }
            // Stop in a chat: nothing is wrong with the connection.
            guard !Task.isCancelled else {
                status[id] = before == .working ? .idle : before
                return false
            }
            status[id] = ConnectionLink.isSignIn(error) ? .needsSignIn : .failed(ConnectionLink.reason(error))
            changed()
            return false
        }
    }

    private func merged(_ known: [Tool], with found: [ConnectionTool]) -> [Tool] {
        var names: Set<String> = []
        return found.filter { names.insert($0.name).inserted }.map { found in
            guard var tool = known.first(where: { $0.id == found.name }) else { return Tool(found: found) }
            tool.found = found
            if let approved = tool.approved, approved.fingerprint != found.fingerprint {
                tool.approved = nil
                tool.access = .ask
                tool.changed = Tool.Change(before: approved, noticed: now())
            }
            return tool
        }
    }

    // MARK: Signing in

    /// Opens the service's sign-in page in the browser and waits for it.
    public func signIn(_ id: Connection.ID) async {
        guard let connection = connection(id), !isOffline() else {
            if isOffline() { status[id] = .failed("Offline mode is on.") }
            return
        }
        status[id] = .working
        await signIns.removeValue(forKey: id)?.end()
        let browser: ConnectionBrowser
        do {
            browser = try await ConnectionBrowser.start(mayGoOut: mayGoOut, open: openBrowser)
        } catch {
            status[id] = .failed(ConnectionLink.reason(error))
            return
        }
        guard self.connection(id) != nil, signIns[id] == nil else { return browser.stop() }
        let signIn = SignIn(browser), first = signInWanted.contains(id) ? challenges[id] : nil
        let link = makeLink(connection, browser: browser, first: first)
        signIn.link = link
        signIns[id] = signIn
        await links.removeValue(forKey: id)?.close()
        await ask(id, over: link) { signIns[id] === signIn }
        await link.close()
        browser.stop()
        let isKept = (try? await tokens(id).load(for: connection.address)) != nil
        guard signIns[id] === signIn else {
            // The person signed out or removed it meanwhile: what this
            // sign-in brought must not stay. A newer one keeps its own.
            if signIn.isRevoked, signIns[id] == nil, self.connection(id)?.isSignedIn != true {
                try? await tokens(id).clear(for: connection.address)
            }
            return
        }
        signIns[id] = nil
        guard status[id] == .connected else { return }
        signInWanted.remove(id)
        challenges[id] = nil
        update(id) {
            $0.isSignedIn = isKept
            $0.account += 1
        }
    }

    public func signOut(_ id: Connection.ID) async {
        guard let connection = connection(id) else { return }
        let signIn = signIns.removeValue(forKey: id), link = links.removeValue(forKey: id)
        signIn?.isRevoked = true
        status[id] = .needsSignIn
        update(id) {
            $0.isSignedIn = false
            $0.account += 1
        }
        await signIn?.end()
        await link?.close()
        do {
            try await tokens(id).clear(for: connection.address)
        } catch {
            // Still signed in, then: the page must not say otherwise.
            guard self.connection(id) != nil else { return }
            status[id] = .failed(ConnectionLink.reason(error))
            update(id) { $0.isSignedIn = true }
        }
    }

    /// Looked up anew: connections come and go while something is awaited.
    private func update(_ id: Connection.ID, _ work: (inout Connection) -> Void) {
        guard let index = connections.firstIndex(where: { $0.id == id }) else { return }
        work(&connections[index])
        changed()
    }

    // MARK: Tools

    /// Why `tool` cannot be turned on; nil when it can.
    public func reasonItStaysOff(_ tool: Tool, of id: Connection.ID) -> String? {
        if let problem = tool.found.problem { return problem }
        guard let connection = connection(id) else { return "This connection was removed." }
        var others = connection
        others.tools.removeAll { $0.id == tool.id }
        let name = ConnectionTool.chatName(connection: connection.prefix, tool: tool.id)
        let definitions = Self.offered(others)
        guard !definitions.contains(where: { $0.name == name }) else {
            return "Another tool that is on has nearly the same name"
        }
        guard let own = tool.found.definition(chatName: name, connection: connection.name) else {
            return "This tool’s name is too long with the connection name included."
        }
        guard ContextBudget.tokens([], tools: definitions + [own]) <= ToolAreaList.limit else {
            return "Too many tools are on for a chat to hold. Turn one off first"
        }
        return nil
    }

    /// Turns on `tool` as the person saw it. False when it changed since, or
    /// cannot be used.
    @discardableResult
    public func turnOn(_ tool: Tool, of id: Connection.ID) -> Bool {
        guard reasonItStaysOff(tool, of: id) == nil else { return false }
        return change(tool.id, of: id) { current in
            guard current.found == tool.found else { return false }
            current.approved = tool.found
            current.access = .ask
            current.changed = nil
            return true
        }
    }

    public func turnOff(_ tool: Tool.ID, of id: Connection.ID) {
        change(tool, of: id) { current in
            current.approved = nil
            current.access = .ask
            return true
        }
    }

    /// Only the person can opt a read-only tool into running without asking.
    @discardableResult
    public func setAccess(_ access: Access, for tool: Tool.ID, of id: Connection.ID) -> Bool {
        change(tool, of: id) { current in
            guard let approved = current.approved, access == .ask || approved.mayAllow else { return false }
            current.access = access
            return true
        }
    }

    @discardableResult
    private func change(_ tool: Tool.ID, of id: Connection.ID, _ work: (inout Tool) -> Bool) -> Bool {
        guard let index = connections.firstIndex(where: { $0.id == id }),
              let place = connections[index].tools.firstIndex(where: { $0.id == tool }),
              work(&connections[index].tools[place]) else { return false }
        changed()
        return true
    }

    /// The definitions a chat gets from the connection's tools that are on.
    private static func offered(_ connection: Connection) -> [ToolDefinition] {
        connection.tools.compactMap { tool in
            tool.approved?.definition(chatName: ConnectionTool.chatName(connection: connection.prefix, tool: tool.id),
                                      connection: connection.name)
        }
    }

    // MARK: In a chat

    /// One plugin per connection with a tool on.
    public var plugins: [any ToolPlugin] {
        connections.compactMap { connection in
            let plugin = ConnectionPlugin(connection, library: self)
            return plugin.tools.isEmpty ? nil : plugin
        }
    }

    /// Whether `tool` is on and the service still describes it as the person
    /// saw it. Nil when it is; else why it cannot be called. Asks the service
    /// before every call: a card can wait for a long time.
    func reasonNotToCall(_ tool: ConnectionTool, of id: Connection.ID) async -> String? {
        let isAnswered = await lookUp(id)
        guard let connection = connection(id) else { return "The connection was removed." }
        guard let now = connection.tools.first(where: { $0.id == tool.name }) else {
            return "\(connection.name) no longer has this tool."
        }
        if now.changed != nil {
            return "\(connection.name) changed this tool, so it is off until the person looks at it on the Connections page."
        }
        guard now.approved == tool else { return "The person turned this tool off." }
        switch status[id] {
        case .needsSignIn?: return "The person has to sign in to \(connection.name) on the Connections page."
        case .failed(let reason)?: return "\(connection.name) could not be used. \(reason)"
        case .connected?, .working?, .idle?, nil:
            return isAnswered ? nil : "\(connection.name) could not be asked whether this tool is still the same."
        }
    }

    func call(_ tool: ConnectionTool, _ arguments: ToolJSON, of id: Connection.ID,
              account: Int, wasAllowed: Bool) async -> ConnectionAnswer {
        // Checking chat permissions suspended the caller after discovery.
        guard !isOffline() else { return .notSent("Offline mode is on.") }
        guard let connection = connection(id) else { return .notSent("The connection was removed.") }
        guard signIns[id] == nil, connection.account == account,
              let current = connection.tools.first(where: { $0.id == tool.name }), current.approved == tool,
              !wasAllowed || current.access == .allow else {
            return .notSent("The connection or tool permission changed.")
        }
        let link = link(connection), answer = await link.call(tool.name, arguments)
        if await link.wantsSignIn, self.connection(id) != nil, links[id] === link { signInWanted.insert(id) }
        return answer
    }

    private func changed() {
        if let file, connections != saved {
            do {
                try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
                try JSONEncoder().encode(connections).write(to: file, options: .atomic)
                saved = connections
                notSaved = nil
            } catch {
                // The old file holds what the person decided before.
                notSaved = "Your last change to the connections could not be saved. After a restart, Mference would have "
                    + "the earlier choices again. " + error.localizedDescription
            }
        }
        onChange()
    }
}
