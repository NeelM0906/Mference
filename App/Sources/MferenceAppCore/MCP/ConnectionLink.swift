import Foundation
import MCP

/// How a tool call ended.
enum ConnectionAnswer: Sendable, Hashable {
    case text(String)
    /// The service says that it did not work, in its own words.
    case refused(String)
    /// It was sent, and nobody knows whether it was done.
    case unknown(String)
    /// It was never sent, or never taken.
    case notSent(String)
}

/// The open line to one server. Opened by the first use, never by an answer
/// starting. A server can do nothing here but answer: no sampling, no
/// questions to the person, no folders, no tasks.
actor ConnectionLink {
    static let callLimit: Duration = .seconds(60)
    static let openLimit: Duration = .seconds(20)
    /// While the person signs in the line stays open: longer than
    /// `ConnectionBrowser` waits for them.
    static let signInLimit: Duration = .seconds(330)
    private static let toolLimit = 200
    private static let pageLimit = 20

    /// A connected client and the calls it is waiting for. One that failed
    /// gets no new request, and closes when its calls have ended.
    private final class Line {
        let client: Task<Client, any Error>
        var calls = 0
        var isDropped = false

        init(_ client: Task<Client, any Error>) { self.client = client }
    }

    private let makeTransport: @Sendable () -> any Transport
    private let callLimit: Duration
    private let openLimit: Duration
    private var line: Line?
    /// The person signed out or removed the connection: no new line.
    private var isClosed = false
    /// The service refused the last call until the person signs in, or signs
    /// in again for more.
    private(set) var wantsSignIn = false

    init(callLimit: Duration = ConnectionLink.callLimit, openLimit: Duration = ConnectionLink.openLimit,
         makeTransport: @escaping @Sendable () -> any Transport) {
        self.callLimit = callLimit
        self.openLimit = openLimit
        self.makeTransport = makeTransport
    }

    private func openLine() throws -> Line {
        guard !isClosed else { throw MCPError.connectionClosed }
        if let line { return line }
        let transport = makeTransport(), limit = openLimit
        let opened = Line(Task {
            var configuration = Client.Configuration()
            // One request is one message, and nothing is asked back.
            configuration.multiRoundTrip = .init(isEnabled: false)
            configuration.retryPolicy = .none
            configuration.connectTimeout = limit
            configuration.requestTimeout = RequestTimeout(limit)
            // The first question an older server does not know. A longer limit
            // is there for the person, who signs in during any of them.
            if limit > Self.openLimit { configuration.discoveryTimeout = limit }
            let client = Client(name: "Mference", version: Self.version, configuration: configuration)
            try await client.connect(transport: transport)
            return client
        })
        line = opened
        return opened
    }

    private static var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"
    }

    private func drop(_ failed: Line) async {
        if line === failed { line = nil }
        guard !failed.isDropped else { return }
        failed.isDropped = true
        if failed.calls == 0 { await Self.close(failed.client) }
    }

    private static func close(_ client: Task<Client, any Error>) async {
        client.cancel()
        if let client = try? await client.value { await client.disconnect() }
    }

    /// Ends the line with what is still running on it, for good.
    func close() async {
        isClosed = true
        guard let open = line else { return }
        line = nil
        open.isDropped = true
        await Self.close(open.client)
    }

    /// Everything the server offers now.
    func tools() async throws -> [ConnectionTool] {
        let isReused = line != nil
        do {
            return try await list()
        } catch let error where isReused && !isClosed && Self.isStale(error) {
            // The server restarted, or forgot this session.
            return try await list()
        }
    }

    private func list() async throws -> [ConnectionTool] {
        let line = try openLine(), client: Client
        do {
            client = try await line.client.value
        } catch {
            await drop(line)
            throw error
        }
        do {
            let end = ContinuousClock.now + openLimit
            var found: [ConnectionTool] = [], cursor: String?, pages = 0
            repeat {
                let page = try await client.listTools(cursor: cursor)
                // The protocol's own limit for a name.
                found += page.tools.filter { (1...128).contains($0.name.utf8.count) }.map(ConnectionTool.init)
                cursor = page.nextCursor == cursor ? nil : page.nextCursor
                pages += 1
                // A server can name a next page for ever.
                guard cursor != nil, found.count < Self.toolLimit, pages < Self.pageLimit else { break }
                // Half a list would look as if the other tools were gone.
                guard ContinuousClock.now < end else { throw URLError(.timedOut) }
            } while true
            return Array(found.prefix(Self.toolLimit))
        } catch {
            // Stop in one chat is no fault of the line others use.
            if !Task.isCancelled { await drop(line) }
            throw error
        }
    }

    /// Sends one call, once.
    func call(_ tool: String, _ arguments: ToolJSON) async -> ConnectionAnswer {
        guard let line = try? openLine() else { return .notSent("The connection was closed.") }
        line.calls += 1
        let answer = await send(tool, arguments, on: line)
        line.calls -= 1
        if line.isDropped, line.calls == 0 { await Self.close(line.client) }
        return answer
    }

    private func send(_ tool: String, _ arguments: ToolJSON, on line: Line) async -> ConnectionAnswer {
        let handle: RequestHandle<CallTool.Result>
        do {
            var fields: [String: Value] = [:]
            if case .object(let given) = arguments { fields = given.mapValues(Value.init) }
            handle = try await line.client.value.startToolCall(name: tool, arguments: fields)
        } catch {
            wantsSignIn = Self.isSignIn(error)
            await drop(line)
            return .notSent(Self.reason(error))
        }
        do {
            let result = try await handle.value(timeout: callLimit)
            wantsSignIn = false
            guard result.task == nil, result.inputRequirement == nil else {
                return .unknown("The service wanted to go on in a way Mference does not support.")
            }
            let text = Self.text(result)
            return result.isError ? .refused(text) : .text(text)
        } catch is RequestTimeoutError {
            return .unknown("There was no answer within \(callLimit.components.seconds) seconds.")
        } catch let error as MCPError {
            switch error {
            // These say that the request itself was not taken.
            case .parseError, .invalidRequest, .methodNotFound, .invalidParams:
                return .refused(error.errorDescription ?? "")
            case .transportError(let inner):
                wantsSignIn = Self.isSignIn(inner)
                await drop(line)
                return Self.wasNotTaken(inner) ? .notSent(Self.reason(error)) : .unknown(Self.reason(error))
            case .connectionClosed, .notConnected:
                await drop(line)
                return .unknown("The line to it broke.")
            // An error from further behind can come after the work was done.
            default: return .unknown("It answered with an error.")
            }
        } catch {
            wantsSignIn = Self.isSignIn(error)
            await drop(line)
            return Self.wasNotTaken(error) ? .notSent(Self.reason(error)) : .unknown(Self.reason(error))
        }
    }

    /// Whether `error` came before the service could act on a call: a line
    /// that never opened, a refused sign-in, a redirect that asks to send it
    /// elsewhere, or a status that says the request was not taken.
    private static func wasNotTaken(_ error: any Error) -> Bool {
        switch error {
        case ConnectionFailure.signIn, ConnectionFailure.signInEnded, ConnectionFailure.offline: true
        case ConnectionFailure.sentOn(_, let mayHaveActed): !mayHaveActed
        case let status as HTTPStatusError:
            status.isSessionExpired
                || [400, 401, 403, 404, 405, 406, 410, 411, 413, 414, 415, 417, 421, 426, 428, 429, 431].contains(status.statusCode)
        case let error as URLError:
            [.cannotFindHost, .dnsLookupFailed, .cannotConnectToHost, .notConnectedToInternet, .secureConnectionFailed,
             .serverCertificateUntrusted, .serverCertificateHasBadDate, .serverCertificateHasUnknownRoot].contains(error.code)
        default: false
        }
    }

    private static func isStale(_ error: any Error) -> Bool {
        switch error {
        case MCPError.transportError(let status as HTTPStatusError): status.isSessionExpired
        case MCPError.connectionClosed, MCPError.notConnected: true
        default: false
        }
    }

    // MARK: Words

    static func isSignIn(_ error: any Error) -> Bool {
        if case .transportError(let inner)? = error as? MCPError { return isSignIn(inner) }
        return error as? ConnectionFailure == .signIn
    }

    /// For the person, and for the model without a server's own words.
    static func reason(_ error: any Error) -> String {
        if isSignIn(error) { return "You need to sign in to it on the Connections page." }
        switch error {
        case MCPError.transportError(let inner): return reason(inner)
        case ConnectionFailure.sentOn(let host, _):
            return "It sends requests on to another address (\(host)). Mference does not follow that."
        case ConnectionFailure.signInEnded(let why): return why
        case ConnectionFailure.offline: return "Offline mode is on."
        case let status as HTTPStatusError:
            return status.statusCode == 404 && !status.isSessionExpired ? "There is no connection at this address."
                : "It answered with error \(status.statusCode)."
        case let error as URLError:
            switch error.code {
            case .notConnectedToInternet: return "This Mac is offline."
            case .cannotFindHost, .cannotConnectToHost: return "It could not be reached."
            case .timedOut: return "It did not answer in time."
            case .serverCertificateUntrusted, .serverCertificateHasBadDate, .serverCertificateHasUnknownRoot,
                 .secureConnectionFailed: return "Its certificate can't be trusted."
            default: return "The line to it broke."
            }
        case is RequestTimeoutError: return "It did not answer in time."
        case is OAuthAuthorizationError: return "Signing in did not work."
        default: return "It did not answer as an MCP service does."
        }
    }

    /// What the tool returned, as text. Nothing else is opened or fetched.
    static func text(_ result: CallTool.Result) -> String {
        let parts = result.content.map { block -> String in
            switch block {
            case .text(let text, _, _): text
            case .resource(let content, _, _):
                if case .text(let text) = content.body { text } else { "(A file, which Mference does not read.)" }
            case .resourceLink(let link): "(A link to \(link.name).)"
            case .image: "(A picture, which Mference does not show.)"
            case .audio: "(A recording, which Mference does not play.)"
            default: "(Something Mference does not know.)"
            }
        }
        if parts.isEmpty, let data = result.structuredContent { return ToolJSON(data).canonicalText }
        return parts.joined(separator: "\n")
    }
}

extension ConnectionTool {
    init(_ tool: MCP.Tool) {
        self.init(name: tool.name, title: tool.title ?? tool.annotations.title, description: tool.description,
                  schema: ToolJSON(tool.inputSchema), isMarkedReadOnly: tool.annotations.readOnlyHint == true,
                  isMarkedDestructive: tool.annotations.destructiveHint == true,
                  otherHints: ["readOnlyHint": tool.annotations.readOnlyHint, "destructiveHint": tool.annotations.destructiveHint,
                               "idempotentHint": tool.annotations.idempotentHint,
                               "openWorldHint": tool.annotations.openWorldHint].compactMapValues { $0 })
    }
}

extension ToolJSON {
    init(_ value: Value) {
        self = switch value {
        case .null: .null
        case .bool(let bool): .bool(bool)
        case .int(let int): .integer(Int64(int))
        case .double(let double): .number(double)
        case .string(let string): .string(string)
        case .array(let items): .array(items.map(ToolJSON.init))
        case .object(let fields): .object(fields.mapValues(ToolJSON.init))
        }
    }
}

extension Value {
    init(_ json: ToolJSON) {
        self = switch json {
        case .null: .null
        case .bool(let bool): .bool(bool)
        case .integer(let integer): .int(Int(integer))
        case .number(let number): .double(number)
        case .string(let string): .string(string)
        case .array(let items): .array(items.map(Value.init))
        case .object(let fields): .object(fields.mapValues(Value.init))
        }
    }
}
