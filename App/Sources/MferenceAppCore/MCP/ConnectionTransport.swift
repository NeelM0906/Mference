import Foundation
import Logging
import MCP

/// Why a connection did not answer.
enum ConnectionFailure: Error, Hashable {
    /// The person has to sign in, or again.
    case signIn
    /// The address sends requests on to another place, which is not followed:
    /// what the person approved was for this one. `mayHaveActed`: this kind of
    /// redirect can also be the answer after the work was done.
    case sentOn(to: String, mayHaveActed: Bool)
    /// The answer is no MCP answer, or too large.
    case unreadable
    /// Offline mode went on meanwhile.
    case offline
    /// Declined or closed in the browser, or it took too long.
    case signInEnded(String)
}

/// Sends the SDK's messages to one server and hands back its answers.
///
/// The SDK's own HTTP transport follows redirects, so a tool call could go on
/// to a site the person never saw, and it opens a second stream for messages
/// from the server. This one sends each message once, to the one address,
/// reads the answer to it and nothing more.
actor ConnectionTransport: Transport {
    nonisolated let logger = Logger(label: "connection") { _ in SwiftLogNoOpLogHandler() }
    static let answerLimit = 4_000_000

    private let endpoint: URL
    private let session: URLSession
    private let authorizer: (any HTTPClientAuthorizer)?
    private let answers: AsyncThrowingStream<Data, any Error>
    private let answered: AsyncThrowingStream<Data, any Error>.Continuation
    private var isOpen: Bool?
    private var sessionID: String?
    private var version: String?

    init(endpoint: URL, authorizer: (any HTTPClientAuthorizer)? = nil, protocolClasses: [AnyClass]? = nil) {
        self.endpoint = endpoint
        self.authorizer = authorizer
        // Nothing of a connection stays on disk: no cache, no cookies.
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieAcceptPolicy = .never
        configuration.httpShouldSetCookies = false
        configuration.urlCredentialStorage = nil
        configuration.urlCache = nil
        configuration.timeoutIntervalForRequest = 60
        if let protocolClasses { configuration.protocolClasses = protocolClasses }
        session = URLSession(configuration: configuration)
        (answers, answered) = AsyncThrowingStream.makeStream()
    }

    func connect() throws {
        switch isOpen {
        case nil: isOpen = true
        case true?: throw MCPError.alreadyConnected
        case false?: throw MCPError.connectionClosed
        }
    }

    func disconnect() {
        isOpen = false
        answered.finish()
        session.invalidateAndCancel()
    }

    func receive() -> AsyncThrowingStream<Data, any Error> { answers }

    func didNegotiate(protocolVersion version: String) { self.version = version }

    func send(_ data: Data, options: TransportSendOptions) async throws {
        let message = Message(data)
        var triedToSignIn = false
        while true {
            guard isOpen == true else { throw isOpen == nil ? MCPError.notConnected : MCPError.connectionClosed }
            let request = try await request(for: data, message, headers: options.headers)
            let (bytes, response) = try await session.bytes(for: request, delegate: StaysHere())
            guard let http = response as? HTTPURLResponse else { throw ConnectionFailure.unreadable }
            let headers = Dictionary(http.allHeaderFields.compactMap { key, value in
                (key as? String).map { ($0, "\(value)") }
            }, uniquingKeysWith: { first, _ in first })
            await authorizer?.didReceiveResponse(headers: headers, for: endpoint)
            let status = http.statusCode
            if (300..<400).contains(status) {
                bytes.task.cancel()
                let target = http.value(forHTTPHeaderField: "Location").flatMap { URL(string: $0, relativeTo: endpoint) }
                throw ConnectionFailure.sentOn(to: ToolPresentation.line(target?.host() ?? "unknown", limit: 100),
                                               mayHaveActed: ![301, 307, 308].contains(status))
            }
            if ConnectionSignIn.canAnswer(status, http.value(forHTTPHeaderField: "WWW-Authenticate")) {
                bytes.task.cancel()
                guard let authorizer, !triedToSignIn else { throw ConnectionFailure.signIn }
                triedToSignIn = true
                let challenge = HTTPAuthorizationChallenge(
                    statusCode: status, headers: headers, endpoint: endpoint, operationKey: message.method,
                    sentAuthorization: request.value(forHTTPHeaderField: "Authorization"))
                // The server refused the message before acting on it, so it
                // can be sent once more with the new token.
                guard try await authorizer.handleChallenge(challenge, session: session).shouldRetry else {
                    throw ConnectionFailure.signIn
                }
                continue
            }
            try await read(bytes, http, answering: message, sentSession: request.value(forHTTPHeaderField: "Mcp-Session-Id"))
            return
        }
    }

    private func request(for data: Data, _ message: Message, headers: [String: String]) async throws -> URLRequest {
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.httpBody = data
        request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Mference", forHTTPHeaderField: "User-Agent")
        request.setValue(message.version ?? version ?? Version.latestHandshake, forHTTPHeaderField: "MCP-Protocol-Version")
        for (name, value) in headers { request.setValue(value, forHTTPHeaderField: name) }
        request.setValue(message.method == "initialize" ? nil : sessionID, forHTTPHeaderField: "Mcp-Session-Id")
        if let authorizer {
            try await authorizer.prepare(for: endpoint, session: session)
            for (name, value) in try await authorizer.authorizationHeaders(for: endpoint, method: "POST") {
                request.setValue(value, forHTTPHeaderField: name)
            }
        }
        return request
    }

    private func read(_ bytes: URLSession.AsyncBytes, _ http: HTTPURLResponse, answering message: Message,
                      sentSession: String?) async throws {
        let status = http.statusCode
        let type = http.value(forHTTPHeaderField: "Content-Type")?.lowercased() ?? ""
        guard (200..<300).contains(status) else {
            // An answer in the body says more than the status.
            var shape = Shape()
            if (400..<500).contains(status), type.hasPrefix("application/json"), message.id != nil,
               let data = try? await whole(bytes), shape.fits(data), Message(data).answers == message.id {
                answered.yield(data)
                return
            }
            bytes.task.cancel()
            if status == 404, sentSession != nil { sessionID = nil }
            throw MCPError.transportError(HTTPStatusError(statusCode: status, isSessionExpired: status == 404 && sentSession != nil))
        }
        if message.method == "initialize" { sessionID = http.value(forHTTPHeaderField: "Mcp-Session-Id") }
        guard message.id != nil else {
            bytes.task.cancel()
            return
        }
        var shape = Shape()
        if type.hasPrefix("application/json") {
            let data = try await whole(bytes)
            guard shape.fits(data), Message(data).answers == message.id else { throw ConnectionFailure.unreadable }
            answered.yield(data)
        } else if type.hasPrefix("text/event-stream") {
            var event = Data(), count = 0, line = Data()
            for try await byte in bytes {
                count += 1
                guard count <= Self.answerLimit else { break }
                guard byte == UInt8(ascii: "\n") else {
                    if byte != UInt8(ascii: "\r") { line.append(byte) }
                    continue
                }
                if line.isEmpty, !event.isEmpty {
                    guard shape.fits(event) else { break }
                    answered.yield(event)
                    if Message(event).answers == message.id {
                        bytes.task.cancel()
                        return
                    }
                    event = Data()
                } else if line.starts(with: Data("data:".utf8)) {
                    if !event.isEmpty { event.append(UInt8(ascii: "\n")) }
                    event.append(line.dropFirst(line.dropFirst(5).first == UInt8(ascii: " ") ? 6 : 5))
                }
                line = Data()
            }
            bytes.task.cancel()
            throw ConnectionFailure.unreadable
        } else {
            bytes.task.cancel()
            throw ConnectionFailure.unreadable
        }
    }

    private func whole(_ bytes: URLSession.AsyncBytes) async throws -> Data {
        var data = Data()
        for try await byte in bytes {
            data.append(byte)
            guard data.count <= Self.answerLimit else {
                bytes.task.cancel()
                throw ConnectionFailure.unreadable
            }
        }
        return data
    }

    /// How much an answer holds, by its bytes alone, which have to be UTF-8:
    /// JSON in any other encoding holds a zero byte. The SDK's decoder takes
    /// longer for every value the deeper it lies, so a small answer can keep
    /// it busy for minutes, and one nested some hundred times ends the app.
    private struct Shape {
        static let depthLimit = 40
        /// Values, each counted once per level it lies in.
        static let workLimit = 500_000
        private var work = 0

        /// Adds `data` to what came before in the same answer.
        mutating func fits(_ data: Data) -> Bool {
            var depth = 0, isText = false, isEscaped = false, work = work
            for byte in data {
                guard byte != 0, depth >= 0 else { return false }
                if isText {
                    if isEscaped { isEscaped = false } else if byte == 0x5C { isEscaped = true } else if byte == 0x22 { isText = false }
                    continue
                }
                switch byte {
                case 0x22: isText = true
                case UInt8(ascii: "["), UInt8(ascii: "{"):
                    depth += 1
                    work += depth
                case UInt8(ascii: "]"), UInt8(ascii: "}"): depth -= 1
                case UInt8(ascii: ","): work += depth + 1
                default: break
                }
                guard depth <= Self.depthLimit, work <= Self.workLimit else { return false }
            }
            self.work = work
            return true
        }
    }

    /// What the transport needs to know of a JSON-RPC message.
    private struct Message {
        /// Set for a request, which gets an answer.
        var id: String?
        var method: String?
        var version: String?
        /// The request this one answers.
        var answers: String?

        init(_ data: Data) {
            guard let fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return }
            method = fields["method"] as? String
            // The number 1 and the text "1" are two ids.
            let id = (fields["id"] as? String).map { "text " + $0 } ?? (fields["id"] as? NSNumber).map { "number \($0)" }
            if method != nil { self.id = id } else { answers = id }
            let meta = (fields["params"] as? [String: Any])?["_meta"] as? [String: Any]
            version = meta?["io.modelcontextprotocol/protocolVersion"] as? String
        }
    }

    /// Follows no redirect: the 3xx is the answer.
    private final class StaysHere: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest) async -> URLRequest? { nil }
    }
}
