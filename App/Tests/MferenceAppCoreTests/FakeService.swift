import Foundation
@testable import MferenceAppCore
import MCP
import Network
import Synchronization

/// A small MCP service for tests: on a real port of this Mac, or behind
/// `https` names through `ServiceStub`. It answers as told and remembers
/// every request.
final class FakeService: Sendable {
    struct Request: Sendable {
        var method: String
        var path: String
        var headers: [String: String]
        var body: Data
        /// The JSON-RPC message, if it is one.
        var message: ToolJSON { (try? ToolJSON(JSONDecoder().decode(Value.self, from: body))) ?? .null }
        var call: String? { message[string: "method"] }
    }

    enum Reply: Sendable {
        case answer(Int, headers: [String: String] = ["Content-Type": "application/json"], Data)
        case never
        /// Once `until` returns; other requests are answered meanwhile.
        case later(Data, until: @Sendable () async -> Void)
    }

    struct Tool: Sendable {
        var name: String
        var title: String?
        var description = "Does it."
        var schema: ToolJSON = .object(["type": .string("object"), "properties": .object(["text": .object(["type": .string("string")])])])
        var hints: [String: ToolJSON] = [:]

        var json: ToolJSON {
            .object(["name": .string(name), "title": title.map(ToolJSON.string) ?? .string(name),
                     "description": .string(description), "inputSchema": schema, "annotations": .object(hints)])
        }
    }

    private struct State {
        var requests: [Request] = []
        var tools: [Tool]
        var override: (@Sendable (Request) -> Reply?)?
        var result: @Sendable (String, ToolJSON) -> ToolJSON
    }

    private let state: Mutex<State>
    private let listener: NWListener?
    let address: String

    var requests: [Request] { state.withLock { $0.requests } }
    /// The tools called, in order.
    var called: [String] {
        requests.compactMap { $0.call == "tools/call" ? $0.message[object: "params"]?[string: "name"] : nil }
    }

    func setTools(_ tools: [Tool]) { state.withLock { $0.tools = tools } }
    /// Answers some requests differently; nil leaves one to the service.
    func answer(_ override: (@Sendable (Request) -> Reply?)?) { state.withLock { $0.override = override } }

    static func text(_ text: String, isError: Bool = false) -> ToolJSON {
        .object(["content": .array([.object(["type": .string("text"), "text": .string(text)])]), "isError": .bool(isError)])
    }

    private init(_ tools: [Tool], address: String, listener: NWListener?,
                 result: @escaping @Sendable (String, ToolJSON) -> ToolJSON) {
        state = Mutex(State(tools: tools, result: result))
        self.address = address
        self.listener = listener
    }

    /// Without a port of its own, for `ServiceStub`.
    static func stubbed(_ address: String, _ tools: [Tool]) -> FakeService {
        FakeService(tools, address: address, listener: nil) { name, _ in text("ran \(name)") }
    }

    static func start(_ tools: [Tool], result: @escaping @Sendable (String, ToolJSON) -> ToolJSON = { name, _ in
        FakeService.text("ran \(name)")
    }) async throws -> FakeService {
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        let listener = try NWListener(using: parameters)
        let queue = DispatchQueue(label: "fake-service")
        let (ready, isReady) = AsyncStream<UInt16>.makeStream()
        listener.stateUpdateHandler = { if case .ready = $0 { isReady.yield(listener.port?.rawValue ?? 0) } }
        let service = Holder()
        listener.newConnectionHandler = { connection in
            connection.start(queue: queue)
            read(connection, Data()) { request in
                guard let reply = service.value?.reply(to: request) else { return connection.cancel() }
                switch reply {
                case .answer(let status, let headers, let body): send(status, headers, body, on: connection)
                case .never: break
                case .later(let body, let until):
                    Task {
                        await until()
                        send(200, ["Content-Type": "application/json"], body, on: connection)
                    }
                }
            }
        }
        listener.start(queue: queue)
        var ports = ready.makeAsyncIterator()
        let port = await ports.next() ?? 0
        let made = FakeService(tools, address: "http://127.0.0.1:\(port)/mcp", listener: listener, result: result)
        service.value = made
        return made
    }

    private static func send(_ status: Int, _ headers: [String: String], _ body: Data, on connection: NWConnection) {
        var head = "HTTP/1.1 \(status) X\r\nContent-Length: \(body.count)\r\nConnection: close\r\n"
        for (name, value) in headers { head += "\(name): \(value)\r\n" }
        connection.send(content: Data((head + "\r\n").utf8) + body, completion: .contentProcessed { _ in connection.cancel() })
    }

    private final class Holder: Sendable {
        private let held = Mutex<FakeService?>(nil)
        var value: FakeService? {
            get { held.withLock { $0 } }
            set { held.withLock { $0 = newValue } }
        }
    }

    func stop() { listener?.cancel() }

    private static func read(_ connection: NWConnection, _ start: Data, then: @escaping @Sendable (Request) -> Void) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, isComplete, error in
            let all = start + (data ?? Data())
            guard let end = all.range(of: Data("\r\n\r\n".utf8)) else {
                if error == nil, !isComplete { read(connection, all, then: then) } else { connection.cancel() }
                return
            }
            let lines = String(decoding: all[..<end.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
            let words = lines[0].split(separator: " ").map(String.init)
            var headers: [String: String] = [:]
            for line in lines.dropFirst() {
                let parts = line.split(separator: ":", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
                if parts.count == 2 { headers[parts[0].lowercased()] = parts[1] }
            }
            let body = Data(all[end.upperBound...])
            guard body.count >= Int(headers["content-length"] ?? "") ?? 0 else {
                if error == nil, !isComplete { read(connection, all, then: then) } else { connection.cancel() }
                return
            }
            then(Request(method: words.first ?? "", path: words.dropFirst().first ?? "", headers: headers, body: body))
        }
    }

    func reply(to request: Request) -> Reply {
        let (override, tools, result) = state.withLock { state in
            state.requests.append(request)
            return (state.override, state.tools, state.result)
        }
        if let reply = override?(request) { return reply }
        guard case .object(let message) = request.message, let id = message["id"] else {
            return .answer(202, Data())
        }
        let params = message["params"] ?? .null
        let answer: ToolJSON
        switch request.call {
        case "initialize":
            answer = .object(["protocolVersion": .string("2025-11-25"), "capabilities": .object(["tools": .object([:])]),
                              "serverInfo": .object(["name": .string("fake"), "version": .string("1")])])
        case "tools/list": answer = .object(["tools": .array(tools.map(\.json))])
        case "tools/call": answer = result(params[string: "name"] ?? "", params[object: "arguments"] ?? .object([:]))
        default:
            return .answer(200, Self.message(["id": id, "error": .object(["code": .integer(-32601),
                                                                         "message": .string("Method not found")])]))
        }
        return .answer(200, Self.message(["id": id, "result": answer]))
    }

    static func message(_ fields: [String: ToolJSON]) -> Data {
        Data(ToolJSON.object(fields.merging(["jsonrpc": .string("2.0")]) { first, _ in first }).canonicalText.utf8)
    }

    /// An answer sent as a stream of events.
    static func events(_ messages: [Data]) -> Reply {
        let text = messages.map { "event: message\ndata: " + String(decoding: $0, as: UTF8.self) + "\n\n" }.joined()
        return .answer(200, headers: ["Content-Type": "text/event-stream"], Data((": hello\n\n" + text).utf8))
    }
}

extension ToolJSON {
    subscript(object key: String) -> ToolJSON? {
        if case .object(let fields) = self { fields[key] } else { nil }
    }
}

/// Hands requests to `https` test names to a `FakeService`.
final class ServiceStub: URLProtocol, @unchecked Sendable {
    static let services = Mutex<[String: FakeService]>([:])

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        guard let url = request.url, let service = Self.services.withLock({ $0[url.host() ?? ""] }) else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
            return
        }
        var body = request.httpBody ?? Data()
        if let stream = request.httpBodyStream {
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 4_096)
            while case let count = stream.read(&buffer, maxLength: buffer.count), count > 0 { body += buffer[..<count] }
            stream.close()
        }
        let headers = Dictionary((request.allHTTPHeaderFields ?? [:]).map { ($0.key.lowercased(), $0.value) },
                                 uniquingKeysWith: { first, _ in first })
        let reply = service.reply(to: .init(method: request.httpMethod ?? "GET", path: url.path(), headers: headers, body: body))
        guard case .answer(let status, let fields, let data) = reply,
              let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: fields)
        else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }
}
