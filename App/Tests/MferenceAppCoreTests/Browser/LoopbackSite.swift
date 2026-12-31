import Foundation
import Network
import Synchronization

/// A small web site on this Mac that writes down every request it gets. Its
/// record, not what a page says, is what the tests judge by. "localhost" and
/// "127.0.0.1" are two sites to a browser.
final class LoopbackSite: Sendable {
    struct Request: Sendable, Hashable {
        var method: String
        var path: String
        var body: String
    }

    private let listener: NWListener
    private let queue = DispatchQueue(label: "loopback-site")
    private let pages: [String: String]
    private let delays: [String: Double]
    private let log = Mutex<[Request]>([])
    let port: UInt16

    /// What arrived, but for the pages themselves being read.
    var sent: [Request] { log.withLock { $0.filter { $0.method != "GET" || $0.path.hasPrefix("/sent") } } }
    var all: [Request] { log.withLock { $0 } }
    var paths: [String] { all.map(\.path) }

    /// - Parameter pages: HTML, or a script when the path ends in ".js". A text that starts with "HTTP/1.1 " is the
    ///   whole answer. Every other path answers "ok".
    /// - Parameter delays: seconds a path takes to answer.
    init(_ pages: [String: String], delays: [String: Double] = [:]) async throws {
        (self.pages, self.delays) = (pages, delays)
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        listener = try NWListener(using: parameters)
        let (states, report) = AsyncStream<NWListener.State>.makeStream()
        listener.stateUpdateHandler = { report.yield($0) }
        listener.newConnectionHandler = { $0.cancel() }
        listener.start(queue: queue)
        for await state in states {
            if case .ready = state { break }
            if case .failed(let error) = state { throw error }
        }
        port = listener.port?.rawValue ?? 0
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { return connection.cancel() }
            connection.start(queue: queue)
            read(connection, Data())
        }
    }

    deinit { listener.cancel() }

    func address(_ path: String, host: String = "127.0.0.1") -> String { "http://\(host):\(port)\(path)" }

    private func read(_ connection: NWConnection, _ before: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, isDone, error in
            guard let self else { return connection.cancel() }
            let all = before + (data ?? Data())
            guard let end = all.range(of: Data("\r\n\r\n".utf8)) else {
                return isDone || error != nil ? connection.cancel() : read(connection, all)
            }
            let head = String(decoding: all[..<end.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
            let length = head.first { $0.lowercased().hasPrefix("content-length:") }
                .flatMap { Int($0.dropFirst(15).trimmingCharacters(in: .whitespaces)) } ?? 0
            let body = all[end.upperBound...]
            if body.count < length, !isDone, error == nil { return read(connection, all) }
            let words = head[0].split(separator: " ").map(String.init)
            guard words.count > 1 else { return connection.cancel() }
            let request = Request(method: words[0], path: words[1], body: String(decoding: body, as: UTF8.self))
            log.withLock { $0.append(request) }
            let delay = delays[String(request.path.prefix { $0 != "?" })] ?? 0
            queue.asyncAfter(deadline: .now() + delay) { [weak self] in self?.answer(request, connection) }
        }
    }

    private func answer(_ request: Request, _ connection: NWConnection) {
        let path = String(request.path.prefix { $0 != "?" })
        let page = pages[path] ?? "ok", content = Data(page.utf8)
        if page.hasPrefix("HTTP/1.1 ") { return connection.send(content: content, completion: .contentProcessed { _ in connection.cancel() }) }
        let type = path.hasSuffix(".js") ? "text/javascript" : "text/html"
        let head = "HTTP/1.1 200 OK\r\nContent-Type: \(type); charset=utf-8\r\nContent-Length: \(content.count)\r\n"
            + "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n"
        connection.send(content: Data(head.utf8) + content, completion: .contentProcessed { _ in connection.cancel() })
    }
}
