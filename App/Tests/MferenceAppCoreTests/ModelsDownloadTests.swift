import CryptoKit
import Foundation
@testable import MferenceAppCore
import MferenceEngine
@preconcurrency import Network
import Synchronization
import Testing

/// A tiny HTTP/1.1 server on 127.0.0.1 for download tests: one request per
/// connection, `Range: bytes=N-` honoured unless told otherwise, optional
/// redirects and a mid-body hold. Never reachable off this Mac.
final class LoopbackHTTPServer: @unchecked Sendable {
    struct Request: Sendable, Hashable {
        var path: String
        var rangeStart: UInt64?
    }

    struct Route: Sendable {
        var body: Data
        var ignoresRange = false
        /// Send this many bytes, then wait for `hold` before the rest.
        var holdAfter: Int?
        var hold: FakeEngineLatch?
        /// Answer with a 302 to this absolute URL instead.
        var redirect: String?
        var status: Int?
        /// Answer a range request with a Content-Range this far off.
        var rangeStartBias: Int = 0
    }

    private let listener: NWListener
    private let queue: DispatchQueue
    private let routes: Mutex<[String: Route]>
    private let log = Mutex<[Request]>([])
    let port: UInt16

    var requests: [Request] { log.withLock { $0 } }

    init(routes: [String: Route]) async throws {
        self.routes = Mutex(routes)
        let queue = DispatchQueue(label: "loopback-http")
        self.queue = queue
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        let listener = try NWListener(using: parameters)
        self.listener = listener
        let ready = Once()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            listener.stateUpdateHandler = { state in
                let resume: Result<Void, Error>? = switch state {
                case .ready: .success(())
                case .failed(let error): .failure(error)
                default: nil
                }
                guard let resume, ready.claim() else { return }
                continuation.resume(with: resume)
            }
            listener.newConnectionHandler = { _ in }
            listener.start(queue: queue)
        }
        port = listener.port?.rawValue ?? 0
        listener.newConnectionHandler = { [weak self] connection in self?.accept(connection) }
    }

    deinit { listener.cancel() }

    func url(_ path: String) -> URL { URL(string: "http://127.0.0.1:\(port)\(path)")! }

    func setRoute(_ route: Route, for path: String) { routes.withLock { $0[path] = route } }

    private func accept(_ connection: NWConnection) {
        connection.start(queue: queue)
        receiveHeader(connection, buffer: Data())
    }

    private func receiveHeader(_ connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [weak self] data, _, done, error in
            guard let self else { return }
            var buffer = buffer
            if let data { buffer.append(data) }
            if let end = buffer.range(of: Data("\r\n\r\n".utf8)) {
                self.respond(connection, header: String(decoding: buffer[..<end.lowerBound], as: UTF8.self))
            } else if error == nil, !done {
                self.receiveHeader(connection, buffer: buffer)
            } else {
                connection.cancel()
            }
        }
    }

    private func respond(_ connection: NWConnection, header: String) {
        let lines = header.components(separatedBy: "\r\n")
        let path = lines.first?.split(separator: " ").dropFirst().first.map(String.init) ?? "/"
        var rangeStart: UInt64?
        for line in lines.dropFirst() where line.lowercased().hasPrefix("range:") {
            let value = line.dropFirst("range:".count).trimmingCharacters(in: .whitespaces)
            if value.hasPrefix("bytes="), let dash = value.firstIndex(of: "-") {
                rangeStart = UInt64(value[value.index(value.startIndex, offsetBy: 6)..<dash])
            }
        }
        log.withLock { $0.append(Request(path: path, rangeStart: rangeStart)) }
        guard let route = routes.withLock({ $0[path] }) else {
            return send(connection, head: "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n", body: Data())
        }
        if let redirect = route.redirect {
            return send(connection, head: "HTTP/1.1 302 Found\r\nLocation: \(redirect)\r\nContent-Length: 0\r\n",
                        body: Data())
        }
        if let status = route.status {
            return send(connection, head: "HTTP/1.1 \(status) Error\r\nContent-Length: 0\r\n", body: Data())
        }
        let total = route.body.count
        var head: String
        var body: Data
        if let start = rangeStart, !route.ignoresRange {
            guard Int(start) < total else {
                return send(connection, head: "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */\(total)\r\nContent-Length: 0\r\n",
                            body: Data())
            }
            body = route.body.subdata(in: Int(start)..<total)
            head = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes \(Int(start) + route.rangeStartBias)-\(total - 1)/\(total)\r\n"
        } else {
            body = route.body
            head = "HTTP/1.1 200 OK\r\n"
        }
        head += "Content-Type: application/octet-stream\r\nContent-Length: \(body.count)\r\n"
        if let holdAfter = route.holdAfter, let hold = route.hold, holdAfter < body.count, rangeStart == nil {
            let first = body.prefix(holdAfter)
            let rest = body.dropFirst(holdAfter)
            connection.send(content: Data((head + "Connection: close\r\n\r\n").utf8) + first,
                            completion: .contentProcessed { _ in })
            Task {
                try? await hold.wait()
                self.queue.async {
                    connection.send(content: Data(rest), isComplete: true,
                                    completion: .contentProcessed { _ in connection.cancel() })
                }
            }
            return
        }
        send(connection, head: head, body: body)
    }

    private func send(_ connection: NWConnection, head: String, body: Data) {
        connection.send(content: Data((head + "Connection: close\r\n\r\n").utf8) + body, isComplete: true,
                        completion: .contentProcessed { _ in connection.cancel() })
    }
}

/// True for the first caller only.
final class Once: Sendable {
    private let done = Mutex(false)

    func claim() -> Bool {
        done.withLock { done in
            defer { done = true }
            return !done
        }
    }
}

/// Deterministic bytes for a fake model file.
func fakeModelBytes(_ count: Int, seed: UInt8 = 7) -> Data {
    var state = UInt32(seed) &* 2_654_435_761 | 1
    return Data((0..<count).map { _ in
        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5
        return UInt8(truncatingIfNeeded: state)
    })
}

func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func temporaryDirectory() -> URL {
    let url = FileManager.default.temporaryDirectory.appending(path: "mference-downloads-\(UUID().uuidString)")
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

func source(_ model: AppModel = .minicpm5_15b, url: URL, body: Data, sha: String? = nil) -> DownloadSource {
    DownloadSource(model: model, repository: "test/test", revision: "abc", fileName: "\(model.rawValue).gguf",
                   sizeBytes: UInt64(body.count), sha256: sha ?? sha256Hex(body), licence: "Apache 2.0", url: url)
}

final class InstalledLog: Sendable {
    private let log = Mutex<[AppModel]>([])
    var models: [AppModel] { log.withLock { $0 } }
    func append(_ model: AppModel) { log.withLock { $0.append(model) } }
}

let bigMac = MemoryFit(physicalMemory: 32 << 30)

func manager(_ sources: [DownloadSource], destination: URL, offline: Bool = false,
             memory: MemoryFit = bigMac, available: UInt64? = nil,
             installed: InstalledLog? = nil) -> DownloadManager {
    DownloadManager(destination: destination,
                    sources: Dictionary(uniqueKeysWithValues: sources.map { ($0.model, $0) }),
                    allowedHosts: ["127.0.0.1"],
                    policy: DownloadManager.Policy(isOffline: { offline }, memoryFit: memory),
                    availableBytes: { _ in available ?? (1 << 40) },
                    onInstalled: { model in installed?.append(model) })
}

@Suite(.serialized) struct ModelsDownloadTests {
    @Test func downloadsVerifiesAndInstalls() async throws {
        let body = fakeModelBytes(300_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        let installed = InstalledLog()
        let downloads = manager([src], destination: destination, installed: installed)

        let url = try await downloads.download(DownloadApproval(confirming: src))
        #expect(url == destination.appending(path: src.localFileName))
        #expect(try Data(contentsOf: url) == body)
        #expect(!FileManager.default.fileExists(atPath: url.path + ".part"))
        #expect(await downloads.state(of: .minicpm5_15b) == .installed(url))
        #expect(installed.models == [.minicpm5_15b])
    }

    @Test func aTruncatedFinalFileIsPreservedAndNeverReportedInstalled() async throws {
        let body = fakeModelBytes(512)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        let final = destination.appending(path: src.localFileName)
        try body.prefix(100).write(to: final)
        #expect(DownloadManager.discoveryProblem(src, at: final, in: destination) != nil)
        let installed = InstalledLog()
        let downloads = manager([src], destination: destination, installed: installed)
        let reason = DownloadError.existingFile(src.localFileName)
        #expect(await downloads.state(of: .minicpm5_15b) == .failed(reason.userMessage))
        await #expect(throws: reason) { try await downloads.download(DownloadApproval(confirming: src)) }
        #expect(try Data(contentsOf: final) == body.prefix(100))
        #expect(installed.models.isEmpty)
        #expect(server.requests.isEmpty)
    }

    @Test func aCompletePartialFileIsVerifiedWithoutAnUnsatisfiableRangeRequest() async throws {
        let body = fakeModelBytes(512)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        try body.write(to: destination.appending(path: src.localFileName + ".part"))
        try Data(src.sha256.utf8).write(to: destination.appending(path: src.localFileName + ".part.sha256"))
        let downloads = manager([src], destination: destination, available: 0)
        let url = try await downloads.download(DownloadApproval(confirming: src))
        #expect(try Data(contentsOf: url) == body)
        #expect(server.requests.isEmpty)
        let relaunched = manager([src], destination: destination)
        #expect(await relaunched.state(of: .minicpm5_15b) == .installed(url))
        #expect(DownloadManager.discoveryProblem(src, at: url, in: destination) == nil)
        try fakeModelBytes(512, seed: 99).write(to: url, options: .atomic)
        #expect(DownloadManager.discoveryProblem(src, at: url, in: destination) != nil)
        if case .installed = await relaunched.state(of: .minicpm5_15b) {
            Issue.record("A file replacement must invalidate the cached verification")
        }
        await #expect(throws: DownloadError.existingFile(src.localFileName)) {
            try await relaunched.download(DownloadApproval(confirming: src))
        }
    }

    @Test func anExistingSecondShardNeedsTheCorrectDigestEvenIfTheMainFileIsMissing() async throws {
        let main = fakeModelBytes(300, seed: 3)
        let table = fakeModelBytes(200, seed: 5)
        let wrong = fakeModelBytes(200, seed: 6)
        let server = try await LoopbackHTTPServer(routes: ["/main": .init(body: main), "/table": .init(body: table)])
        let src = Self.splitSource(main: main, table: table, server: server)
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let first = destination.appending(path: src.localFileName)
        let second = destination.appending(path: src.parts[0].localFileName)
        try wrong.write(to: second)
        for hasMain in [false, true] {
            if hasMain { try main.write(to: first) }
            let installed = InstalledLog()
            let downloads = manager([src], destination: destination, installed: installed)
            if case .installed = await downloads.state(of: .swiftQwen4) {
                Issue.record("The secondary shard has the wrong contents")
            }
            await #expect(throws: DownloadError.existingFile(second.lastPathComponent)) {
                try await downloads.download(DownloadApproval(confirming: src))
            }
            #expect(installed.models.isEmpty)
            #expect(try Data(contentsOf: second) == wrong)
            #expect(FileManager.default.fileExists(atPath: first.path) == hasMain)
        }
        try table.write(to: second)
        let retry = manager([src], destination: destination, available: 0)
        #expect(try await retry.download(DownloadApproval(confirming: src)) == first)
        #expect(await retry.state(of: .swiftQwen4) == .installed(first))
        #expect(server.requests.isEmpty)
    }

    @Test func pauseKeepsBytesAndResumeAsksForTheRest() async throws {
        let body = fakeModelBytes(400_000)
        let hold = FakeEngineLatch()
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body, holdAfter: 150_000, hold: hold)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        let downloads = manager([src], destination: destination)
        let part = destination.appending(path: src.localFileName + ".part")

        let first = Task { try await downloads.download(DownloadApproval(confirming: src)) }
        let deadline = ContinuousClock.now + .seconds(10)
        while DownloadManager.fileSize(part) < 150_000, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(DownloadManager.fileSize(part) == 150_000)
        await downloads.pause(.minicpm5_15b)
        await #expect(throws: CancellationError.self) { _ = try await first.value }
        #expect(await downloads.state(of: .minicpm5_15b) == .paused(receivedBytes: 150_000, totalBytes: 400_000))
        hold.open()

        // A new manager (a relaunch) sees the partial file and continues it.
        let relaunched = manager([src], destination: destination)
        #expect(await relaunched.state(of: .minicpm5_15b) == .paused(receivedBytes: 150_000, totalBytes: 400_000))
        let url = try await relaunched.download(DownloadApproval(confirming: src))
        #expect(try Data(contentsOf: url) == body)
        #expect(server.requests.last?.rangeStart == 150_000)
    }

    /// A split GGUF (Qwen4): the other part is fetched and verified first and
    /// the main file, the one the engine lists the model by, last. Progress,
    /// a pause and a relaunch count both files, and the model is installed
    /// only while both are there.
    @Test func aSplitFileFetchesItsOtherPartBeforeTheMainFile() async throws {
        let main = fakeModelBytes(300_000, seed: 3)
        let table = fakeModelBytes(200_000, seed: 5)
        let hold = FakeEngineLatch()
        let server = try await LoopbackHTTPServer(routes: [
            "/main": .init(body: main, holdAfter: 100_000, hold: hold), "/table": .init(body: table),
        ])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = DownloadSource(
            model: .swiftQwen4, repository: "test/test", revision: "abc", fileName: "dir/s-00001-of-00002.gguf",
            sizeBytes: 300_000, sha256: sha256Hex(main), licence: "Apache 2.0", url: server.url("/main"),
            localFileName: "s-00001-of-00002.gguf",
            parts: [.init(repository: "test/test", revision: "abc", fileName: "dir/s-00002-of-00002.gguf",
                          sizeBytes: 200_000, sha256: sha256Hex(table), url: server.url("/table"))])
        #expect(src.totalBytes == 500_000)
        #expect(src.parts.map(\.localFileName) == ["s-00002-of-00002.gguf"])
        let mainFile = destination.appending(path: "s-00001-of-00002.gguf")
        let tableFile = destination.appending(path: "s-00002-of-00002.gguf")
        let downloads = manager([src], destination: destination)

        let first = Task { try await downloads.download(DownloadApproval(confirming: src)) }
        let part = destination.appending(path: "s-00001-of-00002.gguf.part")
        let deadline = ContinuousClock.now + .seconds(10)
        while DownloadManager.fileSize(part) < 100_000, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        // The table part is complete and in place; the main file is not.
        #expect(try Data(contentsOf: tableFile) == table)
        #expect(!FileManager.default.fileExists(atPath: mainFile.path))
        #expect(server.requests.map(\.path).first == "/table")
        await downloads.pause(.swiftQwen4)
        await #expect(throws: CancellationError.self) { _ = try await first.value }
        #expect(await downloads.state(of: .swiftQwen4) == .paused(receivedBytes: 300_000, totalBytes: 500_000))
        hold.open()

        let relaunched = manager([src], destination: destination)
        #expect(await relaunched.state(of: .swiftQwen4) == .paused(receivedBytes: 300_000, totalBytes: 500_000))
        let url = try await relaunched.download(DownloadApproval(confirming: src))
        #expect(url == mainFile)
        #expect(try Data(contentsOf: mainFile) == main)
        #expect(await relaunched.state(of: .swiftQwen4) == .installed(mainFile))
        #expect(server.requests.filter { $0.path == "/table" }.count == 1, "a finished part is not fetched again")

        // The main file alone is not an installed model, and a new download
        // fetches only the missing part.
        try FileManager.default.removeItem(at: tableFile)
        let third = manager([src], destination: destination)
        #expect(await third.state(of: .swiftQwen4) == .notStarted)
        #expect(try await third.download(DownloadApproval(confirming: src)) == mainFile)
        #expect(try Data(contentsOf: tableFile) == table)
        #expect(server.requests.filter { $0.path == "/main" }.count == 2)
    }

    @Test(arguments: [false, true])
    @MainActor func splitRepairBudgetsOnlyTheMissingFile(hasMain: Bool) async throws {
        let main = fakeModelBytes(300, seed: 3), table = fakeModelBytes(200, seed: 5)
        let server = try await LoopbackHTTPServer(routes: ["/main": .init(body: main), "/table": .init(body: table)])
        let src = Self.splitSource(main: main, table: table, server: server, model: .swiftQwen4)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let local = root.appending(path: hasMain ? src.localFileName : src.parts[0].localFileName)
        try (hasMain ? main : table).write(to: local)
        let remaining: UInt64 = hasMain ? 200 : 300
        let needed = remaining + DownloadManager.diskMarginBytes
        let downloads = manager([src], destination: root, available: needed)
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b]),
                                   downloads: downloads, settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: bigMac, chipName: "Apple M1 Max")
        await library.refresh()
        let row = try #require(library.row(for: .swiftQwen4))
        #expect(row.state == .downloadable)
        #expect(row.sizeBytes == 500)
        #expect(row.downloadBytes == remaining)
        #expect(await downloads.state(of: .swiftQwen4) == .notStarted)
        await downloads.discard(.swiftQwen4)
        let approval = DownloadApproval(confirming: src)
        let offline = manager([src], destination: root, offline: true)
        await #expect(throws: DownloadError.offline) { try await offline.download(approval) }
        let low = manager([src], destination: root, available: needed - 1)
        await #expect(throws: DownloadError.insufficientDisk(neededBytes: needed, availableBytes: needed - 1)) {
            try await low.download(approval)
        }
        #expect(server.requests.isEmpty)
        let installed = try await downloads.download(approval)
        #expect(server.requests.map(\.path) == [hasMain ? "/table" : "/main"])
        #expect(await downloads.state(of: .swiftQwen4) == .installed(installed))
        #expect(try Data(contentsOf: local) == (hasMain ? main : table))
    }

    @Test func verifyingAnImportedTableDoesNotGiveDiscardOwnership() async throws {
        let main = fakeModelBytes(300), table = fakeModelBytes(200)
        let server = try await LoopbackHTTPServer(routes: ["/main": .init(body: Data(), status: 503)])
        let src = Self.splitSource(main: main, table: table, server: server)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let local = root.appending(path: src.parts[0].localFileName)
        try table.write(to: local)
        let downloads = manager([src], destination: root)
        await #expect(throws: DownloadError.http(503)) {
            try await downloads.download(DownloadApproval(confirming: src))
        }
        await downloads.discard(src.model)
        #expect(try Data(contentsOf: local) == table)
        #expect(await downloads.state(of: src.model) == .notStarted)
        #expect(server.requests.map(\.path) == ["/main"])
    }

    @Test(arguments: [false, true])
    func splitDiscardAfterRelaunchRequiresThePublishedIdentity(replaced: Bool) async throws {
        let main = fakeModelBytes(300), table = fakeModelBytes(200)
        let server = try await LoopbackHTTPServer(routes: [
            "/main": .init(body: Data(), status: 503), "/table": .init(body: table)
        ])
        let src = Self.splitSource(main: main, table: table, server: server)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = manager([src], destination: root)
        await #expect(throws: DownloadError.http(503)) {
            try await first.download(DownloadApproval(confirming: src))
        }
        let local = root.appending(path: src.parts[0].localFileName)
        if replaced { try table.write(to: local, options: .atomic) }
        let next = manager([src], destination: root)
        let expected: DownloadState = replaced ? .notStarted : .paused(receivedBytes: 200, totalBytes: 500)
        #expect(await next.state(of: src.model) == expected)
        await next.discard(src.model)
        #expect(FileManager.default.fileExists(atPath: local.path) == replaced)
        #expect(await next.state(of: src.model) == .notStarted)
    }

    @Test func unrelatedSplitPartialsSurviveDiscardAndRepair() async throws {
        let main = fakeModelBytes(300), table = fakeModelBytes(200)
        let server = try await LoopbackHTTPServer(routes: ["/main": .init(body: main), "/table": .init(body: table)])
        let src = Self.splitSource(main: main, table: table, server: server)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appending(path: src.localFileName + ".part")
        let b = root.appending(path: src.parts[0].localFileName + ".part")
        let tag = b.appendingPathExtension("sha256")
        let foreign = Data("other".utf8)
        for file in [a, b, tag] { try foreign.write(to: file) }
        let downloads = manager([src], destination: root)
        #expect(await downloads.state(of: src.model) == .notStarted)
        await downloads.discard(src.model)
        for file in [a, b, tag] { #expect(try Data(contentsOf: file) == foreign) }
        _ = try await downloads.download(DownloadApproval(confirming: src))
        for file in [a, b, tag] { #expect(try Data(contentsOf: file) == foreign) }
        #expect(server.requests.allSatisfy { $0.rangeStart == nil })
    }

    @Test(arguments: [true, false])
    func splitRepairChecksTheExistingPinBeforeAnyRequest(hasMain: Bool) async throws {
        let main = fakeModelBytes(300), table = fakeModelBytes(200)
        let server = try await LoopbackHTTPServer(routes: ["/main": .init(body: main), "/table": .init(body: table)])
        let src = Self.splitSource(main: main, table: table, server: server)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let name = hasMain ? src.localFileName : src.parts[0].localFileName
        let local = root.appending(path: name)
        let foreign = Data(repeating: 0, count: hasMain ? main.count : table.count)
        try foreign.write(to: local)
        let downloads = manager([src], destination: root)
        await #expect(throws: DownloadError.existingFile(name)) {
            try await downloads.download(DownloadApproval(confirming: src))
        }
        #expect(server.requests.isEmpty)
        try? await downloads.remove(src.model)
        #expect(try Data(contentsOf: local) == foreign)
    }

    @Test func splitFailedDigestCanRetryAndReplacedPartialSurvives() async throws {
        let main = fakeModelBytes(300), table = fakeModelBytes(200)
        let bad = Data(repeating: 0, count: table.count)
        let server = try await LoopbackHTTPServer(routes: ["/table": .init(body: bad)])
        let src = Self.splitSource(main: main, table: table, server: server)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let downloads = manager([src], destination: root)
        let approval = DownloadApproval(confirming: src)
        for _ in 0..<2 {
            await #expect(throws: DownloadError.checksumMismatch) { try await downloads.download(approval) }
        }
        server.setRoute(.init(body: Data(), status: 503), for: "/table")
        await #expect(throws: DownloadError.http(503)) { try await downloads.download(approval) }
        let part = root.appending(path: src.parts[0].localFileName + ".part")
        try bad.write(to: part, options: .atomic)
        let next = manager([src], destination: root)
        #expect(await next.state(of: src.model) == .notStarted)
        await next.discard(src.model)
        #expect(try Data(contentsOf: part) == bad)
        server.setRoute(.init(body: table), for: "/table")
        server.setRoute(.init(body: main), for: "/main")
        _ = try await next.download(approval)
        #expect(try Data(contentsOf: part) == bad)
        #expect(server.requests.count == 5)
    }

    @Test func splitLegacyTaggedPartialStillResumes() async throws {
        let main = fakeModelBytes(300), table = fakeModelBytes(200)
        let server = try await LoopbackHTTPServer(routes: ["/main": .init(body: main), "/table": .init(body: table)])
        let src = Self.splitSource(main: main, table: table, server: server)
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let part = root.appending(path: src.parts[0].localFileName + ".part")
        try table.prefix(50).write(to: part)
        try Data(src.parts[0].sha256.utf8).write(to: part.appendingPathExtension("sha256"))
        let downloads = manager([src], destination: root)
        #expect(await downloads.state(of: src.model) == .paused(receivedBytes: 50, totalBytes: 500))
        _ = try await downloads.download(DownloadApproval(confirming: src))
        #expect(server.requests.first?.rangeStart == 50)
        #expect(try Data(contentsOf: root.appending(path: src.parts[0].localFileName)) == table)
    }

    static func splitSource(main: Data, table: Data, server: LoopbackHTTPServer,
                            model: AppModel = .swiftQwen4) -> DownloadSource {
        DownloadSource(
            model: model, repository: "test/test", revision: "abc", fileName: "dir/s-00001-of-00002.gguf",
            sizeBytes: UInt64(main.count), sha256: sha256Hex(main), licence: "Apache 2.0", url: server.url("/main"),
            localFileName: "s-00001-of-00002.gguf",
            parts: [.init(repository: "test/test", revision: "abc", fileName: "dir/s-00002-of-00002.gguf",
                          sizeBytes: UInt64(table.count), sha256: sha256Hex(table), url: server.url("/table"))])
    }

    /// Cancel (discard) removes everything a split download left, a finished
    /// other part included, as its prompt says; the row starts over.
    @Test func discardingASplitDownloadRemovesItsFinishedParts() async throws {
        let main = fakeModelBytes(300_000, seed: 3)
        let table = fakeModelBytes(200_000, seed: 5)
        let hold = FakeEngineLatch()
        let server = try await LoopbackHTTPServer(routes: [
            "/main": .init(body: main, holdAfter: 100_000, hold: hold), "/table": .init(body: table),
        ])
        defer { hold.open() }
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = Self.splitSource(main: main, table: table, server: server)
        let downloads = manager([src], destination: destination)
        let running = Task { try await downloads.download(DownloadApproval(confirming: src)) }
        let part = destination.appending(path: "s-00001-of-00002.gguf.part")
        let deadline = ContinuousClock.now + .seconds(10)
        while DownloadManager.fileSize(part) < 100_000, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(FileManager.default.fileExists(atPath: destination.appending(path: "s-00002-of-00002.gguf").path))
        await downloads.discard(.swiftQwen4)
        _ = try? await running.value
        #expect(await downloads.state(of: .swiftQwen4) == .notStarted)
        let left = (try? FileManager.default.contentsOfDirectory(atPath: destination.path)) ?? []
        #expect(left.isEmpty, "left behind: \(left)")
    }

    /// Bytes of another revision of a part (no tag of this pin beside them)
    /// are never resumed or counted: the part starts over.
    @Test func aPartFromAnotherPinStartsOver() async throws {
        let main = fakeModelBytes(30_000, seed: 3)
        let table = fakeModelBytes(20_000, seed: 5)
        let server = try await LoopbackHTTPServer(routes: ["/main": .init(body: main), "/table": .init(body: table)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = Self.splitSource(main: main, table: table, server: server)
        try fakeModelBytes(5_000, seed: 9).write(to: destination.appending(path: "s-00002-of-00002.gguf.part"))
        let downloads = manager([src], destination: destination)
        #expect(await downloads.state(of: .swiftQwen4) == .notStarted)
        _ = try await downloads.download(DownloadApproval(confirming: src))
        #expect(try Data(contentsOf: destination.appending(path: "s-00002-of-00002.gguf")) == table)
        #expect(server.requests.first { $0.path == "/table" }?.rangeStart == nil)
    }

    @Test func serverIgnoringTheRangeStartsOver() async throws {
        let body = fakeModelBytes(200_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body, ignoresRange: true)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        // Leave a partial file of the right first bytes, of this source.
        let src = source(url: server.url("/q"), body: body)
        try body.prefix(50_000).write(to: destination.appending(path: src.localFileName + ".part"))
        try Data(src.sha256.utf8).write(to: destination.appending(path: src.localFileName + ".part.sha256"))
        let url = try await manager([src], destination: destination).download(DownloadApproval(confirming: src))
        #expect(try Data(contentsOf: url) == body)
        #expect(server.requests.last?.rangeStart == 50_000)
    }

    @Test func completePartialFileIsVerifiedWithoutRefetching() async throws {
        let body = fakeModelBytes(100_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        try body.write(to: destination.appending(path: src.localFileName + ".part"))
        try Data(src.sha256.utf8).write(to: destination.appending(path: src.localFileName + ".part.sha256"))
        let url = try await manager([src], destination: destination).download(DownloadApproval(confirming: src))
        #expect(try Data(contentsOf: url) == body)
    }

    @Test func checksumMismatchRemovesTheFile() async throws {
        let body = fakeModelBytes(64_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body, sha: String(repeating: "0", count: 64))
        let downloads = manager([src], destination: destination)
        await #expect(throws: DownloadError.checksumMismatch) {
            try await downloads.download(DownloadApproval(confirming: src))
        }
        #expect(!FileManager.default.fileExists(atPath: destination.appending(path: src.localFileName).path))
        #expect(!FileManager.default.fileExists(atPath: destination.appending(path: src.localFileName + ".part").path))
        #expect(await downloads.state(of: .minicpm5_15b) == .failed(DownloadError.checksumMismatch.userMessage))
    }

    @Test func redirectsStayOnAllowedHosts() async throws {
        let body = fakeModelBytes(10_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        server.setRoute(.init(body: Data(), redirect: server.url("/q").absoluteString), for: "/ok")
        server.setRoute(.init(body: Data(), redirect: "http://example.invalid/q"), for: "/away")
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }

        let allowed = source(url: server.url("/ok"), body: body)
        let url = try await manager([allowed], destination: destination).download(DownloadApproval(confirming: allowed))
        #expect(try Data(contentsOf: url) == body)

        let away = source(.gemma4_12b, url: server.url("/away"), body: body)
        await #expect(throws: DownloadError.hostNotAllowed("example.invalid")) {
            try await manager([away], destination: destination).download(DownloadApproval(confirming: away))
        }
        // A source on a host outside the list is refused before any request.
        let outside = source(.gemma4_12b, url: URL(string: "https://example.invalid/q")!, body: body)
        await #expect(throws: DownloadError.hostNotAllowed("example.invalid")) {
            try await manager([outside], destination: destination).download(DownloadApproval(confirming: outside))
        }
    }

    @Test func httpErrorsAreReported() async throws {
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: Data(), status: 503)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: fakeModelBytes(10))
        await #expect(throws: DownloadError.http(503)) {
            try await manager([src], destination: destination).download(DownloadApproval(confirming: src))
        }
    }

    @Test func concurrentDownloadsShareOneTransfer() async throws {
        let body = fakeModelBytes(300_000)
        let hold = FakeEngineLatch()
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body, holdAfter: 100_000, hold: hold)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        let downloads = manager([src], destination: destination)
        async let first = downloads.download(DownloadApproval(confirming: src))
        async let second = downloads.download(DownloadApproval(confirming: src))
        try await Task.sleep(for: .milliseconds(200))
        hold.open()
        let (a, b) = try await (first, second)
        #expect(a == b)
        #expect(try Data(contentsOf: a) == body)
        #expect(server.requests.filter { $0.path == "/q" }.count == 1)
        // A download after install does not touch the installed file.
        let again = try await downloads.download(DownloadApproval(confirming: src))
        #expect(try Data(contentsOf: again) == body)
        #expect(server.requests.filter { $0.path == "/q" }.count == 1)
    }

    @Test func pausingRightAwayDoesNotHang() async throws {
        let body = fakeModelBytes(50_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        for _ in 0..<20 {
            let downloads = manager([src], destination: destination)
            let run = Task { try await downloads.download(DownloadApproval(confirming: src)) }
            await downloads.pause(.minicpm5_15b)
            run.cancel()
            let finished = await withTaskGroup(of: Bool.self) { group in
                group.addTask { _ = try? await run.value; return true }
                group.addTask { try? await Task.sleep(for: .seconds(5)); return false }
                let first = await group.next() ?? false
                group.cancelAll()
                return first
            }
            #expect(finished, "a paused download must return")
            await downloads.discard(.minicpm5_15b)
            try? FileManager.default.removeItem(at: destination.appending(path: src.localFileName))
        }
    }

    @Test func partialFileOfAnotherRevisionStartsOver() async throws {
        let body = fakeModelBytes(80_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        try fakeModelBytes(30_000, seed: 9).write(to: destination.appending(path: src.localFileName + ".part"))
        try Data(String(repeating: "a", count: 64).utf8).write(to: destination.appending(path: src.localFileName + ".part.sha256"))
        let downloads = manager([src], destination: destination)
        #expect(await downloads.state(of: .minicpm5_15b) == .notStarted)
        let url = try await downloads.download(DownloadApproval(confirming: src))
        #expect(try Data(contentsOf: url) == body)
        #expect(server.requests.last?.rangeStart == nil)
    }

    @Test func wrongContentRangeIsRefused() async throws {
        let body = fakeModelBytes(60_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body, rangeStartBias: 10)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(url: server.url("/q"), body: body)
        try body.prefix(20_000).write(to: destination.appending(path: src.localFileName + ".part"))
        try Data(src.sha256.utf8).write(to: destination.appending(path: src.localFileName + ".part.sha256"))
        await #expect(throws: DownloadError.network("the server sent a different part of the file")) {
            try await manager([src], destination: destination).download(DownloadApproval(confirming: src))
        }
    }

    @Test @MainActor func turningOfflineOnPausesARunningDownload() async throws {
        let body = fakeModelBytes(300_000)
        let hold = FakeEngineLatch()
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body, holdAfter: 120_000, hold: hold)])
        let destination = temporaryDirectory()
        defer {
            hold.open()
            try? FileManager.default.removeItem(at: destination)
        }
        let src = source(url: server.url("/q"), body: body)
        let downloads = manager([src], destination: destination)
        let settings = AppSettings(store: InMemorySettingsStore())
        let services = AppServices(engine: AppServices.fakeEngine(), settings: settings,
                                   permissions: FakePermissionBroker(),
                                   modelContainer: try AppModelContainer.inMemory(), downloads: downloads)
        let run = Task { try await downloads.download(DownloadApproval(confirming: src)) }
        let part = destination.appending(path: src.localFileName + ".part")
        let deadline = ContinuousClock.now + .seconds(10)
        while DownloadManager.fileSize(part) < 120_000, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        services.settings.offlineMode = true
        await #expect(throws: CancellationError.self) { _ = try await run.value }
        #expect(await downloads.state(of: .minicpm5_15b) == .paused(receivedBytes: 120_000, totalBytes: 300_000))
        // Back online, nothing restarts on its own.
        services.settings.offlineMode = false
        try await Task.sleep(for: .milliseconds(100))
        #expect(server.requests.count == 1)
    }

    // MARK: Refusals before any request

    @Test func refusalsHappenBeforeTheNetwork() async throws {
        let server = try await LoopbackHTTPServer(routes: [:])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let body = fakeModelBytes(10_000)
        let mini = source(url: server.url("/q"), body: body)
        let swift = source(.swiftQwen4, url: server.url("/d"), body: body)

        await #expect(throws: DownloadError.offline) {
            try await manager([mini], destination: destination, offline: true)
                .download(DownloadApproval(confirming: mini))
        }
        let sixteen = MemoryFit(physicalMemory: 16 << 30)
        await #expect(throws: DownloadError.notOffered(sixteen.notOfferedReason(.swiftQwen4)!)) {
            try await manager([swift], destination: destination, memory: sixteen)
                .download(DownloadApproval(confirming: swift))
        }
        await #expect(throws: DownloadError.insufficientDisk(neededBytes: 10_000 + DownloadManager.diskMarginBytes,
                                                             availableBytes: 5)) {
            try await manager([mini], destination: destination, available: 5)
                .download(DownloadApproval(confirming: mini))
        }
        let other = source(url: server.url("/other"), body: fakeModelBytes(5))
        await #expect(throws: DownloadError.approvalMismatch) {
            try await manager([mini], destination: destination).download(DownloadApproval(confirming: other))
        }
        await #expect(throws: DownloadError.noSource(.swiftQwen4)) {
            try await manager([mini], destination: destination).download(DownloadApproval(confirming: swift))
        }
        #expect(server.requests.isEmpty)
    }

    @Test func productSourcesArePinned() {
        #expect(Set(DownloadSource.product.keys) == Set(AppModel.engineModels))
        for source in DownloadSource.product.values {
            #expect(source.url.scheme == "https")
            #expect(source.url.host() == "huggingface.co")
            #expect(source.url.path().contains("/resolve/\(source.revision)/"))
            #expect(source.sha256.count == 64)
            #expect(source.revision.count == 40)
            #expect(DownloadSource.isAllowed(host: source.url.host(), allowedHosts: DownloadSource.allowedHosts))
            // The engine lists the downloaded file under the same model.
            #expect(EngineCatalogDiscovery.productGGUFFiles[source.localFileName]?.modelID == source.model.modelID)
            for part in source.knownParts {
                // A part can come from its own repository, at a full commit.
                #expect(part.url.scheme == "https" && part.url.host() == "huggingface.co")
                #expect(part.url.path().contains(/\/resolve\/[0-9a-f]{40}\//))
                #expect(part.sha256.count == 64)
                #expect(part.url.path().hasSuffix("/" + part.localFileName))
            }
        }
        #expect(DownloadSource.isAllowed(host: "cas-bridge.xethub.hf.co", allowedHosts: DownloadSource.allowedHosts))
        #expect(!DownloadSource.isAllowed(host: "evilhuggingface.co", allowedHosts: DownloadSource.allowedHosts))
        #expect(DownloadSource.defaultDestination.path.hasSuffix("llm-models/gguf"))
    }
}

@Suite struct ModelsMemoryFitTests {
    @Test func physicalMemoryFloorsApplyBeforeStartingADownload() {
        let expected: [(Int, [AppModel])] = [
            (4, []), (8, [.k2Horizon_3_7b]), (12, [.k2Horizon_3_7b]),
            (16, [.gemma4_12b, .minicpm5_15b, .k2Horizon_3_7b]),
            (24, [.gemma4_12b, .minicpm5_15b, .k2Horizon_3_7b]),
            (32, AppModel.engineModels)
        ]
        for (gib, models) in expected {
            let fit = MemoryFit(physicalMemory: UInt64(gib) << 30)
            #expect(AppModel.engineModels.filter { fit.isOffered($0) } == models)
        }
    }

    @Test func miniCPM5MoEFitsSixteenGigabytesNotEight() {
        let size = DownloadSource.minicpm5_15b.sizeBytes
        #expect(!MemoryFit(physicalMemory: 8 << 30).isOffered(.minicpm5_15b))
        #expect(MemoryFit(physicalMemory: 8 << 30).verdict(for: .minicpm5_15b, sizeBytes: size) == .tooLarge)
        #expect(MemoryFit(physicalMemory: 16 << 30).verdict(for: .minicpm5_15b, sizeBytes: size) == .fits)
        #expect(AppModel.minicpm5_15b.engineLabel == "llama.cpp")
        #expect(AppModel.minicpm5_15b.supportsThinking && !AppModel.minicpm5_15b.supportsImageUnderstanding)
        #expect(AppModel.minicpm5_15b.modelID == EngineProductSlot.minicpm5_15b.modelID)
    }

    @Test func verdictsFollowSize() {
        let eight = MemoryFit(physicalMemory: 8 << 30)
        let gemma = DownloadSource.gemma4_12b.totalBytes
        let swift = DownloadSource.swiftQwen4.totalBytes
        #expect(eight.verdict(for: .gemma4_12b, sizeBytes: gemma) == .tooLarge)
        #expect(eight.verdict(for: .swiftQwen4, sizeBytes: swift) == .tooLarge)
        let thirtyTwo = MemoryFit(physicalMemory: 32 << 30)
        #expect(thirtyTwo.verdict(for: .gemma4_12b, sizeBytes: gemma) == .fits)
        // The 32K context and scratch space can exceed the compact table.
        // The estimate charges those buffers plus the shared main file.
        #expect(thirtyTwo.estimatedResidentBytes(.swiftQwen4, sizeBytes: swift)
                == ProductWeights.swiftQwen4.sizeBytes + (3_440 << 20))
        #expect(thirtyTwo.verdict(for: .swiftQwen4, sizeBytes: swift) == .fits)
        #expect(thirtyTwo.memoryText == "32 GB")
    }
}

@Suite struct ModelsLibraryTests {
    @Test @MainActor func rowsCombineCatalogDownloadsAndMemory() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        // A MiniCPM5 partial file from an earlier session.
        try fakeModelBytes(1_000).write(to: destination.appending(path: DownloadSource.minicpm5_15b.fileName + ".part"))
        try Data(DownloadSource.minicpm5_15b.sha256.utf8)
            .write(to: destination.appending(path: DownloadSource.minicpm5_15b.fileName + ".part.sha256"))
        let downloads = DownloadManager(destination: destination, allowedHosts: [])
        let settings = AppSettings(store: InMemorySettingsStore())
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b]),
                                   downloads: downloads, settings: settings,
                                   memoryFit: MemoryFit(physicalMemory: 32 << 30), chipName: "Apple M1 Max")
        await library.refresh()
        #expect(library.row(for: .gemma4_12b)?.state == .installed)
        #expect(library.row(for: .gemma4_12b)?.badge == "Installed · default")
        guard case .paused(let fraction, 1_000, DownloadSource.minicpm5_15b.sizeBytes)? = library.row(for: .minicpm5_15b)?.state else {
            Issue.record("MiniCPM5 should show its paused partial download"); return
        }
        #expect(fraction > 0 && fraction < 0.001)
        #expect(library.row(for: .minicpm5_15b)?.sizeBytes == DownloadSource.minicpm5_15b.sizeBytes)
        #expect(library.row(for: .minicpm5_15b)?.licence == "Apache 2.0")
        #expect(library.row(for: .maple) == nil)
        #expect(library.row(for: .swiftQwen4)?.state == .downloadable)
        #expect(library.row(for: .swiftQwen4)?.sizeBytes == DownloadSource.swiftQwen4.totalBytes)
        #expect(library.machineSummary == "This Mac: Apple M1 Max, 32 GB memory.")
        #expect(library.downloadSource(for: .minicpm5_15b) == DownloadSource.minicpm5_15b)
    }

    @Test @MainActor func finishedDownloadShowsInstalled() async throws {
        let body = fakeModelBytes(40_000)
        let server = try await LoopbackHTTPServer(routes: ["/q": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let src = source(.minicpm5_15b, url: server.url("/q"), body: body)
        let file = destination.appending(path: src.fileName)
        // The engine discovers MiniCPM5 once its file exists, as the real one does.
        let engine = EngineService(discover: {
            AppServices.fakeCatalog(FileManager.default.fileExists(atPath: file.path) ? [.minicpm5_15b] : [])
        }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [FakeEngineBackend(engine: .llamaCpp)], observer: observer)
        }, physicalMemory: bigMac.physicalMemory)
        let downloads = DownloadManager(destination: destination, sources: [.minicpm5_15b: src], allowedHosts: ["127.0.0.1"],
                                        policy: .init(memoryFit: bigMac), availableBytes: { _ in 1 << 40 },
                                        onInstalled: { _ in await engine.refreshCatalog() })
        let library = ModelLibrary(engine: engine, downloads: downloads,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: bigMac, chipName: nil)
        let follow = Task { await library.run() }
        defer { follow.cancel() }
        await library.refresh()
        #expect(library.row(for: .minicpm5_15b)?.state == .downloadable)
        library.startDownload(DownloadApproval(confirming: src))
        await waitUntil { library.row(for: .minicpm5_15b)?.state == .installed }
        #expect(library.row(for: .minicpm5_15b)?.state == .installed)
    }

    @Test @MainActor func swiftIsNotOfferedOnSixteenGigabytes() async {
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.gemma4_12b]),
                                   downloads: DownloadManager(destination: temporaryDirectory(), allowedHosts: []),
                                   settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: MemoryFit(physicalMemory: 16 << 30), chipName: nil)
        await library.refresh()
        guard case .notOffered = library.row(for: .swiftQwen4)?.state else {
            Issue.record("Swift-Qwen4 must not be offered on 16 GB"); return
        }
        #expect(library.downloadSource(for: .swiftQwen4) == nil)
        #expect(library.machineSummary == "This Mac: 16 GB memory.")
    }
}
