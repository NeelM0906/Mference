import Foundation
import Synchronization
import Testing
@testable import Mference
import MferenceEngine
@testable import MferenceServerCore

// MARK: - Fakes

/// Records model lifecycle across loads, so a test can assert that the resident
/// model was released *before* its replacement was loaded rather than after.
private final class LibraryEventLog: Sendable {
    private let entries = Mutex<[String]>([])

    func append(_ event: String) {
        entries.withLock { $0.append(event) }
    }

    var events: [String] {
        entries.withLock { $0 }
    }
}

/// Appends `release <id>` when the model that owns it is deallocated. The
/// library drops its reference before it starts the next load, so the deinit
/// is the observable release point.
private final class ReleaseSentinel {
    private let log: LibraryEventLog
    private let modelID: String

    init(log: LibraryEventLog, modelID: String) {
        self.log = log
        self.modelID = modelID
    }

    deinit { log.append("release \(modelID)") }
}

private actor FakeLibraryModel: ServerLoadedModel {
    nonisolated let chatDialect: ChatDialect
    private let modelID: String
    private let sentinel: ReleaseSentinel
    private let beforeGenerate: @Sendable () async -> Void

    init(modelID: String,
         chatDialect: ChatDialect,
         log: LibraryEventLog,
         beforeGenerate: @escaping @Sendable () async -> Void = {}) {
        self.modelID = modelID
        self.chatDialect = chatDialect
        self.sentinel = ReleaseSentinel(log: log, modelID: modelID)
        self.beforeGenerate = beforeGenerate
    }

    func generate(
        _ prepared: PreparedGeneration,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        await beforeGenerate()
        onEvent(.content(modelID))
        return ServerCompletion(
            content: modelID,
            toolCalls: [],
            finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4))
    }
}

/// Library whose loads are instant and recorded.
private func makeLibrary(
    _ ids: [String],
    log: LibraryEventLog,
    maxContext: Int? = nil,
    beforeLoad: @escaping @Sendable () async -> Void = {},
    beforeGenerate: @escaping @Sendable (String) async -> Void = { _ in }
) -> ServerModelLibrary {
    ServerModelLibrary(ids: ids, maxContext: maxContext) { modelID in
        await beforeLoad()
        log.append("load \(modelID)")
        return FakeLibraryModel(modelID: modelID,
                                chatDialect: .chatml,
                                log: log,
                                beforeGenerate: { await beforeGenerate(modelID) })
    }
}

// MARK: - Library actor

@Suite("Model library swapping", .serialized)
struct ServerModelLibrarySwapTests {
    @Test func firstResolveLoadsLazilyAndTheSecondReusesIt() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(
            ["alpha"],
            log: log)
        #expect(library.snapshot.health.status == "ok")
        #expect(library.snapshot.health.model == nil)

        _ = try await library.resolve(modelID: "alpha")
        _ = try await library.resolve(modelID: "alpha")
        #expect(log.events == ["load alpha"])
        #expect(library.snapshot.health.model == "alpha")
    }

    /// The hard rule: the resident model is released before the replacement is
    /// loaded, so peak memory is one model rather than two, and no second
    /// model process is ever involved.
    @Test func residentModelIsReleasedBeforeTheReplacementLoads() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(
            ["alpha", "beta"],
            log: log)
        _ = try await library.resolve(modelID: "alpha")
        _ = try await library.resolve(modelID: "beta")
        #expect(log.events == ["load alpha", "release alpha", "load beta"])
    }

    @Test func unknownModelIsRejectedWithoutLoading() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(
            ["alpha"],
            log: log)
        await #expect(throws: ServerRequestError.unknownModel) {
            _ = try await library.resolve(modelID: "not-installed")
        }
        #expect(log.events.isEmpty)
    }

    /// `/health` has to stay answerable while a load holds the library, because
    /// reading a large model can take a while.
    @Test func healthReportsLoadingWhileASwapIsInFlight() async throws {
        let log = LibraryEventLog()
        let gate = LoadGate()
        let library = makeLibrary(
            ["alpha"],
            log: log,
            beforeLoad: { await gate.wait() })

        async let resolved: Void = {
            _ = try await library.resolve(modelID: "alpha")
        }()
        await gate.waitUntilEntered()
        let loading = library.snapshot.health
        #expect(loading.status == "loading")
        #expect(loading.model == "alpha")

        await gate.open()
        try await resolved
        #expect(library.snapshot.health.status == "ok")
        #expect(library.snapshot.health.model == "alpha")
    }

    /// A load that fails leaves nothing resident and nothing half-registered,
    /// so the next request can try again rather than inheriting a broken state.
    @Test func failedLoadLeavesNoResidentModel() async throws {
        struct LoadFailure: Error {}
        let attempts = Mutex(0)
        let log = LibraryEventLog()
        let library = ServerModelLibrary(ids: ["alpha"]) { modelID in
            let attempt = attempts.withLock { value -> Int in
                value += 1
                return value
            }
            if attempt == 1 { throw LoadFailure() }
            return FakeLibraryModel(modelID: modelID,
                                    chatDialect: .chatml,
                                    log: log)
        }
        await #expect(throws: LoadFailure.self) {
            _ = try await library.resolve(modelID: "alpha")
        }
        #expect(library.snapshot.health.status == "ok")
        #expect(library.snapshot.health.model == nil)

        let recovered = try await library.resolve(modelID: "alpha")
        #expect(recovered.modelID == "alpha")
        #expect(library.snapshot.health.model == "alpha")
    }
}

/// Parks a fake load until the test releases it.
private actor LoadGate {
    private var entered = false
    private var opened = false
    private var enteredWaiters: [CheckedContinuation<Void, Never>] = []
    private var openWaiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        entered = true
        for waiter in enteredWaiters { waiter.resume() }
        enteredWaiters.removeAll()
        guard !opened else { return }
        await withCheckedContinuation { openWaiters.append($0) }
    }

    func waitUntilEntered() async {
        guard !entered else { return }
        await withCheckedContinuation { enteredWaiters.append($0) }
    }

    func open() {
        opened = true
        for waiter in openWaiters { waiter.resume() }
        openWaiters.removeAll()
    }
}

// MARK: - Arguments

@Suite("Library arguments")
struct ServerLibraryArgumentTests {
    /// Without `--library` the default roots are scanned, and nothing is
    /// required: the first request loads the model it names.
    @Test func noArgumentsMeansTheDefaultRoots() throws {
        let plain = try ServerArguments.parse([])
        #expect(plain.library == ServerLibraryOption(roots: [], includesDefaultRoots: true))
        #expect(plain.model == nil)
        #expect(try ServerArguments.parse(["--library", "/a"]).library
                == ServerLibraryOption(roots: ["/a"], includesDefaultRoots: false))
    }

    /// Bare `--library` means the default library roots; it must not swallow the
    /// flag that follows it.
    @Test func bareLibraryRequestsDefaultRootsWithoutEatingTheNextFlag() throws {
        let arguments = try ServerArguments.parse(["--library", "--port", "9001"])
        let library = arguments.library
        #expect(library.includesDefaultRoots)
        #expect(library.roots.isEmpty)
        #expect(arguments.port == 9001)
        #expect(arguments.model == nil)
    }

    @Test func bareLibraryAtTheEndOfTheArgumentListIsAccepted() throws {
        let arguments = try ServerArguments.parse(["--library"])
        let library = arguments.library
        #expect(library.includesDefaultRoots)
    }

    @Test func libraryRootsRepeatAndCombineWithTheDefaults() throws {
        let arguments = try ServerArguments.parse([
            "--library", "/a",
            "--library", "/b",
            "--library",
        ])
        let library = arguments.library
        #expect(library.roots == ["/a", "/b"])
        #expect(library.includesDefaultRoots)
        let resolved = library.resolvedRoots(
            currentDirectoryURL: URL(fileURLWithPath: "/cwd", isDirectory: true),
            defaultRoots: { [URL(fileURLWithPath: "/defaults", isDirectory: true)] })
        #expect(resolved.map(\.path) == ["/a", "/b", "/defaults"])
    }

    @Test func relativeLibraryRootsResolveAgainstTheWorkingDirectory() throws {
        let arguments = try ServerArguments.parse(["--library", "scratch"])
        let library = arguments.library
        let resolved = library.resolvedRoots(
            currentDirectoryURL: URL(fileURLWithPath: "/checkout", isDirectory: true),
            defaultRoots: { [] })
        #expect(resolved.map(\.path) == ["/checkout/scratch"])
    }

    @Test func duplicateRootsAreScannedOnce() throws {
        let arguments = try ServerArguments.parse([
            "--library", "/a",
            "--library", "/a",
        ])
        let library = arguments.library
        #expect(library.resolvedRoots(defaultRoots: { [] }).map(\.path) == ["/a"])
    }

    /// `--model` names the file to load at startup.
    @Test func modelIsAcceptedWithAndWithoutLibrary() throws {
        for prefix in [[], ["--library", "/a"]] {
            let arguments = try ServerArguments.parse(prefix + ["--model", "/a/model.gguf"])
            #expect(arguments.model == "/a/model.gguf")
        }
    }

    /// The flags of the retired native engine and of single-model mode are
    /// unknown, not silently ignored.
    @Test(arguments: ["--catalog", "--model-id", "--kv-reserve", "--shadow-budget", "--prefill-chunk", "--verify"])
    func removedFlagsAreRefused(flag: String) {
        #expect(throws: ServerArgumentError.self) { _ = try ServerArguments.parse([flag, "1"]) }
        #expect(!ServerArguments.usage.contains(flag + " "))
    }

    @Test func emptyLibraryRootIsRejected() throws {
        #expect(throws: ServerArgumentError.self) {
            try ServerArguments.parse(["--library", ""])
        }
    }

    @Test func usageDocumentsLibraryMode() {
        #expect(ServerArguments.usage.contains("--library"))
        #expect(ServerArguments.usage.contains("Mference.libraryRoot"))
    }
}

// MARK: - HTTP surface

@Suite("Library mode HTTP", .serialized)
struct LibraryHTTPServerTests {
    private func post(port: Int, body: String) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(body.utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        return (data, response as! HTTPURLResponse)
    }

    @Test func modelsListsEveryCatalogModel() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(
            ["alpha", "beta"],
            log: log)
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let data = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let models = try #require(object["data"] as? [[String: Any]])
        #expect(models.compactMap { $0["id"] as? String } == ["alpha", "beta"])
        // Listing must not load anything.
        #expect(log.events.isEmpty)

        try await server.shutdown()
    }

    /// `max_model_len` (vLLM's field) is the context each model runs with:
    /// the configured length, or 32,768 with none, and never past the
    /// model's own.
    @Test func modelsReportTheContextEachModelRunsWith() {
        func lengths(_ maxContext: Int?) -> [Int] {
            let models = [FakeEngineBackend.descriptor(id: "long", contextLength: 262_144),
                          FakeEngineBackend.descriptor(id: "short", contextLength: 8_192)]
            let library = ServerModelLibrary(
                catalog: EngineCatalog(models: models), backends: [FakeEngineBackend()],
                loadOptions: EngineLoadOptions(ggufMaxContext: maxContext))
            return library.snapshot.modelList.data.map(\.maxModelLen)
        }
        #expect(lengths(nil) == [32_768, 8_192])
        #expect(lengths(16_384) == [16_384, 8_192])
    }

    /// The listing comes from the startup catalog, so it answers while a load
    /// holds the library and loads nothing itself.
    @Test func modelsAnswerWhileALoadIsInFlight() async throws {
        let log = LibraryEventLog()
        let gate = LoadGate()
        let library = makeLibrary(["alpha"], log: log,
                                  beforeLoad: { await gate.wait() })
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        async let resolved: Void = {
            _ = try await library.resolve(modelID: "alpha")
        }()
        await gate.waitUntilEntered()

        let data = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0
        #expect(String(decoding: data, as: UTF8.self).contains(#""max_model_len":32768"#))
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let models = try #require(object["data"] as? [[String: Any]])
        #expect(models.first?["max_model_len"] as? Int == 32_768)
        #expect(log.events.isEmpty, "the parked load is the only one and has not finished")

        await gate.open()
        try await resolved
        try await server.shutdown()
    }

    /// The unknown-model envelope is the one single-model mode already returns,
    /// and it still arrives as a real `404` because the check needs no load.
    @Test func unknownModelReturnsTheUnchanged404Envelope() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(["alpha"], log: log)
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let (data, response) = try await post(
            port: port,
            body: #"{"model":"missing","messages":[{"role":"user","content":"hi"}]}"#)
        #expect(response.statusCode == 404)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains("model_not_found"))
        #expect(text.contains("requested model is not available"))
        #expect(log.events.isEmpty)

        try await server.shutdown()
    }

    /// Health stays answerable while a request is blocked on a load, and
    /// reports the model it is loading.
    @Test func healthReportsLoadingWhileARequestWaitsForASwap() async throws {
        let log = LibraryEventLog()
        let gate = LoadGate()
        let library = makeLibrary(["alpha"],
                                  log: log,
                                  beforeLoad: { await gate.wait() })
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        async let completion = post(
            port: port,
            body: #"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#)
        await gate.waitUntilEntered()
        let health = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!).0
        let object = try #require(JSONSerialization.jsonObject(with: health) as? [String: Any])
        #expect(object["status"] as? String == "loading")
        #expect(object["model"] as? String == "alpha")

        await gate.open()
        let (_, response) = try await completion
        #expect(response.statusCode == 200)

        let settled = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!).0
        let settledObject = try #require(
            JSONSerialization.jsonObject(with: settled) as? [String: Any])
        #expect(settledObject["status"] as? String == "ok")
        #expect(settledObject["model"] as? String == "alpha")

        try await server.shutdown()
    }

    /// A request naming a model that is not resident swaps in place: the old
    /// model is released, the new one loaded, and the response names the model
    /// that actually answered.
    @Test func completionForAnotherModelSwapsInPlace() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(
            ["alpha", "beta"],
            log: log)
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        for model in ["alpha", "beta"] {
            let (data, response) = try await post(
                port: port,
                body: #"{"model":"\#(model)","messages":[{"role":"user","content":"hi"}]}"#)
            #expect(response.statusCode == 200)
            let object = try #require(
                JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect(object["model"] as? String == model)
            let choices = try #require(object["choices"] as? [[String: Any]])
            let message = try #require(choices[0]["message"] as? [String: Any])
            #expect(message["content"] as? String == model)
        }
        #expect(log.events == ["load alpha", "release alpha", "load beta"])

        try await server.shutdown()
    }

    @Test func streamingCompletionNamesTheResolvedModel() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(["alpha"], log: log)
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let (data, response) = try await post(port: port, body: #"""
        {"model":"alpha","messages":[{"role":"user","content":"hi"}],
         "stream":true,"stream_options":{"include_usage":true}}
        """#)
        #expect(response.statusCode == 200)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains(#""model":"alpha""#))
        #expect(text.contains(#""content":"alpha""#))
        #expect(text.contains(#""finish_reason":"stop""#))
        #expect(text.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    /// Validation runs against the dialect of the model that was swapped in, so
    /// an unsupported parameter is still a `400` for a request that did not
    /// have to queue.
    @Test func unsupportedParameterStillReturns400() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(["alpha"], log: log)
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let (data, response) = try await post(
            port: port,
            body: #"{"model":"alpha","messages":[{"role":"user","content":"hi"}],"n":2}"#)
        #expect(response.statusCode == 400)
        #expect(String(decoding: data, as: UTF8.self).contains("only n=1 is supported"))

        try await server.shutdown()
    }

    @Test func malformedBodyStillReturns400WithoutTouchingTheLibrary() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(["alpha"], log: log)
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let (data, response) = try await post(port: port, body: "{not json")
        #expect(response.statusCode == 400)
        #expect(String(decoding: data, as: UTF8.self).contains("invalid_json"))
        #expect(log.events.isEmpty)

        try await server.shutdown()
    }

    /// The sequencing claim: a request that needs a different model does not
    /// unload anything while a generation is still running. The swap happens
    /// inside the requesting turn, so the in-flight generation and everything
    /// already queued ahead of it finish on the old model first.
    @Test func swapWaitsForTheRunningGenerationToDrain() async throws {
        let log = LibraryEventLog()
        let generation = LoadGate()
        let library = makeLibrary(
            ["alpha", "beta"],
            log: log,
            beforeGenerate: { modelID in
                guard modelID == "alpha" else { return }
                await generation.wait()
            })
        let server = MferenceHTTPServer(library: library, queueLimit: 4)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        async let running = post(
            port: port,
            body: #"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#)
        await generation.waitUntilEntered()

        async let queued = post(
            port: port,
            body: #"{"model":"beta","messages":[{"role":"user","content":"hi"}]}"#)
        // Wait until the beta request is actually queued behind alpha, so the
        // assertion below is about a real pending swap rather than a request
        // that has not arrived yet.
        var waited = 0
        while await server.queuedRequestCount == 0, waited < 200 {
            try await Task.sleep(for: .milliseconds(10))
            waited += 1
        }
        #expect(await server.queuedRequestCount == 1)
        // alpha is mid-generation: nothing has been released or loaded for beta.
        #expect(log.events == ["load alpha"])

        await generation.open()
        let (_, runningResponse) = try await running
        let (queuedData, queuedResponse) = try await queued
        #expect(runningResponse.statusCode == 200)
        #expect(queuedResponse.statusCode == 200)
        let object = try #require(
            JSONSerialization.jsonObject(with: queuedData) as? [String: Any])
        #expect(object["model"] as? String == "beta")
        #expect(log.events == ["load alpha", "release alpha", "load beta"])

        try await server.shutdown()
    }

    /// A queued *streaming* request has already had `200` and the SSE head
    /// committed by the time its turn comes, so a validation failure is
    /// reported in-band — the mechanism `docs/OPENAI_SERVER.md` describes for
    /// post-commit failures — rather than as a status it can no longer send.
    @Test func queuedStreamingRequestReportsValidationFailureInBand() async throws {
        let log = LibraryEventLog()
        let generation = LoadGate()
        let library = makeLibrary(
            ["alpha"],
            log: log,
            beforeGenerate: { _ in await generation.wait() })
        let server = MferenceHTTPServer(library: library, queueLimit: 4)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        async let running = post(
            port: port,
            body: #"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#)
        await generation.waitUntilEntered()

        async let rejected = post(port: port, body: #"""
        {"model":"alpha","messages":[{"role":"user","content":"hi"}],"stream":true,"n":2}
        """#)
        var waited = 0
        while await server.queuedRequestCount == 0, waited < 200 {
            try await Task.sleep(for: .milliseconds(10))
            waited += 1
        }
        await generation.open()

        _ = try await running
        let (data, response) = try await rejected
        #expect(response.statusCode == 200)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains("only n=1 is supported"))
        #expect(text.hasSuffix("data: [DONE]\n\n"))

        try await server.shutdown()
    }

    /// A preloaded model is resident before the first request, so that request
    /// pays no load at all.
    @Test func preloadedModelServesTheFirstRequestWithoutLoading() async throws {
        let log = LibraryEventLog()
        let library = makeLibrary(
            ["alpha", "beta"],
            log: log)
        try await library.preload(modelID: "beta")
        #expect(log.events == ["load beta"])

        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        let (_, response) = try await post(
            port: port,
            body: #"{"model":"beta","messages":[{"role":"user","content":"hi"}]}"#)
        #expect(response.statusCode == 200)
        #expect(log.events == ["load beta"])

        try await server.shutdown()
    }
}
