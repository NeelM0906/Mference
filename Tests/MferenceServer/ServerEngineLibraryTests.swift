import Foundation
import Synchronization
import Testing
@testable import Mference
@testable import MferenceEngine
@testable import MferenceServerCore

// Library mode on the engine: the catalog it serves, the swap log, the bridge
// between server and engine types, and the HTTP surface with an engine model
// that is not the server's own session.

private final class Events: Sendable {
    private let lines = Mutex<[String]>([])
    func append(_ line: String) { lines.withLock { $0.append(line) } }
    var all: [String] { lines.withLock { $0 } }
}

/// Appends `release <id>` on deinit: the observable point at which a bridged
/// session's memory is gone.
private final class Sentinel {
    let events: Events
    let id: String
    init(_ events: Events, _ id: String) { self.events = events; self.id = id }
    deinit { events.append("release \(id)") }
}

private actor BridgedModel: ServerLoadedModel {
    nonisolated let chatDialect: ChatDialect = .chatml
    private let sentinel: Sentinel
    private let id: String

    init(_ events: Events, _ id: String) {
        self.sentinel = Sentinel(events, id)
        self.id = id
    }

    func prepare(_ request: ValidatedChatRequest) async throws -> PreparedGeneration {
        if request.messages.first?.content == "too long" {
            throw ServerRequestError.invalid(message: "prompt exceeds the configured context",
                                             param: "messages", code: "context_length_exceeded")
        }
        return PreparedGeneration(request: request, promptIDs: [1, 2, 3])
    }

    func generate(_ prepared: PreparedGeneration,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion {
        onEvent(.content(id))
        var completion = ServerCompletion(
            content: id, toolCalls: [], finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 1, totalTokens: 4, cachedTokens: 2,
                               completionTokensDetails: .init(reasoningTokens: 0, visibleTokens: 1)))
        completion.prefillSeconds = 0.25
        completion.decodeSeconds = 0.5
        return completion
    }
}

private func bridgedLibrary(_ ids: [String], events: Events) -> ServerModelLibrary {
    ServerModelLibrary(ids: ids) { id in
        events.append("load \(id)")
        return BridgedModel(events, id)
    }
}

// MARK: - Catalog

/// GGUF files on disk by directory, for `EngineCatalogDiscovery`. Nothing is
/// read from disk.
private func fakeFileSystem(_ ggufs: [String: [String]]) -> EngineCatalogDiscovery.FileSystem {
    EngineCatalogDiscovery.FileSystem(
        ggufFiles: { directory in
            (ggufs[directory.path] ?? []).map { directory.appendingPathComponent($0) }
        },
        readGGUF: { url in
            let arch: String = switch url.lastPathComponent {
            case ProductWeights.gemmaR4.fileName: "gemma4"
            case ProductWeights.miniCPM15.fileName: "minicpm5_moe"
            case ProductWeights.swiftQwen4.fileName: "qwen4exp"
            case ProductWeights.k2HorizonPareto.fileName: "k2-horizon"
            case ProductWeights.museGlimmerExactQAD.fileName: "muse-glimmer"
            default: "qwen35"
            }
            return EngineGGUFMetadata(architecture: arch, contextLength: 262_144, tensorCount: 10,
                                      nextNTensorCount: 0)
        },
        size: { url in libraryPins.first { $0.fileName == url.lastPathComponent }?.sizeBytes ?? 42 })
}

private let libraryPins = [ProductWeights.gemmaR4, ProductWeights.miniCPM15,
                           ProductWeights.swiftQwen4, ProductWeights.swiftQwen4Table,
                           ProductWeights.swiftQwen4CompactTable, ProductWeights.k2HorizonPareto,
                           ProductWeights.museGlimmerExactQAD]
private let otherGGUF = "Some-Other-Model.Q4_K_M.gguf"
private let libraryGGUFs = ["/models/gguf": libraryPins.map(\.fileName) + [otherGGUF]]

private func servingLibrary(_ arguments: [String] = [],
                            ggufs: [String: [String]] = libraryGGUFs,
                            explicitModel: URL? = nil,
                            backends: [any EngineBackend] = [FakeEngineBackend()]) throws -> ServerModelLibrary {
    ServerModelLibrary.serving(roots: [URL(fileURLWithPath: "/models", isDirectory: true)],
                               explicitModel: explicitModel,
                               arguments: try ServerArguments.parse(arguments),
                               ggufDirectories: [URL(fileURLWithPath: "/models/gguf", isDirectory: true)],
                               fileSystem: fakeFileSystem(ggufs),
                               backends: backends, physicalMemory: 64 << 30)
}

@Suite("Engine catalog for library mode")
struct ServerEngineCatalogTests {
    @Test func theLibraryIsTheSupportedModelsAndNothingElse() throws {
        let library = try servingLibrary()
        let list = library.snapshot.modelList.data
        #expect(list.map(\.id) == EngineProductSlot.shipping.map(\.modelID).sorted())
        #expect(list.map(\.engine) == Array(repeating: "llama.cpp", count: 5))
        #expect(list.map(\.maxModelLen) == Array(repeating: 32_768, count: 5))
        #expect(library.readyDetail == "models=5")
        #expect(library.snapshot.health.model == nil)
        // Another GGUF in the directory is skipped with its reason.
        #expect(library.snapshot.catalog.skipped.contains {
            $0.location.lastPathComponent == otherGGUF && $0.reason.contains("not a supported model")
        })
    }

    /// Swift-Qwen4 is listed once, under its main file, with the size of the
    /// table it runs with. The compact table never appears on its own.
    @Test(arguments: [[ProductWeights.swiftQwen4Table], [ProductWeights.swiftQwen4CompactTable],
                      [ProductWeights.swiftQwen4CompactTable, ProductWeights.swiftQwen4Table]])
    func swiftQwen4IsServedWithEitherTable(_ tables: [ProductWeights.File]) throws {
        let library = try servingLibrary(
            ggufs: ["/models/gguf": tables.map(\.fileName) + [ProductWeights.swiftQwen4.fileName]])
        let catalog = library.snapshot.catalog
        #expect(catalog.models.map(\.id) == [EngineProductSlot.swiftQwen4.modelID] && catalog.skipped.isEmpty)
        #expect(catalog.models.first?.location.lastPathComponent == ProductWeights.swiftQwen4.fileName)
        #expect(catalog.models.first?.sizeBytes
                == ProductWeights.swiftQwen4.sizeBytes + (tables.last?.sizeBytes ?? 0))
        #expect(!library.listing.contains(ProductWeights.swiftQwen4CompactTable.fileName))
    }

    /// The server's flags reach the engine host, and the default backend is
    /// the engine's own `LlamaBackend` (nothing is loaded here).
    @Test func servingPassesTheFlagsAndDefaultsToTheEngineBackend() throws {
        let arguments = try ServerArguments.parse(["--max-context", "8192", "--prompt-cache-mode", "off"])
        let library = ServerModelLibrary.serving(
            roots: [URL(fileURLWithPath: "/models", isDirectory: true)],
            arguments: arguments,
            ggufDirectories: [URL(fileURLWithPath: "/models/gguf", isDirectory: true)],
            fileSystem: fakeFileSystem(libraryGGUFs),
            physicalMemory: 64 << 30)
        #expect(library.host.loadOptions == arguments.engineLoadOptions)
        let list = library.snapshot.modelList.data
        #expect(list.map(\.id) == EngineProductSlot.shipping.map(\.modelID).sorted())
        #expect(list.map(\.maxModelLen) == Array(repeating: 8_192, count: 5))
    }

    @Test func explicitModelIsTheFileServedForItsModel() throws {
        let preferred = URL(fileURLWithPath: "/elsewhere/\(ProductWeights.gemmaR4.fileName)")
        let id = EngineProductSlot.gemma4_12b.modelID
        let library = try servingLibrary(explicitModel: preferred)
        #expect(library.snapshot.descriptor(for: id)?.location.path == preferred.path)
        #expect(library.snapshot.modelList.data.count == 5)
        #expect(try servingLibrary().snapshot.descriptor(for: id)?.location.path
                == "/models/gguf/\(ProductWeights.gemmaR4.fileName)")
    }

    @Test func runtimeFlagsBecomeEngineLoadOptions() throws {
        let options = try ServerArguments.parse([
            "--max-context", "8192", "--prompt-cache-mode", "single-prefix", "--prompt-cache-bytes", "1024",
        ]).engineLoadOptions(environment: [:])
        #expect(options == EngineLoadOptions(ggufMaxContext: 8_192,
                                             promptCacheMode: .singlePrefix,
                                             promptCacheBytes: .bytes(1_024)))
        let plain = try ServerArguments.parse([])
        #expect(plain.engineLoadOptions(environment: [:]) == EngineLoadOptions())
        // The diagnostic MTP switch for validation; anything but "off" is ignored.
        #expect(plain.engineLoadOptions(environment: ["MFERENCE_DRAFT_DECODING": "off"]).draftDecoding == .off)
        #expect(plain.engineLoadOptions(environment: ["MFERENCE_DRAFT_DECODING": "on"]).draftDecoding
                == .automatic)
    }

    @Test func contextIsCappedAtWhatTheModelsRunWith() throws {
        func limit(_ args: [String]) throws -> Int? {
            try ServerArguments.parse(args).engineLoadOptions(environment: [:]).ggufMaxContext
        }
        #expect(try limit([]) == nil)
        #expect(try limit(["--max-context", "8192"]) == 8_192)
        #expect(try limit(["--max-context", "16384"]) == 16_384)
        #expect(try limit(["--max-context", "65536"]) == EngineModelDescriptor.defaultGGUFContext)
        #expect(try limit(["--max-context", "4097"]) == 4_097)
        #expect(try limit(["--max-context", "8192", "--max-context", "max"]) == nil)
    }

    @Test func listingShowsTheEngineColumn() throws {
        let lines = try servingLibrary().listing.split(separator: "\n").map(String.init)
        #expect(lines.first?.hasPrefix("MODEL") == true)
        #expect(lines.first?.contains("ENGINE") == true)
        #expect(lines.count == 6)
        #expect(lines.dropFirst().allSatisfy { $0.contains("llama.cpp") })
        let onlyOthers = try servingLibrary(ggufs: ["/models/gguf": [otherGGUF]])
        #expect(onlyOthers.listing == ServerLibraryListing.emptyListing)
    }
}

// MARK: - Swap log

@Suite("Engine host swap log")
struct ServerHostLogTests {
    @Test func messagesKeepTheServerFormatAndAddTheReleaseLine() {
        #expect(ServerLog.hostEventMessage(.loadStarted(modelID: "a", replacing: nil)) == "swap started to=a")
        #expect(ServerLog.hostEventMessage(.unloadStarted(modelID: "a", reason: .swap(to: "b")))
                == "swap started from=a to=b")
        #expect(ServerLog.hostEventMessage(.unloadFinished(modelID: "a", reason: .swap(to: "b")))
                == "model released model=a reason=swap")
        #expect(ServerLog.hostEventMessage(.loadStarted(modelID: "b", replacing: "a")) == nil)
        #expect(ServerLog.hostEventMessage(.loadFinished(modelID: "b", seconds: 12.34))
                == "swap finished model=b in 12.3s")
        #expect(ServerLog.hostEventMessage(.loadFailed(modelID: "b", message: "boom"))
                == "swap failed model=b error=boom")
        #expect(ServerLog.hostEventMessage(.unloadStarted(modelID: "b", reason: .idle)) == nil)
        #expect(ServerLog.hostEventMessage(.unloadFinished(modelID: "b", reason: .shutdown))
                == "model released model=b reason=shutdown")
    }

    /// The old session is gone and logged as released before the next load
    /// starts.
    @Test func aSwapLogsReleaseBetweenStartAndFinish() async throws {
        let events = Events()
        let host = EngineHost(
            catalog: namedCatalog(["a", "b"]),
            backends: [ServerLoaderBackend { location in
                let id = location.lastPathComponent
                events.append("load \(id)")
                return BridgedModel(events, id)
            }],
            observer: { event in ServerLog.hostEventMessage(event).map(events.append) })
        try await host.load("a")
        try await host.load("b")
        // Durations depend on the machine; compare the lines without them.
        let lines = events.all.map {
            $0.hasPrefix("swap finished") ? $0.components(separatedBy: " in ")[0] : $0
        }
        #expect(lines == [
            "swap started to=a", "load a", "swap finished model=a",
            "swap started from=a to=b", "release a", "model released model=a reason=swap",
            "load b", "swap finished model=b",
        ])
        await host.shutdown()
        #expect(events.all.suffix(2) == ["release b", "model released model=b reason=shutdown"])
    }
}

// MARK: - Bridge

@Suite("Server and engine type bridge")
struct ServerEngineBridgeTests {
    @Test func bridgedSessionKeepsItsTraitsAndRunsUnchanged() async throws {
        let events = Events()
        let backend = ServerLoaderBackend { _ in BridgedModel(events, "a") }
        let descriptor = FakeEngineBackend.descriptor(id: "a")
        let model = try await backend.load(descriptor, options: EngineLoadOptions(ggufMaxContext: 2_048))
        #expect(model.traits.chatDialect == .chatml)
        #expect(model.traits.maxContext == 2_048)

        let request = EngineRequest(messages: [.init(role: .user, content: "hi")],
                                    maximumCompletionTokens: 8)
        let prepared = try await model.prepare(request)
        #expect(prepared.promptTokens == [1, 2, 3])
        let streamed = Events()
        let completion = try await model.generate(prepared) { event in
            if case .content(let text) = event { streamed.append(text) }
        }
        #expect(streamed.all == ["a"])
        #expect(completion.content == "a")
        #expect(completion.usage.cachedPromptTokens == 2)
        #expect(completion.usage.visibleTokens == 1)
        #expect(completion.timings.prefillSeconds == 0.25)

        // Unload drops the session at once.
        await model.unload()
        #expect(events.all == ["release a"])
        await #expect(throws: EngineError.modelUnloaded("a")) { _ = try await model.prepare(request) }
    }

    @Test func bridgedInvalidRequestBecomesAnEngineInvalidRequest() async throws {
        let model = try await ServerLoaderBackend { _ in BridgedModel(Events(), "a") }
            .load(FakeEngineBackend.descriptor(id: "a"), options: EngineLoadOptions())
        await #expect(throws: EngineError.invalidRequest(message: "prompt exceeds the configured context",
                                                        param: "messages",
                                                        code: "context_length_exceeded")) {
            _ = try await model.prepare(EngineRequest(messages: [.init(role: .user, content: "too long")],
                                                      maximumCompletionTokens: 8))
        }
    }

    @Test func engineModelAdapterMapsEventsUsageAndErrors() async throws {
        let call = ParsedToolCall(id: "call_0", name: "get_weather",
                                  arguments: .object(["city": .string("Lisbon")]),
                                  argumentsJSON: #"{"city":"Lisbon"}"#)
        let backend = FakeEngineBackend(defaultScript: FakeEngineScript(
            events: [.reasoning("think"), .content("Hi"), .toolCall(call)]))
        let model = try await backend.load(FakeEngineBackend.descriptor(id: "m", contextLength: 64),
                                           options: EngineLoadOptions(ggufMaxContext: 64))
        let adapter = EngineModelAdapter(model: model)
        #expect(adapter.chatDialect == .chatml)

        let request = ValidatedChatRequest(messages: [.init(role: .user, content: "hello there")],
                                           tools: [], stream: true, includeUsage: true,
                                           generationConfig: .defaults, maximumCompletionTokens: 16)
        let prepared = try await adapter.prepare(request)
        #expect(prepared.promptIDs.count == 3)
        let streamed = Events()
        let completion = try await adapter.generate(prepared) { event in
            switch event {
            case .reasoning(let text): streamed.append("r:\(text)")
            case .content(let text): streamed.append("c:\(text)")
            case .toolCall(let call): streamed.append("t:\(call.name)")
            }
        }
        #expect(streamed.all == ["r:think", "c:Hi", "t:get_weather"])
        #expect(completion.finishReason == "tool_calls")
        #expect(completion.reasoningContent == "think")
        #expect(completion.toolCalls == [call])
        #expect(completion.usage.promptTokens == 3)
        #expect(completion.usage.completionTokens == 3)
        // No reasoning count from the backend: no invented details object.
        #expect(completion.usage.completionTokensDetails == nil)

        let long = ValidatedChatRequest(
            messages: [.init(role: .user, content: Array(repeating: "w", count: 80).joined(separator: " "))],
            tools: [], stream: false, includeUsage: false,
            generationConfig: .defaults, maximumCompletionTokens: 16)
        await #expect(throws: ServerRequestError.invalid(message: "prompt exceeds the configured context",
                                                        param: "messages",
                                                        code: "context_length_exceeded")) {
            _ = try await adapter.prepare(long)
        }
    }

    @Test func engineErrorsMapToTheServersErrors() {
        #expect(serverError(EngineError.unknownModel("x")) as? ServerRequestError == .unknownModel)
        #expect(serverError(EngineError.queueFull) as? ServerRequestError == .queueFull)
        #expect(serverError(EngineError.modelNotRunnable(id: "x", reason: "why")) as? ServerRequestError
                == .invalid(message: "why", param: "model", code: "model_not_runnable"))
        #expect(serverError(EngineError.shuttingDown) is CancellationError)
        let declined = serverError(LlamaBackendError.memoryUnavailable) as? ServerRequestError
        #expect(declined?.envelope.error.code == "insufficient_memory")
        #expect(declined?.envelope.error.message.contains("memory") == true)
        struct Other: Error {}
        #expect(serverError(Other()) is Other)
    }
}

// MARK: - Library and HTTP

@Suite("Library mode on the engine host", .serialized)
struct ServerEngineLibraryTests {
    @Test func shutdownReleasesTheResidentModel() async throws {
        let events = Events()
        let library = bridgedLibrary(["a"], events: events)
        _ = try await library.resolve(modelID: "a")
        #expect(library.loadedModelID == "a")
        await library.shutdown()
        #expect(events.all == ["load a", "release a"])
        #expect(library.snapshot.health.model == nil)
        await #expect(throws: CancellationError.self) { _ = try await library.resolve(modelID: "a") }
    }

    @Test func preloadByFile() async throws {
        let journal = FakeEngineJournal()
        let library = try servingLibrary(backends: [FakeEngineBackend(journal: journal)])
        let swift = "/models/gguf/\(ProductWeights.swiftQwen4.fileName)"
        try await library.preload(file: URL(fileURLWithPath: swift))
        #expect(journal.entries == [.loadStarted(EngineProductSlot.swiftQwen4.modelID),
                                    .loadFinished(EngineProductSlot.swiftQwen4.modelID)])
        await #expect(throws: ServerArgumentError.self) {
            try await library.preload(file: URL(fileURLWithPath: "/elsewhere/c.gguf"))
        }
    }

    /// `--model` naming a file that is not a supported model fails with the
    /// catalog's reason.
    @Test func preloadOfADeclinedFileSaysWhy() async throws {
        let declined = URL(fileURLWithPath: "/models/gguf/\(otherGGUF)")
        let library = try servingLibrary(explicitModel: declined)
        do {
            try await library.preload(file: declined)
            Issue.record("preload of a declined file succeeded")
        } catch let error as ServerArgumentError {
            #expect(String(describing: error).contains("not a supported model"))
        }
    }

    /// Production library mode end to end over HTTP, with a scripted engine
    /// backend. A supported model is served through the
    /// engine adapter, a declined file is a 400 that says why, and the
    /// listing names only supported models.
    @Test func productCatalogOverDiscoveryServesAndDeclines() async throws {
        let journal = FakeEngineJournal()
        let library = try servingLibrary(
            backends: [FakeEngineBackend(journal: journal, defaultScript: FakeEngineScript(events: [.content("gemma")]))])
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        func post(_ model: String) async throws -> (Int, String) {
            var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = Data(#"{"model":"\#(model)","messages":[{"role":"user","content":"hi"}]}"#.utf8)
            let (data, response) = try await URLSession.shared.data(for: request)
            return ((response as? HTTPURLResponse)?.statusCode ?? 0, String(decoding: data, as: UTF8.self))
        }
        let listing = String(decoding: try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0, as: UTF8.self)
        #expect(listing.contains(#""id":"gemma4-12b-mference-v2-r4-q4_k_m""#))
        #expect(!listing.contains("some-other-model"))

        let (declinedStatus, declinedBody) = try await post("some-other-model.q4_k_m")
        #expect(declinedStatus == 400, "\(declinedBody)")
        #expect(declinedBody.contains("model_not_runnable"))
        #expect(journal.entries.isEmpty)

        let (servedStatus, servedBody) = try await post("gemma4-12b-mference-v2-r4-q4_k_m")
        #expect(servedStatus == 200, "\(servedBody)")
        #expect(servedBody.contains(#""content":"gemma""#))
        try await server.shutdown()
        #expect(journal.maxLiveModels == 1)
        #expect(journal.entries.contains(.unloaded("gemma4-12b-mference-v2-r4-q4_k_m")))
    }

    @Test func modelsCarryTheEngineAndAnEngineModelServesChat() async throws {
        let catalog = EngineCatalog(models: [
            FakeEngineBackend.descriptor(id: "short", contextLength: 1_024),
            FakeEngineBackend.descriptor(id: "gguf", contextLength: 65_536),
        ], skipped: [EngineCatalogSkip(location: URL(fileURLWithPath: "/m/other"),
                                       reason: "not offered", modelID: "other")])
        let library = ServerModelLibrary(
            catalog: catalog,
            backends: [FakeEngineBackend(defaultScript: FakeEngineScript(events: [.content("q")]))],
            loadOptions: EngineLoadOptions(ggufMaxContext: 2_048))
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let listing = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0
        let object = try #require(JSONSerialization.jsonObject(with: listing) as? [String: Any])
        let models = try #require(object["data"] as? [[String: Any]])
        #expect(models.map { $0["id"] as? String } == ["gguf", "short"])
        #expect(models.map { $0["engine"] as? String } == ["llama.cpp", "llama.cpp"])
        // The requested limit, or the model's own when that is lower.
        #expect(models.map { $0["max_model_len"] as? Int } == [2_048, 1_024])

        for stream in [false, true] {
            var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = Data(#"{"model":"gguf","stream":\#(stream),"messages":[{"role":"user","content":"hi"}]}"#.utf8)
            let (data, response) = try await URLSession.shared.data(for: request)
            let text = String(decoding: data, as: UTF8.self)
            #expect((response as? HTTPURLResponse)?.statusCode == 200, "\(text)")
            #expect(text.contains(#""content":"q""#))
            #expect(text.contains(#""model":"gguf""#))
        }
        #expect(library.snapshot.health.model == "gguf")

        var declined = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        declined.httpMethod = "POST"
        declined.setValue("application/json", forHTTPHeaderField: "content-type")
        declined.httpBody = Data(#"{"model":"other","messages":[{"role":"user","content":"hi"}]}"#.utf8)
        let (data, response) = try await URLSession.shared.data(for: declined)
        #expect((response as? HTTPURLResponse)?.statusCode == 400)
        #expect(String(decoding: data, as: UTF8.self).contains("model_not_runnable"))

        // A tool call in the history whose arguments are not JSON is the
        // client's mistake, not the server's.
        for arguments in ["{", "[]"] {
            var malformed = declined
            malformed.httpBody = try JSONSerialization.data(withJSONObject: [
                "model": "gguf",
                "messages": [
                    ["role": "user", "content": "hi"],
                    ["role": "assistant", "content": "", "tool_calls": [
                        ["id": "call_1", "type": "function",
                         "function": ["name": "look", "arguments": arguments]],
                    ]],
                    ["role": "tool", "tool_call_id": "call_1", "content": "ok"],
                ],
            ] as [String: Any])
            let (body, reply) = try await URLSession.shared.data(for: malformed)
            let text = String(decoding: body, as: UTF8.self)
            #expect((reply as? HTTPURLResponse)?.statusCode == 400, "\(text)")
            #expect(text.contains(#""code":"invalid_tool_arguments""#), "\(text)")
        }

        try await server.shutdown()
        #expect(library.snapshot.health.model == nil)
    }
}
