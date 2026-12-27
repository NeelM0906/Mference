import Foundation
import Testing
import MferenceEngine
@testable import MferenceServerCore

// MARK: - --list-models

@Suite("--list-models arguments")
struct ServerListModelsArgumentTests {
    @Test func listModelsIsOffByDefault() throws {
        #expect(try ServerArguments.parse([]).listModels == false)
        #expect(try ServerArguments.parse(["--library"]).listModels == false)
    }

    @Test func listModelsIsAcceptedWithAndWithoutLibrary() throws {
        #expect(try ServerArguments.parse(["--list-models"]).listModels)
        #expect(try ServerArguments.parse(["--library", "--list-models"]).listModels)
        let withRoot = try ServerArguments.parse(["--library", "/a", "--list-models"])
        #expect(withRoot.listModels)
        #expect(withRoot.library.roots == ["/a"])
    }

    /// It takes no value, so the flag after it must survive — the same hazard
    /// bare `--library` has.
    @Test func listModelsDoesNotEatTheNextFlag() throws {
        let arguments = try ServerArguments.parse([
            "--library", "--list-models", "--port", "9100",
        ])
        #expect(arguments.listModels)
        #expect(arguments.port == 9100)
    }

    @Test func usageDocumentsListModels() {
        #expect(ServerArguments.usage.contains("--list-models"))
    }
}

// MARK: - Listing text

@Suite("Library listing")
struct ServerLibraryListingTests {
    private func model(_ product: EngineProductSlot, bytes: UInt64, path: String) -> EngineModelDescriptor {
        EngineModelDescriptor(
            id: product.modelID, displayName: product.modelID, engine: .llamaCpp,
            format: .gguf(EngineGGUFMetadata(architecture: "fake", contextLength: 32_768,
                                             tensorCount: 0, nextNTensorCount: 0)),
            location: URL(fileURLWithPath: path), sizeBytes: bytes, contextLength: 32_768, product: product)
    }

    @Test func emptyLibraryPrintsTheEmptySentinelAlone() {
        let text = ServerLibraryListing.text(for: .empty)
        #expect(text == ServerLibraryListing.emptyListing)
        #expect(!text.contains("\n"))
    }

    /// Header, one row per model, catalog order, and columns that line up.
    @Test func listingIsAHeaderAndOneRowPerModelInCatalogOrder() {
        let text = ServerLibraryListing.text(for: EngineCatalog(models: [
            model(.gemma4_12b, bytes: 7_381_377_792, path: "/roots/gemma.gguf"),
            model(.swiftQwen4, bytes: 25_540_333_728, path: "/roots/swift.gguf"),
        ]))
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        #expect(lines.count == 3)
        #expect(lines[0].hasPrefix("MODEL"))
        #expect(lines[0].contains("ENGINE"))
        #expect(lines[0].contains("BYTES"))
        #expect(lines[0].hasSuffix("PATH"))
        #expect(lines[1].hasPrefix(EngineProductSlot.gemma4_12b.modelID))
        #expect(lines[2].hasPrefix(EngineProductSlot.swiftQwen4.modelID))
        #expect(lines[1].contains("  llama.cpp  "))
        #expect(lines[1].contains("7381377792"))
        #expect(lines[1].hasSuffix("/roots/gemma.gguf"))
        #expect(lines[2].hasSuffix("/roots/swift.gguf"))
        // Every row starts its PATH column at the same offset.
        let pathColumns = lines.map { line -> Int in
            line.distance(from: line.startIndex,
                          to: line.range(of: "PATH")?.lowerBound
                              ?? line.range(of: "/roots")!.lowerBound)
        }
        #expect(Set(pathColumns).count == 1)
    }

    /// An unknown size must not be reported as a zero-byte file.
    @Test func unknownSizePrintsADashNotZero() throws {
        let text = ServerLibraryListing.text(for: EngineCatalog(models: [
            model(.gemma4_12b, bytes: 0, path: "/roots/gemma.gguf"),
        ]))
        let row = try #require(text.split(separator: "\n").last)
        #expect(row.contains(" -  "))
        #expect(!row.contains(" 0 "))
    }
}

// MARK: - Default roots without the app

@Suite("Default library roots")
struct ServerLibraryDefaultRootsTests {
    private func defaults() -> UserDefaults {
        UserDefaults(suiteName: "mference-server-tests-\(UUID().uuidString)")!
    }

    @Test func homeModelLibraryIsScannedWithoutACheckout() {
        let roots = EngineCatalogDiscovery.defaultRoots(
            userDefaults: defaults(), environment: [:], executableURL: nil,
            currentDirectoryURL: URL(fileURLWithPath: "/not-a-checkout"),
            applicationSupportURL: nil, fileExists: { _ in false })
        #expect(roots.map(\.path) == [FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("llm-models").standardizedFileURL.path])
    }

    /// The checkout is recognized by `Package.swift` beside the runtime and
    /// server source trees. `Sources/MferenceApp` is absent here on purpose:
    /// the Mac app is gone, and `scratch/` must still be scanned without it.
    @Test func scratchIsFoundWithNoAppSourcesOnDisk() {
        let present: Set<String> = [
            "/checkout/Package.swift",
            "/checkout/Sources/Mference",
            "/checkout/Sources/MferenceServer",
        ]
        let roots = EngineCatalogDiscovery.defaultRoots(
            userDefaults: defaults(),
            environment: [:],
            executableURL: URL(fileURLWithPath: "/checkout/.build/release/MferenceServer"),
            currentDirectoryURL: URL(fileURLWithPath: "/elsewhere", isDirectory: true),
            applicationSupportURL: nil,
            homeDirectoryURL: URL(fileURLWithPath: "/Users/library user"),
            fileExists: { present.contains($0) })
        #expect(roots.map(\.path) == ["/Users/library user/llm-models", "/checkout/scratch"])
    }

    /// The old marker — `Package.swift` plus the app's Mac sources — is not
    /// enough on its own, so nothing can quietly start depending on the app
    /// tree being present again.
    @Test func appSourcesAloneDoNotIdentifyACheckout() {
        let present: Set<String> = [
            "/checkout/Package.swift",
            "/checkout/Sources/MferenceApp/Mac",
        ]
        let roots = EngineCatalogDiscovery.defaultRoots(
            userDefaults: defaults(),
            environment: [:],
            executableURL: URL(fileURLWithPath: "/checkout/.build/release/MferenceServer"),
            currentDirectoryURL: URL(fileURLWithPath: "/checkout", isDirectory: true),
            applicationSupportURL: nil,
            homeDirectoryURL: URL(fileURLWithPath: "/Users/library user"),
            fileExists: { present.contains($0) })
        #expect(roots.map(\.path) == ["/Users/library user/llm-models"])
    }

    @Test func configuredRootComesFirstAndApplicationSupportLast() {
        let present: Set<String> = [
            "/checkout/Package.swift",
            "/checkout/Sources/Mference",
            "/checkout/Sources/MferenceServer",
        ]
        let roots = EngineCatalogDiscovery.defaultRoots(
            userDefaults: defaults(),
            environment: [EngineCatalogDiscovery.libraryRootEnvironmentKey: "/models"],
            executableURL: URL(fileURLWithPath: "/checkout/.build/release/MferenceServer"),
            currentDirectoryURL: URL(fileURLWithPath: "/checkout", isDirectory: true),
            applicationSupportURL: URL(fileURLWithPath: "/Users/x/Library/Application Support",
                                       isDirectory: true),
            homeDirectoryURL: URL(fileURLWithPath: "/Users/library user"),
            fileExists: { present.contains($0) })
        #expect(roots.map(\.path) == [
            "/models",
            "/Users/library user/llm-models",
            "/checkout/scratch",
            "/Users/x/Library/Application Support/Mference",
        ])
    }

    @Test func configuredHomeLibraryIsNotDuplicated() {
        let roots = EngineCatalogDiscovery.defaultRoots(userDefaults: defaults(),
            environment: [EngineCatalogDiscovery.libraryRootEnvironmentKey: "/Users/library user/llm-models"],
            executableURL: nil, applicationSupportURL: nil,
            homeDirectoryURL: URL(fileURLWithPath: "/Users/library user"),
            fileExists: { _ in false })
        #expect(roots.map(\.path) == ["/Users/library user/llm-models"])
    }
}

// MARK: - Starting with nothing installed

@Suite("Empty library", .serialized)
struct ServerEmptyLibraryTests {
    /// Library mode is the UI's backend, and the UI has to come up before the
    /// first install exists. The server starts, `/v1/models` is empty, and a
    /// request naming anything gets the ordinary 404 — the loader is never
    /// reached.
    @Test func emptyLibraryStartsAndServesAnEmptyModelList() async throws {
        let library = ServerModelLibrary(ids: []) { _ in
            Issue.record("an empty library must never load anything")
            throw ServerRequestError.unknownModel
        }
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        let listed = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models")!).0
        let object = try #require(
            JSONSerialization.jsonObject(with: listed) as? [String: Any])
        #expect(object["object"] as? String == "list")
        #expect((object["data"] as? [[String: Any]])?.isEmpty == true)

        let health = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/health")!).0
        #expect(String(decoding: health, as: UTF8.self).contains("\"ok\""))

        var request = URLRequest(
            url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(
            #"{"model":"gemma4-12b-mference-v2-r4-q4_k_m","messages":[{"role":"user","content":"hi"}]}"#
                .utf8)
        let (body, response) = try await URLSession.shared.data(for: request)
        #expect((response as? HTTPURLResponse)?.statusCode == 404)
        #expect(String(decoding: body, as: UTF8.self).contains("model_not_found"))

        try await server.shutdown()
    }
}
