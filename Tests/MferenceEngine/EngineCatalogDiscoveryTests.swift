import Foundation
import Testing
import Mference
@testable import MferenceEngine

@Suite("EngineCatalogDiscovery")
struct EngineCatalogDiscoveryTests {
    static let gguf = URL(fileURLWithPath: "/lib/gguf", isDirectory: true)

    static func dir(_ path: String) -> URL { URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL }
    static func file(_ path: String) -> URL { URL(fileURLWithPath: path).standardizedFileURL }

    static let gemmaFile = file("/lib/gguf/gemma4-12b-mference-v2-r4-Q4_K_M.gguf")
    static let miniCPM15File = file("/lib/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf")

    static let swiftFile = gguf.appendingPathComponent(ProductWeights.swiftQwen4.fileName)
    static let swiftTable = gguf.appendingPathComponent(ProductWeights.swiftQwen4Table.fileName)
    static let k2File = gguf.appendingPathComponent(ProductWeights.k2HorizonPareto.fileName)
    static let museFile = gguf.appendingPathComponent(ProductWeights.museGlimmerExactQAD.fileName)

    static func meta(mtp: Bool, context: Int? = 262_144, architecture: String = "gemma4") -> EngineGGUFMetadata {
        EngineGGUFMetadata(architecture: architecture, name: "x", contextLength: context,
                           tensorCount: 10, nextNTensorCount: mtp ? 4 : 0)
    }

    /// A fake disk: GGUF files per directory and their headers.
    static func fileSystem(ggufFiles: [String: [String]],
                           headers: [String: Result<EngineGGUFMetadata, EngineGGUFReader.ReadError>] = [:])
        -> EngineCatalogDiscovery.FileSystem {
        EngineCatalogDiscovery.FileSystem(
            ggufFiles: { directory in (ggufFiles[directory.path] ?? []).map(file) },
            readGGUF: { url in
                guard let header = headers[url.path] else { throw EngineGGUFReader.ReadError.notGGUF }
                return try header.get()
            },
            size: { url in
                [ProductWeights.miniCPM15, ProductWeights.gemmaR4, ProductWeights.swiftQwen4,
                 ProductWeights.swiftQwen4Table, ProductWeights.k2HorizonPareto,
                 ProductWeights.museGlimmerExactQAD].first { $0.fileName == url.lastPathComponent }?.sizeBytes ?? 42
            })
    }

    static let standardDisk = fileSystem(
        ggufFiles: ["/lib/gguf": [gemmaFile.path, miniCPM15File.path, swiftFile.path, swiftTable.path, k2File.path,
                                  museFile.path, "/lib/gguf/Other-Model.Q8_0.gguf"]],
        headers: [gemmaFile.path: .success(meta(mtp: false)),
                  miniCPM15File.path: .success(meta(mtp: false, context: 131_072, architecture: "minicpm5_moe")),
                  swiftFile.path: .success(meta(mtp: false, context: 1_048_576, architecture: "qwen4exp")),
                  k2File.path: .success(meta(mtp: false, context: 524_288, architecture: "k2-horizon")),
                  museFile.path: .success(meta(mtp: false, context: 1_048_576, architecture: "muse-glimmer")),
                  "/lib/gguf/Other-Model.Q8_0.gguf": .success(meta(mtp: false, context: 8_192))])

    /// A Mac above every product model's memory floor.
    static let roomy: UInt64 = 64 << 30

    @Test func onlyTheSupportedModelsAreListed() throws {
        let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf],
                                                      fileSystem: Self.standardDisk, physicalMemory: Self.roomy)
        #expect(Set(catalog.models.compactMap(\.product)) == Set(EngineProductSlot.allCases))
        #expect(catalog.models.count == 5 && catalog.models.allSatisfy { $0.engine == .llamaCpp })
        let mini = try #require(catalog.descriptor(for: "minicpm5-15b-a2.5b-q4_k_m"))
        #expect(mini.location == Self.miniCPM15File && mini.contextLength == 131_072)
        #expect(mini.displayName == EngineProductSlot.minicpm5_15b.displayName)
        // A split GGUF is served from its first part, sized as both, and its
        // table part is neither a model nor a skip.
        let swift = try #require(catalog.descriptor(for: "swift-qwen4-35b-a3b-iq2_s"))
        #expect(swift.location == Self.swiftFile && swift.contextLength == 1_048_576)
        #expect(swift.sizeBytes == ProductWeights.swiftQwen4.sizeBytes + ProductWeights.swiftQwen4Table.sizeBytes)
        // Any other GGUF is skipped, and a request for it is told why.
        #expect(catalog.skipped.map(\.location.lastPathComponent) == ["Other-Model.Q8_0.gguf"])
        #expect(throws: EngineError.modelNotRunnable(id: "other-model.q8_0",
                                                     reason: "Other-Model.Q8_0.gguf is not a supported model")) {
            try catalog.resolve("other-model.q8_0")
        }
    }

    @Test func modelFilesMustHaveAReadablePinnedHeader() {
        func reason(_ header: Result<EngineGGUFMetadata, EngineGGUFReader.ReadError>) -> String? {
            let disk = Self.fileSystem(ggufFiles: ["/lib/gguf": [Self.gemmaFile.path]],
                                       headers: [Self.gemmaFile.path: header])
            let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf], fileSystem: disk,
                                                          physicalMemory: Self.roomy)
            #expect(catalog.models.isEmpty)
            return catalog.unavailableReason(for: EngineProductSlot.gemma4_12b.modelID)
        }
        #expect(reason(.failure(.truncated))?.contains("unreadable GGUF") == true)
        #expect(reason(.success(Self.meta(mtp: false, context: nil)))?.contains("context length") == true)
        #expect(reason(.success(Self.meta(mtp: false, architecture: "qwen35")))?.contains("don't match") == true)
    }

    @Test func splitShardNamesParseAndRebuild() {
        let shard = EngineCatalogDiscovery.splitShard("Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf")
        #expect(shard?.prefix == "Swift-Qwen4-35B-A3B-IQ2_S" && shard?.index == 2 && shard?.count == 2)
        #expect(EngineCatalogDiscovery.splitShardName(prefix: "a-b", index: 1, count: 12)
                == "a-b-00001-of-00012.gguf")
        #expect(EngineCatalogDiscovery.splitShard("big-00001-of-00003.GGUF")?.count == 3)
        #expect(EngineCatalogDiscovery.splitShard("MiniCPM5-15B-A2.5B-Q4_K_M.gguf") == nil)
        #expect(EngineCatalogDiscovery.splitShard("x-00003-of-00002.gguf") == nil)
        #expect(EngineCatalogDiscovery.splitShard("x-00000-of-00002.gguf") == nil)
    }

    /// The product split file is refused, under its identifier, while a part
    /// is missing; a lone later part is never listed.
    @Test func aProductSplitGGUFNeedsEveryPart() {
        let first = Self.swiftFile.path, second = Self.swiftTable.path
        for (files, served) in [([first, second], true), ([first], false), ([second], false)] {
            let disk = Self.fileSystem(ggufFiles: ["/lib/gguf": files],
                                       headers: [first: .success(Self.meta(mtp: false, architecture: "qwen4exp"))])
            let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf],
                                                          fileSystem: disk, physicalMemory: Self.roomy)
            #expect(catalog.models.map(\.id) == (served ? ["swift-qwen4-35b-a3b-iq2_s"] : []), "\(files)")
            if files == [first] {
                let reason = catalog.unavailableReason(for: "swift-qwen4-35b-a3b-iq2_s")
                #expect(reason?.contains(Self.swiftTable.lastPathComponent) == true)
                #expect(reason?.contains(ProductWeights.swiftQwen4CompactTable.fileName) == true)
            }
            if files == [second] { #expect(catalog.skipped.isEmpty) }
        }
    }

    @Test func swiftQwen4IsNotOfferedBelow32GB() {
        let files = [Self.swiftFile.path, Self.swiftTable.path]
        let disk = Self.fileSystem(ggufFiles: ["/lib/gguf": files],
                                   headers: [Self.swiftFile.path: .success(Self.meta(mtp: false, architecture: "qwen4exp"))])
        for memory: UInt64 in [16 << 30, 24 << 30, (32 << 30) - 1] {
            let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf],
                                                          fileSystem: disk, physicalMemory: memory)
            #expect(catalog.models.isEmpty)
            #expect(catalog.unavailableReason(for: "swift-qwen4-35b-a3b-iq2_s") == "Needs a Mac with 32 GB of memory or more.")
        }
        let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf],
                                                      fileSystem: disk, physicalMemory: 32 << 30)
        #expect(catalog.models.map(\.id) == ["swift-qwen4-35b-a3b-iq2_s"])
        // Below the floor the floor is the reason, even with a part missing:
        // fetching the part would not make the model available.
        let partial = Self.fileSystem(ggufFiles: ["/lib/gguf": [Self.swiftFile.path]],
                                      headers: [Self.swiftFile.path: .success(Self.meta(mtp: false, architecture: "qwen4exp"))])
        let small = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf],
                                                    fileSystem: partial, physicalMemory: 24 << 30)
        #expect(small.unavailableReason(for: "swift-qwen4-35b-a3b-iq2_s") == "Needs a Mac with 32 GB of memory or more.")
        let large = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf],
                                                    fileSystem: partial, physicalMemory: 32 << 30)
        #expect(large.unavailableReason(for: "swift-qwen4-35b-a3b-iq2_s")?.hasPrefix("incomplete split GGUF") == true)
    }

    /// One Muse file is supported. Every other build of it is an unsupported
    /// model with its own identifier, and stays where it is on disk.
    @Test func onlyTheExactQADMuseIsServed() throws {
        let id = EngineProductSlot.museGlimmer30B.modelID
        let others = ["Muse-Glimmer-1.5-30B-Agentic-QAD-2.5bpw.gguf", "Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
                      "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Spark-1.5-Q4_K_M.gguf"]
        let header = Self.meta(mtp: false, context: 1_048_576, architecture: "muse-glimmer")
        let paths = [Self.museFile.path] + others.map { "/lib/gguf/\($0)" }
        let disk = Self.fileSystem(ggufFiles: ["/lib/gguf": paths],
                                   headers: Dictionary(uniqueKeysWithValues: paths.map { ($0, .success(header)) }))
        let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf], fileSystem: disk,
                                                      physicalMemory: 32 << 30)
        #expect(catalog.models.map(\.id) == [id])
        let muse = try #require(catalog.descriptor(for: id))
        #expect(muse.location == Self.museFile && muse.product == .museGlimmer30B)
        #expect(muse.sizeBytes == 8_932_520_992 && muse.contextLength == 1_048_576)
        #expect(muse.visionProjector == nil)
        #expect(Set(catalog.skipped.map(\.location.lastPathComponent)) == Set(others))
        for other in others {
            #expect(catalog.unavailableReason(for: EngineCatalogDiscovery.ggufModelID(fileName: other))
                    == "\(other) is not a supported model")
        }
        // Alone, another build never answers to the supported identifier.
        let alone = Self.fileSystem(ggufFiles: ["/lib/gguf": [paths[1]]], headers: [paths[1]: .success(header)])
        let without = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf], fileSystem: alone,
                                                      physicalMemory: 32 << 30)
        #expect(without.models.isEmpty && without.unavailableReason(for: id) == nil)
    }

    @Test func museNeedsItsPinnedHeaderSizeAnd32GB() {
        let id = EngineProductSlot.museGlimmer30B.modelID
        func reason(_ architecture: String, size: UInt64 = ProductWeights.museGlimmerExactQAD.sizeBytes,
                    memory: UInt64 = 32 << 30) -> String? {
            let disk = EngineCatalogDiscovery.FileSystem(
                ggufFiles: { _ in [Self.museFile] },
                readGGUF: { _ in Self.meta(mtp: false, context: 1_048_576, architecture: architecture) },
                size: { _ in size })
            let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.gguf], fileSystem: disk,
                                                          physicalMemory: memory)
            #expect(catalog.models.isEmpty == (catalog.unavailableReason(for: id) != nil))
            return catalog.unavailableReason(for: id)
        }
        #expect(reason("muse-glimmer") == nil)
        #expect(reason("muse-spark")?.contains("don't match") == true)
        #expect(reason("muse-glimmer", size: ProductWeights.museGlimmerExactQAD.sizeBytes - 1)?
            .contains("don't match") == true)
        for memory: UInt64 in [16 << 30, 24 << 30, (32 << 30) - 1] {
            #expect(reason("muse-glimmer", memory: memory) == "Needs a Mac with 32 GB of memory or more.")
        }
    }

    @Test func theFirstCopyOfAProductGGUFWins() {
        let disk = Self.fileSystem(
            ggufFiles: ["/a": ["/a/gemma4-12b-mference-v2-r4-Q4_K_M.gguf"], "/b": ["/b/gemma4-12b-mference-v2-r4-Q4_K_M.gguf"]],
            headers: ["/a/gemma4-12b-mference-v2-r4-Q4_K_M.gguf": .success(Self.meta(mtp: false, architecture: "gemma4")),
                      "/b/gemma4-12b-mference-v2-r4-Q4_K_M.gguf": .success(Self.meta(mtp: false, architecture: "gemma4"))])
        let catalog = EngineCatalogDiscovery.discover(ggufDirectories: [Self.dir("/a"), Self.dir("/b")],
                                                      fileSystem: disk, physicalMemory: Self.roomy)
        #expect(catalog.models.map(\.location.path) == ["/a/gemma4-12b-mference-v2-r4-Q4_K_M.gguf"])
        #expect(catalog.skipped.map(\.location.path) == ["/b/gemma4-12b-mference-v2-r4-Q4_K_M.gguf"])
    }

    @Test func anExplicitModelIsConsideredFirst() {
        let disk = Self.fileSystem(
            ggufFiles: ["/g": ["/g/gemma4-12b-mference-v2-r4-Q4_K_M.gguf"]],
            headers: ["/g/gemma4-12b-mference-v2-r4-Q4_K_M.gguf": .success(Self.meta(mtp: false, architecture: "gemma4")),
                      "/elsewhere/gemma4-12b-mference-v2-r4-Q4_K_M.gguf": .success(Self.meta(mtp: false, architecture: "gemma4"))])
        let catalog = EngineCatalogDiscovery.discover(
            ggufDirectories: [Self.dir("/g")],
            explicitModel: Self.file("/elsewhere/gemma4-12b-mference-v2-r4-Q4_K_M.gguf"), fileSystem: disk, physicalMemory: Self.roomy)
        #expect(catalog.descriptor(for: "gemma4-12b-mference-v2-r4-q4_k_m")?.location.path == "/elsewhere/gemma4-12b-mference-v2-r4-Q4_K_M.gguf")
    }

    @Test func defaultRootsKeepTheServerOrderAndGGUFAddsItsDirectory() {
        let home = Self.dir("/Users/someone")
        let roots = EngineCatalogDiscovery.defaultRoots(
            userDefaults: UserDefaults(suiteName: "engine-tests-\(UUID().uuidString)")!,
            environment: [EngineCatalogDiscovery.libraryRootEnvironmentKey: "/custom"],
            executableURL: nil,
            currentDirectoryURL: Self.dir("/nowhere"),
            applicationSupportURL: Self.dir("/Users/someone/Library/Application Support"),
            homeDirectoryURL: home,
            fileExists: { _ in false })
        #expect(roots.map(\.path) == ["/custom", "/Users/someone/llm-models",
                                      "/Users/someone/Library/Application Support/Mference"])
        #expect(EngineCatalogDiscovery.defaultGGUFDirectories(roots: roots, homeDirectoryURL: home).map(\.path)
                == roots.map(\.path) + ["/Users/someone/llm-models/gguf"])
    }

    /// A GGUF whose name lowers to a supported model's identifier is not that
    /// model's file: it is skipped without taking the identifier.
    @Test func aGGUFNamedLikeASupportedModelNeverDisplacesIt() {
        let lookalike = "/a/minicpm5-15b-a2.5b-q4_k_m.gguf"
        #expect(EngineCatalogDiscovery.ggufModelID(fileName: "Foo-Bar.Q4.gguf") == "foo-bar.q4")
        #expect(EngineCatalogDiscovery.ggufModelID(fileName: "minicpm5-15b-a2.5b-q4_k_m.gguf")
                == EngineProductSlot.minicpm5_15b.modelID)
        let header = Self.meta(mtp: false, architecture: "minicpm5_moe")
        let disk = Self.fileSystem(ggufFiles: ["/a": [lookalike], "/lib/gguf": [Self.miniCPM15File.path]],
                                   headers: [lookalike: .success(header), Self.miniCPM15File.path: .success(header)])
        let both = EngineCatalogDiscovery.discover(ggufDirectories: [Self.dir("/a"), Self.gguf],
                                                   fileSystem: disk, physicalMemory: Self.roomy)
        #expect(both.models.map(\.location) == [Self.miniCPM15File])
        #expect(both.skipped.map(\.modelID) == [nil])
        let alone = EngineCatalogDiscovery.discover(ggufDirectories: [Self.dir("/a")],
                                                    fileSystem: disk, physicalMemory: Self.roomy)
        #expect(alone.models.isEmpty)
        #expect(alone.unavailableReason(for: EngineProductSlot.minicpm5_15b.modelID) == nil)
    }

    // MARK: Gemma's image encoder

    static func pairing(modelAt model: String, projectors: [String], width: Int = 3_840, vision: Bool = true,
                        size: UInt64 = ProductWeights.gemmaR4Vision.sizeBytes,
                        modelWidth: Int? = 3_840) -> EngineCatalog {
        let files = Dictionary(grouping: [model] + projectors) { ($0 as NSString).deletingLastPathComponent }
        let disk = EngineCatalogDiscovery.FileSystem(
            ggufFiles: { (files[$0.path] ?? []).map(file) },
            readGGUF: { url in
                url.path == model
                    ? EngineGGUFMetadata(architecture: "gemma4", contextLength: 262_144, tensorCount: 10,
                                         nextNTensorCount: 0, embeddingLength: modelWidth)
                    : EngineGGUFMetadata(architecture: "clip", contextLength: nil, tensorCount: 3,
                                         nextNTensorCount: 0,
                                         projector: EngineGGUFProjector(projectorType: "gemma4uv",
                                                                        hasVisionEncoder: vision,
                                                                        projectionDimension: width))
            },
            size: { $0.path == model ? ProductWeights.gemmaR4.sizeBytes : size })
        return EngineCatalogDiscovery.discover(ggufDirectories: [dir("/lib"), gguf], fileSystem: disk,
                                               physicalMemory: roomy)
    }

    @Test func gemmaPairsOnlyItsPinnedProjector() {
        let pinned = "/lib/gguf/\(ProductWeights.gemmaR4Vision.fileName)", other = "/lib/gguf/mmproj-F16.gguf"
        let model = Self.gemmaFile.path
        func paired(_ catalog: EngineCatalog) -> String? {
            #expect(catalog.models.count == 1)
            // A projector is neither a model nor a skip.
            #expect(catalog.skipped.isEmpty)
            return catalog.models.first?.visionProjector?.location.path
        }
        #expect(paired(Self.pairing(modelAt: model, projectors: [other, pinned])) == pinned)
        #expect(paired(Self.pairing(modelAt: model, projectors: [other])) == nil)
        #expect(paired(Self.pairing(modelAt: model, projectors: [pinned], size: 1)) == nil)
        #expect(paired(Self.pairing(modelAt: model, projectors: [pinned], width: 5_120)) == nil)
        #expect(paired(Self.pairing(modelAt: model, projectors: [pinned], vision: false)) == nil)
        #expect(paired(Self.pairing(modelAt: model, projectors: [pinned], modelWidth: nil)) == nil)
        // The app downloads into `gguf` while the model may sit in the root.
        #expect(paired(Self.pairing(modelAt: "/lib/\(ProductWeights.gemmaR4.fileName)",
                                    projectors: [pinned])) == pinned)
    }

    @Test func aSymlinkedGGUFIsListedAndMeasuredThroughItsTarget() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("engine-gguf-link-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let target = root.appendingPathComponent("blob")
        try Data(count: 1_234).write(to: target)
        let link = root.appendingPathComponent("Model.gguf")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        #expect(EngineCatalogDiscovery.ggufFiles(in: root).map(\.lastPathComponent) == ["Model.gguf"])
        #expect(EngineCatalogDiscovery.bytesOnDisk(link) == 1_234)
    }
}
