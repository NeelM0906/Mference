import Foundation
import LlamaCpp
import Testing
@testable import Mference
@testable import MferenceEngine

/// Swift-Qwen4 with its compact Q1_0 table. Model-free: fake disks, a sparse
/// file holding only a GGUF header, and loaders that record the request.
@Suite("Swift-Qwen4 compact table")
struct SwiftCompactTableTests {
    private static let main = ProductWeights.swiftQwen4
    private static let original = ProductWeights.swiftQwen4Table
    private static let compact = ProductWeights.swiftQwen4CompactTable
    private static let slot = EngineProductSlot.swiftQwen4
    private static let directory = URL(fileURLWithPath: "/models", isDirectory: true)

    private func discover(_ files: [ProductWeights.File], sizes: [String: UInt64] = [:],
                          architecture: String = "qwen4exp", explicit: URL? = nil,
                          physicalMemory: UInt64 = 32 << 30) -> EngineCatalog {
        EngineCatalogDiscovery.discover(
            ggufDirectories: [Self.directory], explicitModel: explicit,
            fileSystem: .init(
                ggufFiles: { directory in files.map { directory.appendingPathComponent($0.fileName) } },
                readGGUF: { _ in
                    EngineGGUFMetadata(architecture: architecture, contextLength: 1_048_576,
                                       tensorCount: 911, nextNTensorCount: 6)
                },
                size: { url in
                    let name = url.lastPathComponent
                    return sizes[name] ?? files.first { $0.fileName == name }?.sizeBytes ?? 0
                }),
            physicalMemory: physicalMemory)
    }

    private func descriptor(_ table: ProductWeights.File, in directory: URL = Self.directory) -> EngineModelDescriptor {
        EngineModelDescriptor(
            id: Self.slot.modelID, displayName: "fixture", engine: .llamaCpp,
            format: .gguf(.init(architecture: "qwen4exp", contextLength: 1_048_576,
                                tensorCount: 911, nextNTensorCount: 6)),
            location: directory.appendingPathComponent(Self.main.fileName),
            sizeBytes: Self.main.sizeBytes + table.sizeBytes, contextLength: 1_048_576, product: Self.slot)
    }

    // MARK: Discovery

    @Test func thePinsAreTheReleasedFiles() {
        #expect(Self.compact.fileName == "Qwen4-35B-A3B-PLE-Q1_0.gguf")
        #expect(Self.compact.sizeBytes == 2_880_064_704)
        #expect(Self.compact.sha256 == "a741ec2df23849e89726c7a2bef845ca1b40c3db09e5a192106d5e4f7833926b")
        // The original pair is still the slot's own.
        #expect(Self.slot.weights.files == [Self.main, Self.original])
        #expect(Self.original.sizeBytes == 11_520_258_240)
    }

    @Test func theOriginalTableWinsAndTheCompactOneFillsIn() throws {
        let cases: [([ProductWeights.File], [String: UInt64], ProductWeights.File)] = [
            ([Self.main, Self.original], [:], Self.original),
            ([Self.main, Self.compact], [:], Self.compact),
            ([Self.compact, Self.main, Self.original], [:], Self.original),
            ([Self.main, Self.original, Self.compact], [Self.compact.fileName: 1], Self.original),
        ]
        for (files, sizes, table) in cases {
            let catalog = discover(files, sizes: sizes)
            #expect(catalog.models.count == 1 && catalog.skipped.isEmpty)
            let model = try #require(catalog.descriptor(for: "swift-qwen4-35b-a3b-iq2_s"))
            #expect(model.product == Self.slot && model.displayName == Self.slot.displayName)
            #expect(model.location.path == "/models/" + Self.main.fileName)
            #expect(model.sizeBytes == Self.main.sizeBytes + table.sizeBytes)
            #expect(SwiftCompactTable.url(for: model)?.path
                    == (table == Self.compact ? "/models/" + Self.compact.fileName : nil))
        }
    }

    @Test func anUnpinnedPairIsRefusedWithAReason() {
        let id = Self.slot.modelID
        func reason(_ files: [ProductWeights.File], sizes: [String: UInt64] = [:],
                    architecture: String = "qwen4exp") -> String? {
            let catalog = discover(files, sizes: sizes, architecture: architecture)
            #expect(catalog.models.isEmpty)
            return catalog.unavailableReason(for: id)
        }
        let missing = reason([Self.main])
        #expect(missing?.contains(Self.original.fileName) == true)
        #expect(missing?.contains(Self.compact.fileName) == true)
        // llama.cpp probes a numbered shard even when the caller passes an explicit PLE.
        #expect(reason([Self.main, Self.original, Self.compact], sizes: [Self.original.fileName: 1])?
            .contains("don't match") == true)
        for size in [0, Self.compact.sizeBytes - 1, Self.compact.sizeBytes + 1, Self.original.sizeBytes] {
            #expect(reason([Self.main, Self.compact], sizes: [Self.compact.fileName: size])?
                .contains("don't match") == true)
        }
        #expect(reason([Self.main, Self.original, Self.compact],
                       sizes: [Self.original.fileName: 1, Self.compact.fileName: 1])?.contains("don't match") == true)
        #expect(reason([Self.main, Self.compact], sizes: [Self.main.fileName: 1])?.contains("don't match") == true)
        #expect(reason([Self.main, Self.compact], architecture: "qwen35")?.contains("don't match") == true)
    }

    /// Neither a model nor a skip, even when asked for by path.
    @Test func theTableAloneIsNeverListed() {
        let path = Self.directory.appendingPathComponent(Self.compact.fileName)
        for catalog in [discover([Self.compact]), discover([Self.compact], explicit: path)] {
            #expect(catalog.models.isEmpty && catalog.skipped.isEmpty)
        }
    }

    @Test func theMemoryFloorIsUnchanged() {
        for memory: UInt64 in [16 << 30, 24 << 30, (32 << 30) - 1] {
            let catalog = discover([Self.main, Self.compact], physicalMemory: memory)
            #expect(catalog.models.isEmpty)
            #expect(catalog.unavailableReason(for: Self.slot.modelID) == "Needs a Mac with 32 GB of memory or more.")
        }
        #expect(discover([Self.main, Self.compact], physicalMemory: 32 << 30).models.count == 1)
    }

    // MARK: Memory budget

    @Test func bothPairsGetTheSameOnDemandBudget() throws {
        let physical: UInt64 = 32 << 30
        for table in [Self.original, Self.compact] {
            let model = descriptor(table)
            #expect(LlamaKVCapacity.residentBase(Self.slot, installBytes: model.sizeBytes)
                    == Self.main.sizeBytes + (2_560 << 20))
            #expect(Self.slot.estimatedResidentBytes(installBytes: model.sizeBytes)
                    == Self.main.sizeBytes + (3_440 << 20))
            var options = LlamaKVCapacity.resolved(model, options: .standardApp, physical: physical)
            #expect(options.draftDecoding == .off)
            let layout = try #require(LlamaKVCapacity.automatic(model, options: options))
            #expect(layout.precision == .q8_0 && layout.ceiling(physical: physical) == 65_536)
            options.promptCacheBytes = .bytes(128 << 20)
            #expect(LlamaRecurrentCheckpoint.limit(for: model, options: options) == 64 << 20)
        }
        for size in [Self.main.sizeBytes, Self.compact.sizeBytes, SwiftCompactTable.installBytes + 1] {
            #expect(LlamaKVCapacity.residentBase(Self.slot, installBytes: size) == nil)
        }
    }

    // MARK: Table header

    private struct Table {
        var name = "per_layer_token_embd.weight"
        /// The file format's number for Q1_0, not the enum the check uses.
        var type: UInt32 = 41
        var shape: [UInt64] = [128, 160_003_584]
        var padding = 60
        var extraTensor = false
        var size = ProductWeights.swiftQwen4CompactTable.sizeBytes

        var header: Data {
            var data = Data("GGUF".utf8)
            func append<T: FixedWidthInteger>(_ value: T) {
                withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
            }
            func text(_ text: String) { append(UInt64(text.utf8.count)); data.append(contentsOf: text.utf8) }
            append(UInt32(3)); append(UInt64(extraTensor ? 2 : 1)); append(UInt64(1))
            text("pad"); append(UInt32(8)); text(String(repeating: "x", count: padding))
            text(name); append(UInt32(shape.count)); shape.forEach { append($0) }
            append(type); append(UInt64(0))
            if extraTensor {
                text("extra"); append(UInt32(1)); append(UInt64(1))
                append(UInt32(0)); append(UInt64(160_003_584 * 18))
            }
            return data
        }
    }

    /// Runs `body` with a directory holding `table`'s header in a sparse file
    /// of its full size, which takes up almost no disk.
    private func withTable<T>(_ table: Table?, _ body: (URL) throws -> T) throws -> T {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("swift-compact-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        if let table {
            let url = directory.appendingPathComponent(Self.compact.fileName)
            try table.header.write(to: url)
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            try handle.truncate(atOffset: table.size)
        }
        return try body(directory)
    }

    // MARK: The load request

    private enum Request: Equatable {
        case file(String, lazy: UInt32)
        case splits([String], lazy: UInt32)
    }

    /// What `openModel` asks llama.cpp for, with loaders that open nothing.
    private func requests(_ model: EngineModelDescriptor, succeeds: Bool = true,
                          into log: inout [Request]) throws {
        var params = llama_model_default_params()
        params.load_mode = LLAMA_LOAD_MODE_MMAP
        params.n_gpu_layers = 7
        let result = succeeds ? OpaquePointer(bitPattern: 1) : nil
        var requests: [Request] = []
        defer { log = requests }
        func check(_ params: llama_model_params) {
            #expect(params.load_mode == LLAMA_LOAD_MODE_MMAP && params.n_gpu_layers == 7)
        }
        let opened = try LlamaBackend.openModel(
            model, params: params,
            fromFile: { path, params in
                check(params)
                requests.append(.file(path, lazy: UInt32(params.lazy_mode.rawValue)))
                return result
            },
            fromSplits: { paths, params in
                check(params)
                requests.append(.splits(paths, lazy: UInt32(params.lazy_mode.rawValue)))
                return result
            })
        #expect(opened == result)
    }

    @Test func theCompactTableIsOpenedByPathAndReadOnDemand() throws {
        try withTable(Table()) { directory in
            let model = descriptor(Self.compact, in: directory)
            let expected = Request.splits([Self.main, Self.compact].map {
                directory.appendingPathComponent($0.fileName).path
            }, lazy: UInt32(LLAMA_LAZY_MODE_ON.rawValue))
            var log: [Request] = []
            try requests(model, into: &log)
            #expect(log == [expected])
            #expect(throws: LlamaBackendError.modelLoadFailed(model.location.path)) {
                try requests(model, succeeds: false, into: &log)
            }
            #expect(log == [expected])
        }
    }

    @Test func anOriginalShardAppearingAfterDiscoveryRequiresARescan() throws {
        try withTable(Table()) { directory in
            let model = descriptor(Self.compact, in: directory)
            try Data().write(to: directory.appendingPathComponent(Self.original.fileName))
            var log: [Request] = []
            #expect(throws: EngineError.self) { try requests(model, into: &log) }
            #expect(log.isEmpty)
        }
    }

    @Test func aDanglingOriginalLinkIsAbsentForTheServer() throws {
        try withTable(Table()) { directory in
            let original = directory.appendingPathComponent(Self.original.fileName)
            try FileManager.default.createSymbolicLink(atPath: original.path, withDestinationPath: "missing")
            #expect(!EngineCatalogDiscovery.ggufFiles(in: directory).contains(original))
            var log: [Request] = []
            try requests(descriptor(Self.compact, in: directory), into: &log)
            #expect(log.count == 1)
        }
    }

    /// llama.cpp's default reads only tables over 4 GiB on demand. The
    /// original table is; the compact one is not.
    @Test func otherModelsKeepTheDefaultLoad() throws {
        #expect(llama_model_default_params().lazy_mode == LLAMA_LAZY_MODE_AUTO)
        #expect(Self.original.sizeBytes > 4 << 30 && Self.compact.sizeBytes < 4 << 30)
        let mini = EngineModelDescriptor(
            id: "mini", displayName: "mini", engine: .llamaCpp, format: descriptor(Self.original).format,
            location: URL(fileURLWithPath: "/models/mini.gguf"), sizeBytes: SwiftCompactTable.installBytes,
            contextLength: 4_096, product: .minicpm5_15b)
        for model in [descriptor(Self.original), mini] {
            var log: [Request] = []
            try requests(model, into: &log)
            #expect(log == [.file(model.location.path, lazy: UInt32(LLAMA_LAZY_MODE_AUTO.rawValue))])
        }
    }

    @Test func aTableThatIsNotThePinnedOneIsNeverOpened() throws {
        let wrong: [(String, Table?)] = [
            ("missing", nil),
            ("short", Table(size: Self.compact.sizeBytes - 1)),
            ("long", Table(size: Self.compact.sizeBytes + 1)),
            ("tensor name", Table(name: "per_layer_token_embd.weighs")),
            ("IQ4_NL", Table(type: 20)),
            ("Q2_0", Table(type: 42)),
            ("fewer rows", Table(shape: [128, 160_003_583])),
            ("same bytes, other shape", Table(shape: [256, 80_001_792])),
            ("data offset", Table(padding: 90)),
            ("second tensor", Table(extraTensor: true)),
        ]
        for (label, table) in wrong {
            try withTable(table) { directory in
                var log: [Request] = []
                let error = #expect(throws: EngineError.self, "\(label)") {
                    try requests(descriptor(Self.compact, in: directory), into: &log)
                }
                #expect(error?.description.contains(Self.compact.fileName) == true, "\(label)")
                #expect(log.isEmpty, "\(label)")
            }
        }
    }
}
