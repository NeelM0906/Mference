import Foundation
import Mference

/// Finds the models an `EngineCatalog` lists: the supported models' `.gguf`
/// files, by exact name, in the library roots and `~/llm-models/gguf`.
///
/// Discovery reads GGUF headers only. It never opens a tensor.
public enum EngineCatalogDiscovery {
    /// `defaults write Mference libraryRoot <path>`.
    public static let libraryRootDefaultsKey = "Mference.libraryRoot"
    /// Environment equivalent, for a shell that cannot reach user defaults.
    public static let libraryRootEnvironmentKey = "MFERENCE_LIBRARY_ROOT"

    /// The first file of each supported model.
    public static let productGGUFFiles = Dictionary(uniqueKeysWithValues:
        EngineProductSlot.shipping.compactMap { slot in
            slot.weights.files.first.map { ($0.fileName, slot) }
        })

    /// Whether a `.gguf` file name is a multimodal projector's, by
    /// llama.cpp's naming convention (`mmproj` anywhere in it). Such a file is
    /// never listed as a model; it is paired with one.
    public static func isProjectorFileName(_ name: String) -> Bool {
        name.lowercased().contains("mmproj")
    }

    /// File-system access, injectable so tests run without installs.
    public struct FileSystem: Sendable {
        public var ggufFiles: @Sendable (URL) -> [URL]
        public var readGGUF: @Sendable (URL) throws -> EngineGGUFMetadata
        /// Bytes on disk of a file, or of every regular file under a directory.
        public var size: @Sendable (URL) -> UInt64

        public init(ggufFiles: @escaping @Sendable (URL) -> [URL],
                    readGGUF: @escaping @Sendable (URL) throws -> EngineGGUFMetadata,
                    size: @escaping @Sendable (URL) -> UInt64) {
            self.ggufFiles = ggufFiles
            self.readGGUF = readGGUF
            self.size = size
        }

        public static let live = FileSystem(
            ggufFiles: { EngineCatalogDiscovery.ggufFiles(in: $0) },
            readGGUF: { try EngineGGUFReader.read(url: $0) },
            size: { EngineCatalogDiscovery.bytesOnDisk($0) })
    }

    // MARK: Roots

    /// The library roots, in order: the `Mference.libraryRoot` default (or
    /// `MFERENCE_LIBRARY_ROOT`) if set, `~/llm-models`, the package checkout's
    /// `scratch/`, then `~/Library/Application Support/Mference`. The same
    /// roots `MferenceServer --library` has always scanned.
    public static func defaultRoots(
        userDefaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        executableURL: URL? = Bundle.main.executableURL,
        currentDirectoryURL: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath,
                                       isDirectory: true),
        applicationSupportURL: URL? = try? FileManager.default.url(
            for: .applicationSupportDirectory, in: .userDomainMask,
            appropriateFor: nil, create: false),
        homeDirectoryURL: URL = FileManager.default.homeDirectoryForCurrentUser,
        fileExists: (String) -> Bool = FileManager.default.fileExists(atPath:)
    ) -> [URL] {
        var roots: [URL] = []
        let configured = environment[libraryRootEnvironmentKey]
            ?? userDefaults.string(forKey: libraryRootDefaultsKey)
        if let configured, !configured.isEmpty {
            roots.append(URL(fileURLWithPath: configured, isDirectory: true).standardizedFileURL)
        }
        roots.append(homeDirectoryURL.appendingPathComponent("llm-models", isDirectory: true)
            .standardizedFileURL)
        let packageStart = executableURL?.deletingLastPathComponent() ?? currentDirectoryURL
        if let root = packageRoot(startingAt: packageStart, fileExists: fileExists)
            ?? packageRoot(startingAt: currentDirectoryURL, fileExists: fileExists) {
            roots.append(root.appendingPathComponent("scratch", isDirectory: true).standardizedFileURL)
        }
        if let applicationSupportURL {
            roots.append(applicationSupportURL.appendingPathComponent("Mference", isDirectory: true)
                .standardizedFileURL)
        }
        return unique(roots)
    }

    /// Where GGUF files are looked for: each library root, then
    /// `~/llm-models/gguf`.
    public static func defaultGGUFDirectories(
        roots: [URL],
        homeDirectoryURL: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> [URL] {
        unique(roots + [homeDirectoryURL.appendingPathComponent("llm-models/gguf", isDirectory: true)
            .standardizedFileURL])
    }

    // MARK: Discovery

    /// Walks the GGUF directories and builds the catalog.
    ///
    /// A supported model's file is recognized by its exact name and must have
    /// a readable header with a context length and the pinned architecture and
    /// size. A split GGUF is named by its first part and served when every
    /// other part is beside it; its size is the parts' sum. Swift-Qwen4 also
    /// runs with its compact table in place of the second part; the original
    /// takes precedence whenever it is present. When a model has
    /// several copies the earliest directory wins and the rest are skipped
    /// with the winner named. Any other GGUF is skipped with the reason.
    ///
    /// `explicitModel` (the server's `--model`) is considered first, ahead of
    /// every directory.
    ///
    /// A model with a memory floor (`EngineProductSlot.minimumPhysicalMemory`)
    /// is skipped on a Mac with less `physicalMemory`, with the slot's reason
    /// under its identifier, ahead of any other reason.
    public static func discover(ggufDirectories: [URL],
                                explicitModel: URL? = nil,
                                fileSystem: FileSystem = .live,
                                physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> EngineCatalog {
        var models: [EngineModelDescriptor] = []
        var skipped: [EngineCatalogSkip] = []
        var files: [URL] = []
        var seenFiles = Set<String>()
        if let explicitModel {
            seenFiles.insert(explicitModel.standardizedFileURL.path)
            files.append(explicitModel.standardizedFileURL)
        }
        for directory in ggufDirectories {
            for file in fileSystem.ggufFiles(directory.standardizedFileURL)
            where seenFiles.insert(file.standardizedFileURL.path).inserted {
                files.append(file.standardizedFileURL)
            }
        }
        // Supported identifiers are never derived from another file's name.
        let productIDs = Set(EngineProductSlot.allCases.map(\.modelID))
        var winners: [EngineProductSlot: URL] = [:]
        for file in files {
            let name = file.lastPathComponent
            // A projector is paired with the model beside it below.
            if isProjectorFileName(name) { continue }
            // Swift-Qwen4's compact table is served with its main file, and
            // is never a model of its own.
            if name == ProductWeights.swiftQwen4CompactTable.fileName { continue }
            // A later part of a product split file is served with its first part.
            if let shard = splitShard(name), shard.index > 1,
               productGGUFFiles[splitShardName(prefix: shard.prefix, index: 1, count: shard.count)] != nil {
                continue
            }
            guard let slot = productGGUFFiles[name] else {
                // Keep the identifier, so a request for it gets this reason
                // rather than "unknown model", unless it would shadow a
                // supported model's own identifier.
                let id = ggufModelID(fileName: name)
                skipped.append(EngineCatalogSkip(
                    location: file, reason: "\(name) is not a supported model",
                    modelID: productIDs.contains(id) ? nil : id))
                continue
            }
            let id = slot.modelID
            // A model below its memory floor is skipped first: that is the
            // reason a request gets, whatever else the install lacks.
            if let reason = slot.memoryFloorReason(physicalMemory: physicalMemory) {
                skipped.append(EngineCatalogSkip(location: file, reason: reason, modelID: id))
                continue
            }
            var required = slot.weights
            var parts = [file]
            if required.files.count > 1 {
                let directory = file.deletingLastPathComponent()
                let present = Set(fileSystem.ggufFiles(directory).map(\.lastPathComponent))
                // llama.cpp probes the numbered shard even with an explicit
                // PLE. A damaged original must fail verification too.
                if slot == .swiftQwen4, !present.contains(ProductWeights.swiftQwen4Table.fileName) {
                    required.files = [ProductWeights.swiftQwen4, ProductWeights.swiftQwen4CompactTable]
                }
                let others = required.files.dropFirst().map(\.fileName)
                if let missing = others.first(where: { !present.contains($0) }) {
                    let reason = slot == .swiftQwen4
                        ? "incomplete split GGUF: expected \(missing) or \(ProductWeights.swiftQwen4Table.fileName)"
                        : "incomplete split GGUF: \(missing) is missing"
                    skipped.append(EngineCatalogSkip(location: file, reason: reason, modelID: id))
                    continue
                }
                parts += others.map { directory.appendingPathComponent($0) }
            }
            if let winner = winners[slot] {
                skipped.append(EngineCatalogSkip(
                    location: file, reason: "another copy of \(id) is served from \(winner.path)"))
                continue
            }
            let metadata: EngineGGUFMetadata
            do {
                metadata = try fileSystem.readGGUF(file)
            } catch {
                skipped.append(EngineCatalogSkip(location: file, reason: "unreadable GGUF: \(error)",
                                                 modelID: id))
                continue
            }
            guard let context = metadata.contextLength, context > 0 else {
                skipped.append(EngineCatalogSkip(location: file,
                                                 reason: "GGUF header has no context length", modelID: id))
                continue
            }
            let partSizes = parts.map(fileSystem.size)
            guard metadata.architecture == required.architecture,
                  parts.map(\.lastPathComponent) == required.files.map(\.fileName),
                  partSizes == required.files.map(\.sizeBytes) else {
                skipped.append(EngineCatalogSkip(location: file,
                    reason: "The model files don't match the required architecture or size. Verify the installation.",
                    modelID: id))
                continue
            }
            models.append(EngineModelDescriptor(
                id: id,
                displayName: slot.displayName,
                engine: .llamaCpp,
                format: .gguf(metadata),
                location: file,
                sizeBytes: partSizes.reduce(0, +),
                contextLength: context,
                product: slot))
            winners[slot] = file
        }

        var projectors = ProjectorSearch(fileSystem: fileSystem,
                                         otherDirectories: ggufDirectories.map(\.standardizedFileURL))
        models = models.map { descriptor in
            guard case .gguf(let metadata) = descriptor.format else { return descriptor }
            return descriptor.pairing(projectors.projector(for: descriptor, metadata: metadata))
        }

        return EngineCatalog(models: models, skipped: skipped)
    }

    /// Discovery over the default roots and GGUF directories.
    public static func discoverDefault(explicitModel: URL? = nil,
                                       physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory)
        -> EngineCatalog {
        discover(ggufDirectories: defaultGGUFDirectories(roots: defaultRoots()),
                 explicitModel: explicitModel, physicalMemory: physicalMemory)
    }

    // MARK: Helpers

    /// Finds Gemma's pinned vision projector: beside the model first, then in
    /// the other GGUF directories (the app downloads into `~/llm-models/gguf`
    /// while the model may sit in another library root). It must have a vision
    /// encoder whose projection width is the model's embedding width. The other
    /// models are text only. Headers are read once per file.
    struct ProjectorSearch {
        let fileSystem: FileSystem
        let otherDirectories: [URL]
        private var candidates: [String: [URL]] = [:]
        private var headers: [String: EngineGGUFProjector?] = [:]

        init(fileSystem: FileSystem, otherDirectories: [URL] = []) {
            self.fileSystem = fileSystem
            self.otherDirectories = otherDirectories
        }

        mutating func projector(for model: EngineModelDescriptor,
                                metadata: EngineGGUFMetadata) -> EngineVisionProjector? {
            let directory = model.location.deletingLastPathComponent().standardizedFileURL
            guard model.product == .gemma4_12b else { return nil }
            let pin = ProductWeights.gemmaR4Vision
            for root in [directory] + otherDirectories.filter({ $0.path != directory.path }) {
                let matching = projectorFiles(in: root).filter {
                    $0.lastPathComponent == pin.fileName && fileSystem.size($0) == pin.sizeBytes
                }
                if let found = firstFitting(matching, metadata: metadata) { return found }
            }
            return nil
        }

        private mutating func projectorFiles(in directory: URL) -> [URL] {
            if let known = candidates[directory.path] { return known }
            let files = fileSystem.ggufFiles(directory)
                .filter { EngineCatalogDiscovery.isProjectorFileName($0.lastPathComponent) }
                .map(\.standardizedFileURL)
            candidates[directory.path] = files
            return files
        }

        private mutating func firstFitting(_ files: [URL], metadata: EngineGGUFMetadata) -> EngineVisionProjector? {
            for file in files {
                if headers[file.path] == nil {
                    headers[file.path] = .some((try? fileSystem.readGGUF(file))?.projector)
                }
                guard let header = headers[file.path] ?? nil, header.hasVisionEncoder,
                      let width = metadata.embeddingLength,
                      header.projectionDimension == width else { continue }
                return EngineVisionProjector(location: file, sizeBytes: fileSystem.size(file))
            }
            return nil
        }
    }

    /// `Foo-Bar.Q4.gguf` → `foo-bar.q4`.
    static func ggufModelID(fileName: String) -> String {
        let base = fileName.lowercased().hasSuffix(".gguf") ? String(fileName.dropLast(5)) : fileName
        return base.lowercased()
    }

    /// llama.cpp's split naming, `<name>-00001-of-00003.gguf`, parsed into
    /// `<name>`, the part's 1-based index and the part count; nil for any
    /// other name.
    static func splitShard(_ fileName: String) -> (prefix: String, index: Int, count: Int)? {
        guard let match = fileName.firstMatch(of: /^(.+)-(\d{5})-of-(\d{5})\.(?i:gguf)$/),
              let index = Int(match.2), let count = Int(match.3),
              index >= 1, index <= count else { return nil }
        return (String(match.1), index, count)
    }

    /// The file name of part `index` of `count` of a split GGUF.
    static func splitShardName(prefix: String, index: Int, count: Int) -> String {
        "\(prefix)-\(String(format: "%05d", index))-of-\(String(format: "%05d", count)).gguf"
    }

    private static func unique(_ urls: [URL]) -> [URL] {
        var seen = Set<String>()
        return urls.filter { seen.insert($0.path).inserted }
    }

    /// `.gguf` files directly in `directory` that are, or link to, regular
    /// files, in path order. A symlink keeps its own path as the location.
    public static func ggufFiles(in directory: URL) -> [URL] {
        guard let contents = try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles])
        else { return [] }
        return contents.filter {
            $0.pathExtension.lowercased() == "gguf"
                && (try? $0.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey])
                    .isRegularFile) == true
        }.sorted { $0.path < $1.path }
    }

    /// Size of a regular file, or the sum over the regular files under a
    /// directory. Metadata only.
    public static func bytesOnDisk(_ url: URL) -> UInt64 {
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .fileSizeKey]
        if let values = try? url.resolvingSymlinksInPath().resourceValues(forKeys: keys),
           values.isRegularFile == true {
            return UInt64(values.fileSize ?? 0)
        }
        guard let walker = FileManager.default.enumerator(at: url, includingPropertiesForKeys: Array(keys))
        else { return 0 }
        var total: UInt64 = 0
        for case let file as URL in walker {
            if let values = try? file.resourceValues(forKeys: keys), values.isRegularFile == true {
                total += UInt64(values.fileSize ?? 0)
            }
        }
        return total
    }

    /// Nearest ancestor that is this package's checkout: `Package.swift`
    /// beside `Sources/Mference` and `Sources/MferenceServer`.
    private static func packageRoot(startingAt start: URL, fileExists: (String) -> Bool) -> URL? {
        var candidatePath = start.standardizedFileURL.path
        while true {
            let candidate = URL(fileURLWithPath: candidatePath, isDirectory: true)
            if fileExists(candidate.appendingPathComponent("Package.swift").path),
               fileExists(candidate.appendingPathComponent("Sources/Mference", isDirectory: true).path),
               fileExists(candidate.appendingPathComponent("Sources/MferenceServer", isDirectory: true).path) {
                return candidate
            }
            let parentPath = (candidatePath as NSString).deletingLastPathComponent
            if parentPath.isEmpty || parentPath == candidatePath { return nil }
            candidatePath = parentPath
        }
    }
}
