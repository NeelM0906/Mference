import Darwin
import Foundation
import MferenceEngine

/// All three Mac products are GGUF. Probe their exact filenames in the
/// usual library roots, without enumerating other files or native installs.
/// Validate a source and its companion parts before parsing a GGUF header.
struct AppCatalog: Sendable {
    let fileSystem: EngineCatalogDiscovery.FileSystem

    init(sources: [DownloadSource] = Array(DownloadSource.product.values) + Array(DownloadSource.imageUnderstanding.values),
         managed: URL = DownloadSource.defaultDestination,
         read: @escaping @Sendable (URL) throws -> EngineGGUFMetadata = EngineCatalogDiscovery.FileSystem.live.readGGUF) {
        let primary = Dictionary(uniqueKeysWithValues: sources.map { ($0.localFileName, $0) })
        let names = (Array(primary.keys) + sources.flatMap { $0.parts.map(\.localFileName) }).sorted()
        let cache = DownloadManager.DiscoveryCache()
        var files = EngineCatalogDiscovery.FileSystem.live
        files.childDirectories = { _ in [] }
        files.ggufFiles = { directory in
            guard directory.isFileURL else { return [] }
            var root = stat()
            guard lstat(directory.path, &root) == 0, root.st_flags & UInt32(SF_DATALESS) == 0 else { return [] }
            return names.compactMap { name in
                let url = directory.appending(path: name, directoryHint: .notDirectory)
                var entry = stat()
                // Return a present but unreadable candidate as well. This
                // lets the picker distinguish a bad installation from none.
                return lstat(url.path, &entry) == 0 ? url : nil
            }
        }
        files.size = { LocalModelFile($0)?.size ?? 0 }
        files.readGGUF = { url in
            guard let pin = primary[url.lastPathComponent],
                  DownloadManager.discoveryProblem(pin, at: url, in: managed, cache: cache) == nil else {
                throw DownloadError.existingFile(url.lastPathComponent)
            }
            return try read(url)
        }
        fileSystem = files
    }

    func discover(roots: [URL] = EngineCatalogDiscovery.defaultRoots(),
                  home: URL = FileManager.default.homeDirectoryForCurrentUser,
                  physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> EngineCatalog {
        let directories = EngineCatalogDiscovery.defaultGGUFDirectories(roots: roots, homeDirectoryURL: home)
        return EngineCatalogDiscovery.discover(roots: [], ggufDirectories: directories, scope: .product,
                                               fileSystem: fileSystem, physicalMemory: physicalMemory)
    }
}
