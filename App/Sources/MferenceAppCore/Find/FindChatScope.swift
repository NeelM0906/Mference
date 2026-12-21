import Foundation

/// A match can go stale between retrieval, a follow-up question and approval.
struct FindFileVersion: Codable, Sendable, Hashable {
    let modified: Date
    let size: Int64
    let inode: Int64
    let device: Int64
    let contentHash: String?

    init(_ file: FindIndex.FileRecord) {
        modified = file.modified
        size = file.size
        inode = file.inode
        device = file.device
        contentHash = file.contentHash
    }
}

/// Check current scope, index and live metadata. The watcher can lag a
/// file replacement. This does not open the document or rerun the search.
struct FindChatScope: Sendable, Equatable {
    let roots: [URL]
    let rules: FindCrawlRules
    let photos: Bool

    func contains(_ url: URL, version: FindFileVersion?, in index: FindIndex) async -> Bool {
        guard url.isFileURL, let version, let stored = try? await index.file(path: url.path),
              stored.state != .pending, FindFileVersion(stored) == version else { return false }
        if FindPhotos.isLibraryItem(url) { return photos && stored.root == FindPhotos.rootPath }
        guard let root = roots.first(where: { $0.path == stored.root }),
              !FindCrawler.isInsideSkippedFolder(url, root: root, rules: rules),
              !FindCrawler.isInsideSkippedFolder(url.resolvingSymlinksInPath(),
                                                 root: root.resolvingSymlinksInPath(), rules: rules),
              let live = FindCrawler.entry(for: URL(filePath: stored.path), rules: rules) else { return false }
        return live.modified.timeIntervalSince1970 == version.modified.timeIntervalSince1970
            && live.size == version.size && live.inode == version.inode && live.device == version.device
    }
}
