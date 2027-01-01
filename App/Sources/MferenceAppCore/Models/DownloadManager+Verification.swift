import Darwin
import Foundation
import Synchronization

/// Metadata only. Reject file-provider placeholders before opening them and
/// use a nonblocking, no-follow descriptor to check the identity at open.
struct LocalModelFile: Equatable, Sendable {
    let device: dev_t
    let inode: ino_t
    let size: UInt64
    let seconds, nanos: Int
    let owner: uid_t
    let links: nlink_t

    /// The name is occupied even if it is a broken link or unreadable.
    static func isPresent(_ url: URL) -> Bool {
        var info = stat()
        return lstat(url.path, &info) == 0 || errno != ENOENT
    }

    init?(_ url: URL) {
        var info = stat()
        guard url.isFileURL, lstat(url.path, &info) == 0 else { return nil }
        self.init(info)
    }

    private init?(_ info: stat) {
        guard info.st_mode & S_IFMT == S_IFREG, info.st_flags & UInt32(SF_DATALESS) == 0,
              info.st_size >= 0 else { return nil }
        device = info.st_dev
        inode = info.st_ino
        size = UInt64(info.st_size)
        seconds = info.st_ctimespec.tv_sec
        nanos = info.st_ctimespec.tv_nsec
        owner = info.st_uid
        links = info.st_nlink
    }

    func openForReading(_ file: URL) throws -> FileHandle {
        let fd = open(file.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw DownloadError.existingFile(file.lastPathComponent) }
        var info = stat()
        guard fstat(fd, &info) == 0, Self(info) == self else {
            close(fd)
            throw DownloadError.existingFile(file.lastPathComponent)
        }
        return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }
}

extension DownloadManager {
    /// Custom model directories remain read-only. Reuse verification in this
    /// process until any of the files or the expected pins changes.
    final class DiscoveryCache: Sendable {
        private let files = Mutex<[URL: [FileStamp]]>([:])
        func matches(_ url: URL, _ stamps: [FileStamp]) -> Bool {
            files.withLock { $0[url] == stamps }
        }
        func record(_ url: URL, _ stamps: [FileStamp]) {
            files.withLock { $0[url] = stamps }
        }
    }

    /// A receipt is a disposable local cache. Foreign files, stale links,
    /// directories and malformed bytes must survive a verification or removal.
    struct VerificationReceipt: Sendable {
        private static let limit = 16_384
        private let url: URL
        private let identity: LocalModelFile?
        let recorded: [FileStamp]?

        init(_ url: URL) {
            self.url = url
            if let item = LocalModelFile(url), item.size > 0, item.size < Self.limit,
               item.links == 1, item.owner == geteuid(), Self.localFolder(url),
               let records = try? Self.read(url, file: item), !records.isEmpty {
                identity = item
                recorded = records
            } else {
                identity = nil
                recorded = nil
            }
        }

        private static func localFolder(_ url: URL) -> Bool {
            let folder = url.deletingLastPathComponent()
            var info = stat()
            guard folder.isFileURL, lstat(folder.path, &info) == 0, info.st_mode & S_IFMT == S_IFDIR,
                  info.st_flags & UInt32(SF_DATALESS) == 0 else { return false }
            return (try? folder.resourceValues(forKeys: [.volumeIsLocalKey]).volumeIsLocal) == true
        }

        private static func read(_ url: URL, file: LocalModelFile) throws -> [FileStamp] {
            let handle = try file.openForReading(url)
            defer { try? handle.close() }
            let count = Int(file.size)
            var data = Data(capacity: count)
            while data.count < count {
                guard let part = try handle.read(upToCount: count - data.count), !part.isEmpty else { return [] }
                data.append(part)
            }
            guard LocalModelFile(url) == file else { return [] }
            return try JSONDecoder().decode([FileStamp].self, from: data)
        }

        func save(_ stamps: [FileStamp], source: DownloadSource? = nil) {
            if let pins = recorded?.map(\.pin), pins != stamps.map(\.pin) {
                // Only the two known pairs can replace each other's receipt.
                guard let source, let earlier = source.earlier else { return }
                let known = [source, earlier].map { [$0.sha256] + $0.parts.map(\.sha256) }
                guard known.contains(pins), known.contains(stamps.map(\.pin)) else { return }
            }
            guard !stamps.isEmpty, stamps != recorded, Self.localFolder(url),
                  let data = try? JSONEncoder().encode(stamps), data.count < Self.limit else { return }
            let staged = url.deletingLastPathComponent().appending(path: ".verification-\(UUID().uuidString)")
            guard (try? data.write(to: staged, options: .withoutOverwriting)) != nil else { return }
            defer { _ = unlink(staged.path) }
            if let identity {
                // Only refresh a recognized receipt that hasn't changed while
                // we were hashing. Never replace an unrelated item.
                guard LocalModelFile(url) == identity else { return }
                _ = renamex_np(staged.path, url.path, UInt32(RENAME_SWAP))
            } else {
                _ = renamex_np(staged.path, url.path, UInt32(RENAME_EXCL))
            }
        }

        func remove(for pins: [String]) {
            guard let identity, recorded?.map(\.pin) == pins, LocalModelFile(url) == identity else { return }
            _ = unlink(url.path)
        }
    }
}
