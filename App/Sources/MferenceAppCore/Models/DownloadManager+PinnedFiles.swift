import CryptoKit
import Darwin
import Foundation

/// Multi-file pinned packages (Notes spec 7): the speech models are folders
/// of many files, each pinned by size and SHA-256. They download through the
/// same resumable, verified, host-checked transfer as the GGUF models
/// (`RangeDownload`); the package bookkeeping lives in `SpeechModelInstaller`.
extension DownloadManager {
    /// One file of a pinned package.
    public struct PinnedFile: Sendable, Hashable {
        public var url: URL
        /// Where the verified file goes; `<destination>.part` holds bytes so far.
        public var destination: URL
        public var size: UInt64
        /// Lowercase hex.
        public var sha256: String

        public init(url: URL, destination: URL, size: UInt64, sha256: String) {
            self.url = url
            self.destination = destination
            self.size = size
            self.sha256 = sha256.lowercased()
        }

        // Split GGUF transfers can reserve a separate name when a foreign
        // file occupies the default partial. Other pinned packages use the default.
        var splitStage: SplitStage?
        public var partURL: URL { splitStage?.body ?? destination.appendingPathExtension("part") }

        /// Bind a successful hash to the actual file and pin. A replacement,
        /// truncation or in-place write invalidates the status cache.
        func stamp() throws -> FileStamp {
            guard let info = LocalModelFile(destination), info.size == size else {
                throw DownloadError.existingFile(destination.lastPathComponent)
            }
            return FileStamp(pin: sha256, device: info.device, inode: info.inode,
                             seconds: info.seconds, nanos: info.nanos)
        }

        /// Called from catalog discovery's blocking worker, or the detached
        /// task below. Validate the same file before and after the read.
        func verifyBytes() throws -> FileStamp {
            let before = try stamp()
            var hasher = SHA256()
            try DownloadManager.hash(file: destination, length: size, into: &hasher)
            try Task.checkCancellation()
            let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
            guard digest == sha256, try stamp() == before else {
                throw DownloadError.existingFile(destination.lastPathComponent)
            }
            return before
        }

        func verifyExisting() async throws -> FileStamp {
            let hashing = Task.detached { try verifyBytes() }
            return try await withTaskCancellationHandler {
                try await hashing.value
            } onCancel: {
                hashing.cancel()
            }
        }
    }

    struct FileStamp: Codable, Equatable, Sendable {
        let pin: String
        let device: dev_t
        let inode: ino_t
        let seconds: Int
        let nanos: Int
    }

    /// Downloads `file` (continuing its `.part` file), checks size and
    /// SHA-256, then moves it into place, so the destination only ever holds
    /// a verified file. A mismatch deletes the bytes and throws
    /// `sizeMismatch` / `checksumMismatch`; cancellation keeps them for a
    /// resume. `progress` reports the bytes of this file on disk.
    public static func fetchPinned(_ file: PinnedFile, allowedHosts: [String],
                                   configuration: URLSessionConfiguration = .ephemeral,
                                   repairManagedFile: Bool = false,
                                   progress: @escaping @Sendable (UInt64) -> Void) async throws {
        let manager = FileManager.default
        var replacing = false
        if manager.fileExists(atPath: file.destination.path) {
            do {
                _ = try await file.verifyExisting()
                return
            } catch DownloadError.existingFile where repairManagedFile {
                // Only the app-owned speech package opts in. Keep the old
                // file until its replacement has passed both checks.
                var info = stat()
                guard lstat(file.destination.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
                    throw DownloadError.existingFile(file.destination.lastPathComponent)
                }
                replacing = true
            }
        }
        let part = file.partURL
        let staged = file.splitStage?.owned
        if file.splitStage != nil {
            guard let staged, staged.size <= file.size else { throw DownloadError.existingFile(part.lastPathComponent) }
        }
        do {
            try manager.createDirectory(at: part.deletingLastPathComponent(), withIntermediateDirectories: true)
            if !manager.fileExists(atPath: part.path) {
                guard manager.createFile(atPath: part.path, contents: nil) else {
                    throw DownloadError.file("cannot create \(part.lastPathComponent)")
                }
            }
        } catch let error as DownloadError {
            throw error
        } catch {
            throw DownloadError.file(error.localizedDescription)
        }
        var existing = fileSize(part)
        if let staged, existing != staged.size { throw DownloadError.existingFile(part.lastPathComponent) }
        if existing > file.size {
            try? manager.removeItem(at: part)
            _ = manager.createFile(atPath: part.path, contents: nil)
            existing = 0
        }
        progress(existing)
        // Bytes already on disk are hashed first, off the caller's executor.
        let resumeLength = existing
        let hashing = Task.detached {
            var hasher = SHA256()
            try hash(file: part, length: resumeLength, into: &hasher)
            return hasher
        }
        let hasher = try await withTaskCancellationHandler {
            try await hashing.value
        } onCancel: {
            hashing.cancel()
        }
        try Task.checkCancellation()
        if let staged, file.splitStage?.owned != staged { throw DownloadError.existingFile(part.lastPathComponent) }
        let outcome: RangeDownload.Outcome
        if existing == file.size {
            outcome = RangeDownload.Outcome(length: existing,
                                            sha256: hasher.finalize().map { String(format: "%02x", $0) }.joined())
        } else {
            outcome = try await RangeDownload.run(url: file.url, file: part, offset: existing, hasher: hasher,
                                                  allowedHosts: allowedHosts, configuration: configuration,
                                                  progress: progress)
        }
        if let staged {
            guard let current = file.splitStage?.owned, current.device == staged.device,
                  current.inode == staged.inode, current.size == outcome.length else {
                throw DownloadError.existingFile(part.lastPathComponent)
            }
        }
        guard outcome.length == file.size else {
            try? manager.removeItem(at: part)
            throw DownloadError.sizeMismatch(expected: file.size, actual: outcome.length)
        }
        guard outcome.sha256 == file.sha256 else {
            try? manager.removeItem(at: part)
            throw DownloadError.checksumMismatch
        }
        do {
            if replacing {
                _ = try manager.replaceItemAt(file.destination, withItemAt: part)
            } else {
                try manager.moveItem(at: part, to: file.destination)
            }
        } catch {
            throw DownloadError.file(error.localizedDescription)
        }
    }
}
