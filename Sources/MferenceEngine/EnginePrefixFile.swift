import CryptoKit
import Foundation
import LlamaCpp
import Mference

/// One private, caller-owned checkpoint per conversation. The caller must
/// supply a durable random key, rotate it on revocation, and remove the file
/// on deletion. Never enabled implicitly by model or app defaults.
public struct EnginePrefixFile: Sendable {
    let directory: URL
    let id: UUID
    let key: SymmetricKey
    let modelDigest: Data
    let byteLimit: Int

    public init?(directory: URL, conversation: UUID, key: SymmetricKey,
                 verifiedModelSHA256: Data, byteLimit: Int) {
        guard directory.isFileURL, key.bitCount == 256, verifiedModelSHA256.count == 32,
              byteLimit > 0 else { return nil }
        self.directory = directory
        id = conversation
        self.key = key
        modelDigest = verifiedModelSHA256
        self.byteLimit = byteLimit
    }

    var url: URL { directory.appendingPathComponent(id.uuidString + ".mfkv") }

    func admitted(for product: EngineProductSlot?) -> Self? {
        // Legacy Quick has no pinned product file. Its caller supplies the identity.
        if product == .quick { return self }
        guard let product, product == .minicpm5_15b || product == .gemma4_12b,
              let files = product.weights?.files, files.count == 1,
              modelDigest.map({ String(format: "%02x", $0) }).joined() == files[0].sha256 else { return nil }
        return self
    }

    public func remove() throws {
        do { try FileManager.default.removeItem(at: url) }
        catch CocoaError.fileNoSuchFile {}
    }

    // Bind every chunk to the exact rendered prefix, verified checkpoint,
    // schema, scope and fresh file identity. The prefix itself stays off disk.
    func binding(_ prefix: ArraySlice<Int32>, format: EngineKVCacheType, salt: Data) -> Data {
        var hash = SHA256()
        hash.update(data: Data("mfkv-v1-74e7f446-\(id)-\(format.rawValue)".utf8))
        hash.update(data: modelDigest)
        hash.update(data: salt)
        prefix.withUnsafeBytes { hash.update(bufferPointer: $0) }
        return Data(hash.finalize())
    }

    /// The first full document boundary is reused across follow-ups.
    /// Leave work for the final batch so the caller always obtains logits.
    static func boundary(_ count: Int) -> Int? {
        let batch = LlamaBackend.logicalBatch
        guard count > batch else { return nil }
        return (count - 1) / batch * batch
    }

    func saveBoundary(count: Int, reused: Int) -> Int? {
        guard let position = Self.boundary(count), position > reused,
              reused == 0 || !FileManager.default.fileExists(atPath: url.path) else { return nil }
        return position
    }

    /// A document checkpoint can displace the live sequence only when
    /// it skips at least half the stored tokens in additional prefill.
    static func worthRestoring(_ position: Int, replacing live: Int) -> Bool {
        position > 0 && position.isMultiple(of: LlamaBackend.logicalBatch) && live <= position / 2
    }

    /// A miss leaves live memory intact. Zero means a transfer began but
    /// could not be completed, so that state must be discarded.
    func restore(_ context: OpaquePointer, prompt: [Int32], format: EngineKVCacheType,
                 replacing live: Int) -> Int? {
        guard let boundary = Self.boundary(prompt.count), live <= boundary / 2, !Task.isCancelled,
              LiveMemoryBudget.shared.pressure == .normal else { return nil }
        do {
            let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
            guard fd >= 0 else { return nil }
            let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            defer { try? file.close() }
            var stat = Darwin.stat()
            guard fstat(fd, &stat) == 0, stat.st_mode & S_IFMT == S_IFREG,
                  stat.st_size <= byteLimit, let header = try file.read(upToCount: 36),
                  header.count == 36 else { return nil }
            let position = Int(header.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }.littleEndian)
            guard position <= boundary, Self.worthRestoring(position, replacing: live) else { return nil }
            let stream = PrefixChunks(file, key, binding(prompt.prefix(position), format: format, salt: header))
            let complete = stream.transfer(context, restore: true)
            // The shim reads the first authenticated chunk before touching KV.
            guard stream.index > 0 else { return nil }
            guard complete, !Task.isCancelled, LiveMemoryBudget.shared.pressure == .normal,
                  (try? file.offset()) == UInt64(stat.st_size),
                  llama_memory_seq_pos_max(llama_get_memory(context), 0) == position - 1 else { return 0 }
            return position
        } catch {
            return nil
        }
    }

    func save(_ context: OpaquePointer, prefix: ArraySlice<Int32>, format: EngineKVCacheType) {
        let size = llama_state_seq_get_size(context, 0)
        guard size > 0, size <= byteLimit, !Task.isCancelled,
              LiveMemoryBudget.shared.pressure == .normal,
              llama_memory_seq_pos_max(llama_get_memory(context), 0) == prefix.count - 1,
              let space = try? directory.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity,
              space > (2 << 30) + size + (size >> 10) else { return }
        let temporary = directory.appendingPathComponent(UUID().uuidString + ".partial")
        let fd = open(temporary.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return }
        let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? file.close(); try? FileManager.default.removeItem(at: temporary) }
        do {
            var n = UInt32(prefix.count).littleEndian
            var header = withUnsafeBytes(of: &n) { Data($0) }
            header.append(SymmetricKey(size: .bits256).withUnsafeBytes { Data($0) })
            try file.write(contentsOf: header)
            let stream = PrefixChunks(file, key, binding(prefix, format: format, salt: header))
            guard stream.transfer(context, restore: false), try file.offset() <= UInt64(byteLimit),
                  !Task.isCancelled else { return }
            try file.synchronize()
            try file.close()
            guard !Task.isCancelled else { return }
            _ = rename(temporary.path, url.path)
        } catch { return }
    }
}

// Synchronous serializer callbacks, confined to the model actor. Each chunk
// must authenticate before the deserializer sees even its first byte.
final class PrefixChunks {
    let file: FileHandle
    let key: SymmetricKey
    let binding: Data
    private(set) var index: UInt64 = 0
    init(_ file: FileHandle, _ key: SymmetricKey, _ binding: Data) {
        self.file = file
        self.key = key
        self.binding = binding
    }

    func transfer(_ context: OpaquePointer, restore: Bool) -> Bool {
        let user = Unmanaged.passUnretained(self).toOpaque()
        return withExtendedLifetime(self) {
            if restore {
                return mference_stream_sequence(context, true, { user, ptr, size in
                    guard let user, let ptr else { return 0 }
                    return Unmanaged<PrefixChunks>.fromOpaque(user).takeUnretainedValue()
                        .chunk(ptr, size, restore: true)
                }, user) > 0
            }
            return mference_stream_sequence(context, false, { user, ptr, size in
                guard let user, let ptr else { return 0 }
                return Unmanaged<PrefixChunks>.fromOpaque(user).takeUnretainedValue()
                    .chunk(ptr, size, restore: false)
            }, user) > 0
        }
    }

    func chunk(_ ptr: UnsafeMutablePointer<UInt8>, _ size: Int, restore: Bool) -> Int {
        guard !Task.isCancelled, LiveMemoryBudget.shared.pressure == .normal else { return 0 }
        var aad = binding
        var offset = index.littleEndian
        withUnsafeBytes(of: &offset) { aad.append(contentsOf: $0) }
        do {
            if restore {
                guard let data = try file.read(upToCount: size + 28), data.count > 28 else { return 0 }
                let box = try AES.GCM.SealedBox(combined: data)
                let plain = try AES.GCM.open(box, using: key, authenticating: aad)
                guard !Task.isCancelled, LiveMemoryBudget.shared.pressure == .normal else { return 0 }
                plain.copyBytes(to: ptr, count: plain.count)
                index += 1
                return plain.count
            }
            guard let sealed = try AES.GCM.seal(Data(bytes: ptr, count: size), using: key,
                                                authenticating: aad).combined else { return 0 }
            try file.write(contentsOf: sealed)
            index += 1
            return size
        } catch { return 0 }
    }
}
