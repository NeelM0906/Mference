import CryptoKit
import Darwin
import Foundation
import LlamaCpp
import Mference

/// Session-only backing for an in-process Qwen 4 context. The file has no
/// pathname after creation. Separate keys and page identities for each load.
/// All calls run synchronously on the single model's ordered graph.
final class QwenRollingStore {
    let scope: UUID
    let hot: Int
    let batch: Int
    let fd: Int32
    let positions: Int
    let recordSize: Int
    let pages: Int
    let row: Int
    private let key = SymmetricKey(size: .bits256)
    private static let diskMargin = 4 << 30
    private(set) var reads: UInt64 = 0
    private(set) var writes: UInt64 = 0
    private(set) var failed = false

    init?(scope: UUID, hot: Int, batch: Int, positions: Int, precision: EngineKVCacheType, directory: URL = FileManager.default.temporaryDirectory) {
        guard positions > 32_768, positions <= 1_048_576, precision != .f16,
              hot >= 8_192, hot < positions, hot % 64 == 0,
              (8...64).contains(batch), hot + batch * 2_048 < positions else { return nil }
        self.scope = scope
        self.hot = hot
        self.batch = batch
        self.positions = positions
        row = Int(precision.bytes(f16Bytes: 2048))
        recordSize = 64 * row + 28
        pages = (positions + 63) / 64
        let bytes = 11 * pages * recordSize
        guard let space = try? directory.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity,
              space > bytes + Self.diskMargin else { return nil }
        var name = Array(directory.appendingPathComponent("mf-qsa-XXXXXX").path.utf8CString)
        let descriptor = mkstemp(&name)
        guard descriptor >= 0 else { return nil }
        let removed = name.withUnsafeBufferPointer { unlink($0.baseAddress!) }
        guard removed == 0, fcntl(descriptor, F_SETFD, FD_CLOEXEC) >= 0,
              ftruncate(descriptor, off_t(bytes)) == 0 else {
            close(descriptor)
            return nil
        }
        fd = descriptor
    }

    deinit { close(fd) }

    func transfer(_ buffer: UnsafeMutableRawBufferPointer, layer: Int, page: Int, write: Bool) -> Bool {
        guard !failed, !Task.isCancelled, LiveMemoryBudget.shared.pressure != .critical,
              layer >= 0, layer < 11, page >= 0, page < pages, buffer.count == recordSize - 28,
              let ptr = buffer.baseAddress else { failed = true; return false }
        var id = Int64(layer * pages + page).littleEndian
        let aad = withUnsafeBytes(of: &id) { Data($0) }
        let start = off_t(layer * pages + page) * off_t(recordSize)
        do {
            if write {
                // Sparse file creation does not reserve free disk space.
                // Recheck every 128 page writes, including the first.
                if writes % 128 == 0 {
                    var stat = statfs()
                    guard fstatfs(fd, &stat) == 0,
                          UInt64(stat.f_bavail) * UInt64(stat.f_bsize) > UInt64(Self.diskMargin + 128 * recordSize)
                    else { failed = true; return false }
                }
                guard let record = try AES.GCM.seal(Data(buffer), using: key, authenticating: aad).combined,
                      record.count == recordSize,
                      record.withUnsafeBytes({ pwrite(fd, $0.baseAddress!, $0.count, start) }) == recordSize
                else { failed = true; return false }
                writes += 1
            } else {
                var record = Data(count: recordSize)
                guard record.withUnsafeMutableBytes({ pread(fd, $0.baseAddress!, $0.count, start) }) == recordSize
                else { failed = true; return false }
                let box = try AES.GCM.SealedBox(combined: record)
                let opened = try AES.GCM.open(box, using: key, authenticating: aad)
                guard opened.count == buffer.count else { failed = true; return false }
                opened.copyBytes(to: ptr.assumingMemoryBound(to: UInt8.self), count: buffer.count)
                reads += 1
            }
            return true
        } catch {
            failed = true
            return false
        }
    }

    func permits(_ request: EngineRequest) -> Bool {
        !failed && !request.hasMedia && request.qwenPagingScope == scope
    }

    var binding: mference_qsa_io {
        var io = mference_qsa_io()
        io.hot = UInt32(hot)
        io.batch = UInt32(batch)
        io.limit = UInt32(positions)
        io.user = Unmanaged.passUnretained(self).toOpaque()
        io.transfer = { user, layer, page, bytes, size, write in
            guard let user, let bytes else { return false }
            let store = Unmanaged<QwenRollingStore>.fromOpaque(user).takeUnretainedValue()
            return store.transfer(UnsafeMutableRawBufferPointer(start: bytes, count: size),
                                  layer: Int(layer), page: Int(page), write: write)
        }
        return io
    }
}
