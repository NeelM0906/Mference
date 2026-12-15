import Darwin
import Foundation
@testable import MferenceEngine
import Testing

struct QwenRollingStoreTests {
    @Test func refusesUnsupportedLayoutAndTruncatedStorage() throws {
        #expect(QwenRollingStore(scope: UUID(), hot: 8192, batch: 8, positions: 65_536, precision: .f16) == nil)
        #expect(QwenRollingStore(scope: UUID(), hot: 8192, batch: 4, positions: 65_536, precision: .q4_0) == nil)
        #expect(QwenRollingStore(scope: UUID(), hot: 8192, batch: 32, positions: 65_536, precision: .q4_0) == nil)
        let store = try #require(QwenRollingStore(scope: UUID(), hot: 8192, batch: 8,
                                                  positions: 65_536, precision: .q4_0))
        // A short read must never expose any portion of the stored bytes.
        #expect(ftruncate(store.fd, 0) == 0)
        var back = [UInt8](repeating: 7, count: store.row * 64)
        let ok = back.withUnsafeMutableBytes { store.transfer($0, layer: 0, page: 0, write: false) }
        #expect(!ok && store.failed && back.allSatisfy { $0 == 7 })
    }

    @Test func authenticatedPagesAreBoundToTheLayerAndLifetime() throws {
        for format: EngineKVCacheType in [.q4_0, .q8_0] {
            let store = try #require(QwenRollingStore(scope: UUID(), hot: 8192, batch: 8,
                                                      positions: 65_536, precision: format))
            var request = EngineRequest(messages: [], maximumCompletionTokens: 16)
            #expect(!store.permits(request))
            request.qwenPagingScope = UUID()
            #expect(!store.permits(request))
            request.qwenPagingScope = store.scope
            #expect(store.permits(request))
            request.media = [0: [try #require(EngineMedia(width: 1, height: 1, rgb: Data([0, 0, 0])))]]
            #expect(!store.permits(request))
            request.media = [:]
            let count = store.row * 64
            var info = stat()
            #expect(fstat(store.fd, &info) == 0)
            #expect(info.st_nlink == 0)
            #expect((fcntl(store.fd, F_GETFD) & FD_CLOEXEC) != 0)
            #expect(count == (format == .q4_0 ? 576 : 1088) * 64)
            var original = [UInt8](repeating: 42, count: count)
            var back = [UInt8](repeating: 0, count: count)
            let wrote = original.withUnsafeMutableBytes { store.transfer($0, layer: 0, page: 0, write: true) }
            #expect(wrote)
            let read = back.withUnsafeMutableBytes { store.transfer($0, layer: 0, page: 0, write: false) }
            #expect(read && back == original)
            var record = [UInt8](repeating: 0, count: store.recordSize)
            let bytes = record.withUnsafeMutableBytes { pread(store.fd, $0.baseAddress!, $0.count, 0) }
            #expect(bytes == store.recordSize)
            #expect(!record.starts(with: original))
            let offset = off_t(store.pages * store.recordSize)
            let moved = record.withUnsafeBytes { pwrite(store.fd, $0.baseAddress!, $0.count, offset) }
            #expect(moved == bytes)
            let forged = back.withUnsafeMutableBytes { store.transfer($0, layer: 1, page: 0, write: false) }
            #expect(!forged && store.failed)
            #expect(!store.permits(request))
            #expect(store.reads == 1 && store.writes == 1)
        }
    }
}
