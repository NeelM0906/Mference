import CryptoKit
import Foundation
import Testing
@testable import MferenceEngine

@Suite struct EnginePrefixFileTests {
    @Test func aDiskRestoreMustSaveAtLeastHalfAPrefix() {
        #expect(EnginePrefixFile.worthRestoring(2_048, replacing: 0))
        #expect(EnginePrefixFile.worthRestoring(4_096, replacing: 93))
        #expect(EnginePrefixFile.worthRestoring(4_096, replacing: 2_048))
        #expect(!EnginePrefixFile.worthRestoring(4_096, replacing: 2_049))
        #expect(!EnginePrefixFile.worthRestoring(4_096, replacing: 4_096))
        #expect(!EnginePrefixFile.worthRestoring(4_096, replacing: 5_000))
        #expect(!EnginePrefixFile.worthRestoring(0, replacing: 0))
        #expect(!EnginePrefixFile.worthRestoring(2_049, replacing: 0))
    }

    @Test func aRejectedFirstChunkKeepsTheCurrentSequence() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try Data().write(to: url, options: .withoutOverwriting)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try FileHandle(forUpdating: url)
        defer { try? file.close() }
        let key = SymmetricKey(size: .bits256)
        let binding = Data([42])
        let writer = PrefixChunks(file, key, binding)
        var bytes = [UInt8](repeating: 15, count: 64)
        let size = writer.chunk(&bytes, 64, restore: false)
        #expect(size == 64)
        try file.seek(toOffset: 0)
        let mismatch = PrefixChunks(file, key, Data([43]))
        let rejected = mismatch.chunk(&bytes, 64, restore: true)
        #expect(rejected == 0)
        #expect(mismatch.index == 0)
        try file.seek(toOffset: 0)
        let good = PrefixChunks(file, key, binding)
        let accepted = good.chunk(&bytes, 64, restore: true)
        #expect(accepted == 64)
        #expect(good.index == 1)
        let truncated = good.chunk(&bytes, 64, restore: true)
        #expect(truncated == 0)
        #expect(good.index == 1)
    }

    @Test func scopeAndFormatBindToExactTokens() throws {
        let key = SymmetricKey(size: .bits256)
        let root = FileManager.default.temporaryDirectory
        let id = UUID()
        func file(_ id: UUID, _ model: UInt8) throws -> EnginePrefixFile {
            try #require(EnginePrefixFile(directory: root, conversation: id, key: key,
                                          verifiedModelSHA256: Data(repeating: model, count: 32),
                                          byteLimit: 1 << 24))
        }
        let cache = try file(id, 1)
        defer { try? cache.remove() }
        #expect(cache.saveBoundary(count: 4_500, reused: 100) == 4_096)
        #expect(cache.saveBoundary(count: 4_500, reused: 4_096) == nil)
        try Data().write(to: cache.url, options: .withoutOverwriting)
        #expect(cache.saveBoundary(count: 4_500, reused: 100) == nil)
        #expect(cache.saveBoundary(count: 4_500, reused: 0) == 4_096)
        let salt = Data([1,2,3])
        let first = cache.binding([1,2,3], format: .q4_0, salt: salt)
        #expect(first != cache.binding([1,2,4], format: .q4_0, salt: salt))
        #expect(first != cache.binding([1,2,3], format: .q8_0, salt: salt))
        #expect(first != cache.binding([1,2,3], format: .q4_0, salt: Data()))
        let other = try file(UUID(), 1)
        let replaced = try file(id, 2)
        #expect(first != other.binding([1,2,3], format: .q4_0, salt: salt))
        #expect(first != replaced.binding([1,2,3], format: .q4_0, salt: salt))
        #expect(EnginePrefixFile.boundary(2_048) == nil)
        #expect(EnginePrefixFile.boundary(2_049) == 2_048)
        #expect(EnginePrefixFile.boundary(32_768) == 30_720)
    }

    @Test func ciphertextRejectsWrongKeyReorderingAndDamage() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try Data().write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try FileHandle(forUpdating: url)
        defer { try? file.close() }
        let key = SymmetricKey(size: .bits256)
        let binding = Data([8,9])
        let writer = PrefixChunks(file, key, binding)
        var bytes = [UInt8](repeating: 42, count: 64)
        let count = writer.chunk(&bytes, 64, restore: false)
        #expect(count == 64)
        bytes[0] = 3
        let second = writer.chunk(&bytes, 64, restore: false)
        #expect(second == 64)
        try file.seek(toOffset: 0)
        let reader = PrefixChunks(file, key, binding)
        let firstRead = reader.chunk(&bytes, 64, restore: true)
        #expect(firstRead == 64 && bytes[0] == 42)
        let secondRead = reader.chunk(&bytes, 64, restore: true)
        #expect(secondRead == 64 && bytes[0] == 3)
        func rejected(_ offset: UInt64, _ secret: SymmetricKey) throws -> Bool {
            try file.seek(toOffset: offset)
            return PrefixChunks(file, secret, binding).chunk(&bytes, 64, restore: true) == 0
        }
        #expect(try rejected(0, SymmetricKey(size: .bits256)))
        #expect(try rejected(92, key))
        try file.seek(toOffset: 0)
        var ciphertext = try #require(try file.read(upToCount: 92))
        ciphertext[28] ^= 1
        try file.seek(toOffset: 0)
        try file.write(contentsOf: ciphertext)
        #expect(try rejected(0, key))
        try file.truncate(atOffset: 15)
        #expect(try rejected(0, key))
    }
}
