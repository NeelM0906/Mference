import CryptoKit
import Foundation
import Testing
@testable import MferenceEngine

@Suite struct DocumentProductScopeTests {
    @Test func redirectCannotUseThePreviousProductsFile() throws {
        let id = UUID()
        let key = SymmetricKey(size: .bits256)
        func slot(_ product: EngineProductSlot) throws -> EnginePrefixFile {
            let weights = try #require(product.weights?.files.first)
            let hex = Array(weights.sha256.utf8)
            let digest = Data(stride(from: 0, to: 64, by: 2).compactMap {
                UInt8(String(decoding: hex[$0...($0 + 1)], as: UTF8.self), radix: 16)
            })
            return try #require(EnginePrefixFile(directory: FileManager.default.temporaryDirectory,
                                                 conversation: id, key: key,
                                                 verifiedModelSHA256: digest, byteLimit: 1 << 20))
        }
        let a = try slot(.gemma4_12b)
        let b = try slot(.minicpm5_15b)
        #expect(a.modelDigest != b.modelDigest)
        #expect(a.admitted(for: .gemma4_12b)?.modelDigest == a.modelDigest)
        #expect(b.admitted(for: .minicpm5_15b)?.modelDigest == b.modelDigest)
        #expect(a.admitted(for: .minicpm5_15b) == nil)
        #expect(b.admitted(for: .gemma4_12b) == nil)
        #expect(a.admitted(for: .swiftQwen4) == nil)
        #expect(a.admitted(for: nil) == nil)
    }
}
