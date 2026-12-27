import Foundation
import Testing
import Tokenizers
@testable import Mference

extension MFTokenizer {
    /// The committed ChatML tokenizer fixture: the special tokens over a
    /// byte-level toy vocabulary. It needs no network or Hub cache.
    static func chatMLFixture() async throws -> MFTokenizer {
        try await fixture("ChatMLTokenizer")
    }

    /// The committed MiniCPM5 tokenizer fixture: the dialect's special tokens
    /// over a toy vocabulary.
    static func miniCPMFixture() async throws -> MFTokenizer {
        try await fixture("MiniCPMTokenizer")
    }

    private static func fixture(_ name: String) async throws -> MFTokenizer {
        let folder = try #require(Bundle.module.url(forResource: name, withExtension: nil,
                                                    subdirectory: "Fixtures"))
        return try MFTokenizer(tokenizer: try await AutoTokenizer.from(modelFolder: folder))
    }
}

/// Text deltas for a token stream, holding back an unfinished UTF-8 sequence,
/// as the generation loop hands them to the decoder.
struct TestDetokenizer {
    private let tokenizer: MFTokenizer
    private var ids: [Int32] = []
    private var emitted = ""

    init(tokenizer: MFTokenizer) { self.tokenizer = tokenizer }

    mutating func push(_ id: Int32) -> String {
        ids.append(id)
        let text = tokenizer.decode(ids)
        guard !text.unicodeScalars.reversed().prefix(3).contains("\u{FFFD}") else { return "" }
        return advance(to: text)
    }

    mutating func flush() -> String {
        advance(to: tokenizer.decode(ids))
    }

    private mutating func advance(to text: String) -> String {
        let delta = String(text.unicodeScalars.dropFirst(emitted.unicodeScalars.count))
        emitted = text
        return delta
    }
}
