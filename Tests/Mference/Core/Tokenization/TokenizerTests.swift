import Foundation
import Testing
@testable import Mference

/// Encode and decode on the committed ChatML tokenizer fixture.
@Suite("Tokenizer")
struct TokenizerTests {
    let tok: MFTokenizer

    init() async throws {
        self.tok = try await MFTokenizer.chatMLFixture()
    }

    @Test("Stop-token set covers EOS and end-of-turn")
    func stopTokens() {
        #expect(tok.stopTokenIDs.contains(tok.eosID))
        #expect(tok.stopTokenIDs.contains(tok.endOfTurnID))
        #expect(tok.stopTokenIDs.count == 2)
    }

    // MARK: - Encode / decode

    @Test("Round-trip ASCII", arguments: [
        "Hello, world.",
        "The quick brown fox jumps over the lazy dog.",
        "code:  let x = 42;  // comment",
        "numbers 0 1 2 3 4 5 6 7 8 9",
    ])
    func roundTripASCII(_ text: String) {
        let ids = tok.encode(text, addBOS: false)
        #expect(tok.decode(ids) == text)
    }

    @Test("Round-trip multi-byte UTF-8", arguments: [
        "你好，世界。",
        "漢字",
        "🦝 raccoon emoji",
        "mixed 漢 and 🦝 and a",
        "Здравствуй",
    ])
    func roundTripMultibyte(_ text: String) {
        let ids = tok.encode(text, addBOS: false)
        #expect(tok.decode(ids) == text)
    }

    @Test("ChatML never prepends a BOS")
    func addBOSIsANoOp() {
        #expect(tok.encode("x", addBOS: true) == tok.encode("x", addBOS: false))
        #expect(tok.encode("", addBOS: true).isEmpty)
    }

    @Test("Decoding strips special tokens when requested")
    func decodeStripsSpecial() {
        let ids = [tok.endOfTurnID] + tok.encode("hi", addBOS: false)
        let withoutSpecial = tok.decode(ids, skipSpecialTokens: true)
        #expect(withoutSpecial == "hi")
    }
}
