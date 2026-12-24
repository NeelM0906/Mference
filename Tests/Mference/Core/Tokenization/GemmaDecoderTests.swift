import Foundation
import Testing
import Tokenizers
@testable import Mference

private struct StubGemmaTokenizer: Tokenizer {
    let vocab: [String: Int]
    let reverse: [Int: String]

    init(extra: [String: Int] = [:]) {
        var map: [String: Int] = [
            "<pad>": 0, "<eos>": 1, "<bos>": 2,
            "<|tool_call>": 46, "<tool_call|>": 47,
            "<|tool_response>": 48, "<tool_response|>": 49,
            "<|\"|>": 52,
            "<|channel>": 100, "<channel|>": 101,
            "<|turn>": 105, "<turn|>": 106,
            "thought": 200, "\n": 201, "final": 202,
            "plan": 203, "408": 204, "call:": 205,
            "notes_search": 206, "{query:": 207, "dentist": 208, "}": 209,
            "model": 210,
        ]
        for (k, v) in extra { map[k] = v }
        self.vocab = map
        self.reverse = Dictionary(uniqueKeysWithValues: map.map { ($1, $0) })
    }

    var bosToken: String? { "<bos>" }
    var bosTokenId: Int? { vocab["<bos>"] }
    var eosToken: String? { "<eos>" }
    var eosTokenId: Int? { vocab["<eos>"] }
    var unknownToken: String? { nil }
    var unknownTokenId: Int? { nil }
    var hasChatTemplate: Bool { false }

    func tokenize(text: String) -> [String] { [text] }
    func encode(text: String) -> [Int] { encode(text: text, addSpecialTokens: true) }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        vocab[text].map { [$0] } ?? []
    }
    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String {
        tokens.compactMap { id in
            guard let text = reverse[id] else { return nil }
            if skipSpecialTokens && text.hasPrefix("<") && text.hasSuffix(">") { return nil }
            return text
        }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { vocab[token] }
    func convertIdToToken(_ id: Int) -> String? { reverse[id] }
    func applyChatTemplate(messages: [Message]) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool, maxLength: Int?, tools: [ToolSpec]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool, maxLength: Int?, tools: [ToolSpec]?, additionalContext: [String: any Sendable]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
}

@Suite("Gemma 4 dialect and decoder")
struct GemmaDecoderTests {
    private func makeTokenizer() throws -> MFTokenizer {
        try MFTokenizer(tokenizer: StubGemmaTokenizer())
    }

    @Test func detectsGemmaDialectAndResolvesSpecialTokens() throws {
        let tok = try makeTokenizer()
        #expect(tok.dialect == .gemma)
        #expect(tok.bosID == 2)
        #expect(tok.eosID == 1)
        #expect(tok.padID == 0)
        #expect(tok.endOfTurnID == 106)
        #expect(tok.channelStartID == 100)
        #expect(tok.channelEndID == 101)
        #expect(tok.toolCallStartID == 46)
        #expect(tok.toolCallEndID == 47)
        #expect(tok.toolResponseID == 48)
        #expect(tok.toolResponseEndID == 49)
        #expect(tok.stopTokenIDs == [1, 106, 48])
    }

    @Test func parsesGemmaToolCallSyntax() throws {
        let call = try GemmaToolCallParser().parse(
            #"call:notes_search{query:<|"|>dentist appointment<|"|>,limit:5,strict:true}"#,
            allowedTools: ["notes_search"],
            id: "call_1")
        #expect(call.id == "call_1")
        #expect(call.name == "notes_search")
        #expect(call.arguments == .object([
            "query": .string("dentist appointment"),
            "limit": .integer(5),
            "strict": .bool(true),
        ]))
        #expect(throws: ToolCallParserError.unknownTool("other")) {
            _ = try GemmaToolCallParser().parse("call:other{}", allowedTools: ["notes_search"], id: "c")
        }
    }

    @Test func duplicateOrMalformedArgumentsFailBeforeDispatch() throws {
        let parser = GemmaToolCallParser()
        for invalid in [
            "call:draft_mail{to:\"alex\",to:\"sam\"}",
            "call:draft_mail{details:{amount:1,amount:500}}",
            "call:draft_mail{body:\"abc\"} send_more",
            "call:draft_mail{amount:01}",
            "call:draft_mail{to:\"incomplete}",
        ] {
            #expect(throws: ToolCallParserError.malformed) {
                _ = try parser.parse(invalid, allowedTools: ["draft_mail"], id: "d")
            }
        }
    }

    @Test func unclosedToolCallFailsAndNoPayloadLeaks() throws {
        let tok = try makeTokenizer()
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["search_files"], idGenerator: { "c" })
        #expect(try decoder.consume(tokenID: 46, delta: "").isEmpty)
        #expect(try decoder.consume(tokenID: 205, delta: "call:").isEmpty)
        #expect(throws: ToolCallParserError.malformed) { _ = try decoder.finish() }
        #expect(!decoder.hasToolCalls)
    }

    @Test func splitsThoughtAndVisibleContent() throws {
        let tok = try makeTokenizer()
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: [], idGenerator: { "call_1" })
        var reasoning = ""
        decoder.onReasoning = { reasoning += $0 }

        var events: [StructuredAssistantEvent] = []
        let stream: [(Int32, String)] = [
            (100, ""), (200, "thought"), (201, "\n"),
            (203, "plan"),
            (101, ""),
            (204, "408"),
        ]
        for (id, delta) in stream {
            events += try decoder.consume(tokenID: id, delta: delta)
        }
        events += try decoder.finish()

        #expect(reasoning == "plan")
        #expect(events == [.content("408")])
        #expect(decoder.payloadTokenCounts?.reasoning == 1)
        #expect(decoder.payloadTokenCounts?.visible == 1)
    }

    @Test func parsesToolCallAfterThoughtAndDirectlyFromOpenThought() throws {
        let tok = try makeTokenizer()
        for includeChannelEnd in [true, false] {
            let decoder = StructuredAssistantDecoder(
                tokenizer: tok, allowedTools: ["notes_search"], idGenerator: { "call_9" })
            var reasoning = ""
            decoder.onReasoning = { reasoning += $0 }

            var stream: [(Int32, String)] = [
                (100, ""), (200, "thought"), (201, "\n"),
                (203, "plan"),
            ]
            if includeChannelEnd { stream.append((101, "")) }
            stream += [
                (46, ""), (205, "call:"), (206, "notes_search"),
                (207, "{query:"), (52, ""), (208, "dentist"), (52, ""), (209, "}"),
                (47, ""),
            ]
            var events: [StructuredAssistantEvent] = []
            for (id, delta) in stream {
                events += try decoder.consume(tokenID: id, delta: delta)
            }
            events += try decoder.finish()

            #expect(reasoning == "plan")
            #expect(events.count == 1)
            guard case .toolCall(let call) = events.first else {
                Issue.record("expected toolCall")
                return
            }
            #expect(call.name == "notes_search")
            #expect(call.arguments == .object(["query": .string("dentist")]))
        }
    }

    @Test func startsInThinkingDetectsPostToolResponsePromptTail() throws {
        let tok = try makeTokenizer()
        #expect(tok.startsInThinking(reasoningEffort: nil, promptIDs: [105, 210, 201]) == false)
        #expect(tok.startsInThinking(reasoningEffort: nil, promptIDs: [49, 100, 200, 201]) == true)
        #expect(tok.startsInThinking(reasoningEffort: nil, promptIDs: [100, 200, 201, 101]) == false)
    }
}
