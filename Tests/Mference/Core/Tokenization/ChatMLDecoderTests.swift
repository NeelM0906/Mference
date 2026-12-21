import Foundation
import Testing
@testable import Mference

/// StructuredAssistantDecoder in ChatML mode: `<think>` suppression and
/// `<tool_call>` buffering driven by the fixture tokenizer's special-token IDs.
@Suite("ChatML decoder")
struct ChatMLDecoderTests {
    @Test func toolBodyHasAnExactTokenLimitAndNoPayloadCounts() throws {
        let d = decoder()
        _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        let marker = try #require(tok.thinkStartID)
        let cap = QwenToolCallParser.maximumBytes / MemoryLayout<Int32>.stride
        for _ in 0..<cap { _ = try d.consume(tokenID: marker, delta: "") }
        #expect(d.payloadTokenCounts?.visible == 0)
        #expect(d.payloadTokenCounts?.reasoning == 0)
        #expect(throws: ToolCallParserError.oversized) { _ = try d.consume(tokenID: 3, delta: "") }
        #expect(throws: ToolCallParserError.malformed) { _ = try d.finish() }
    }


    let tok: MFTokenizer

    init() async throws {
        self.tok = try await MFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
    }

    private func decoder(allowedTools: Set<String> = ["get_weather"]) -> StructuredAssistantDecoder {
        StructuredAssistantDecoder(tokenizer: tok,
                                   allowedTools: allowedTools,
                                   idGenerator: { "call_fixed" })
    }

    /// Feeds text through the streaming detokenizer so each token carries the
    /// same delta the generation loop would produce.
    private func feed(_ text: String,
                      into decoder: StructuredAssistantDecoder) throws -> [StructuredAssistantEvent] {
        var events: [StructuredAssistantEvent] = []
        var detok = MFDetokenizer(tokenizer: tok)
        for id in tok.encode(text, addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: detok.push(id))
        }
        return events
    }

    private func visibleText(_ events: [StructuredAssistantEvent]) -> String {
        events.reduce(into: "") { result, event in
            if case .content(let delta) = event { result += delta }
        }
    }

    @Test("Visible text streams through unchanged")
    func plainText() throws {
        let d = decoder()
        let events = try feed("Hello there!", into: d)
        #expect(visibleText(events) == "Hello there!")
        _ = try d.finish()
        #expect(!d.hasToolCalls)
    }

    @Test("Payload counts exclude markers, tools, stop tokens and flushes")
    func payloadCounts() throws {
        let d = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"],
                                           startsInThought: true)
        let hidden = "hidden reasoning"
        let visible = "visible answer"
        _ = try feed(hidden + "</think>" + visible, into: d)
        _ = try feed("<tool_call>\n<function=get_weather>\n</function>\n</tool_call>", into: d)
        _ = try d.consumeFlushedText("buffered tail")
        let counts = try #require(d.payloadTokenCounts)
        #expect(counts.reasoning == tok.encode(hidden, addBOS: false).count)
        #expect(counts.visible == tok.encode(visible, addBOS: false).count)
        _ = try d.consume(tokenID: tok.endOfTurnID, delta: "")
        #expect(d.payloadTokenCounts == counts)
    }

    @Test("A buffered byte token counts even before it emits text")
    func emptyDeltaCounts() throws {
        let d = decoder()
        let token = try #require(tok.encode("a", addBOS: false).first)
        _ = try d.consume(tokenID: token, delta: "")
        _ = try d.consumeFlushedText("a")
        #expect(d.payloadTokenCounts?.visible == 1)
        #expect(d.payloadTokenCounts?.reasoning == 0)
    }

    @Test("Think spans are suppressed, text after them is visible")
    func thinkSuppression() throws {
        let d = decoder()
        let events = try feed("<think>\nhidden reasoning\n</think>\n\nvisible answer", into: d)
        let text = visibleText(events)
        #expect(!text.contains("hidden reasoning"))
        #expect(text.contains("visible answer"))
        _ = try d.finish()
    }

    @Test("Tool call spans buffer and emit a parsed call")
    func toolCallBuffering() throws {
        let d = decoder()
        let events = try feed(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            into: d)
        #expect(events == [.toolCall(ParsedToolCall(
            id: "call_fixed",
            name: "get_weather",
            arguments: .object(["city": .string("Paris")]),
            argumentsJSON: #"{"city":"Paris"}"#))])
        #expect(d.hasToolCalls)
        _ = try d.finish()
    }

    @Test("Preamble text before the tool call stays visible")
    func preambleThenToolCall() throws {
        let d = decoder()
        let events = try feed(
            "Checking the weather now.\n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
            into: d)
        #expect(visibleText(events) == "Checking the weather now.\n\n")
        #expect(d.hasToolCalls)
        _ = try d.finish()
    }

    @Test(arguments: ["boolean", "string"])
    func streamedCaseVariantUsesDeclaredType(type: String) throws {
        let tool = MFTokenizer.FunctionDefinition(name: "set_preview", description: "Set preview",
            parameters: .object(["type": .string("object"), "properties": .object([
                "enabled": .object(["type": .string(type)])
            ])]))
        let d = StructuredAssistantDecoder(tokenizer: tok, allowedTools: [tool.name],
            startsInThought: true, toolDefinitions: [tool], idGenerator: { "call_fixed" })
        var events = try feed("The preview must be disabled.</think>", into: d)
        events += try feed("<tool_call>\n<function=set_preview>\n<parameter=enabled>\nFalse\n</parameter>\n</function>\n</tool_call>", into: d)
        events += try d.finish()
        let calls = events.compactMap { event -> ParsedToolCall? in
            if case .toolCall(let call) = event { return call }
            return nil
        }
        #expect(calls.count == 1)
        #expect(calls.first?.arguments == .object(["enabled": type == "boolean" ? .bool(false) : .string("False")]))
        #expect(!visibleText(events).contains("preview must"))
    }

    @Test("Unknown tool inside a call fails closed")
    func unknownToolFails() {
        let d = decoder(allowedTools: [])
        #expect(throws: ToolCallParserError.unknownTool("get_weather")) {
            _ = try feed(
                "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
                into: d)
        }
    }

    @Test("Nested tool-call start is malformed")
    func nestedToolCallStart() throws {
        let d = decoder()
        _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        #expect(throws: ToolCallParserError.malformed) {
            _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        }
    }

    @Test("Tool-call end without a start is malformed")
    func endWithoutStart() {
        let d = decoder()
        #expect(throws: ToolCallParserError.malformed) {
            _ = try d.consume(tokenID: tok.toolCallEndID, delta: "")
        }
    }

    @Test("Finish with an unterminated tool call is malformed")
    func unterminatedToolCall() throws {
        let d = decoder()
        _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        #expect(throws: ToolCallParserError.malformed) {
            _ = try d.finish()
        }
    }
}
