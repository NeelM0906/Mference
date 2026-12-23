import Foundation
import Synchronization
import Testing
@testable import Mference

/// Replay only generated tokens. IDs come from the same callback the streaming
/// decoder uses, so a discarded call cannot invisibly consume a sequence slot.
@Suite struct ProposalChannelReplayTests {
    private final class IDs: Sendable {
        let index = Mutex(0)
        func next() -> String {
            index.withLock { value in
                value += 1
                return "id-\(value)"
            }
        }
    }

    private func tokenizer(_ mini: Bool) async throws -> MFTokenizer {
        let folder: URL
        if mini { folder = try MiniCPM5TemplateTests.fixtureFolder() }
        else { folder = try ChatMLTemplateTests.fixtureFolder() }
        return try await MFTokenizer.load(from: folder)
    }

    private func xml(_ mini: Bool, name: String = "lookup", query: String) -> String {
        if mini {
            return #"<function name="\#(name)"><param name="query">\#(query)</param></function>"#
        }
        return "<tool_call>\n<function=\(name)>\n<parameter=query>\n\(query)\n</parameter>\n</function>\n</tool_call>"
    }

    private func play(_ source: String, tokenizer: MFTokenizer, open: Bool,
                      allowed: Set<String> = ["lookup"]) throws -> [ParsedToolCall] {
        let ids = IDs()
        let d = StructuredAssistantDecoder(tokenizer: tokenizer, allowedTools: allowed,
                                           startsInThought: open, idGenerator: { ids.next() })
        var events: [StructuredAssistantEvent] = []
        for id in tokenizer.encode(source, addBOS: false) {
            events += try d.consume(tokenID: id, delta: tokenizer.decode([id], skipSpecialTokens: false))
        }
        events += try d.finish()
        return events.compactMap {
            if case .toolCall(let call) = $0 { return call }
            return nil
        }
    }

    @Test(arguments: [true, false])
    func onlyVisibleCallsAllocateIDs(_ mini: Bool) async throws {
        let tok = try await tokenizer(mini)
        let visible = xml(mini, query: "zulu") + "\n" + xml(mini, query: "alpha")
        for open in [true, false] {
            let thought = (open ? "" : "<think>") + xml(mini, query: "private") + "</think>"
            let calls = try play(thought + visible, tokenizer: tok, open: open)
            #expect(calls.map(\.id) == ["id-1", "id-2"])
            #expect(calls.map(\.name) == ["lookup", "lookup"])
            #expect(calls.map(\.arguments) == [
                .object(["query": .string("zulu")]), .object(["query": .string("alpha")]),
            ])
            let none = try play(thought + "Plain answer.", tokenizer: tok, open: open, allowed: [])
            #expect(none.isEmpty)
        }
    }

    @Test(arguments: [true, false])
    func visibleFailuresStayFailures(_ mini: Bool) async throws {
        let tok = try await tokenizer(mini)
        let first = xml(mini, query: "zulu")
        let missing = xml(mini, name: "unlisted", query: "alpha")
        #expect(throws: ToolCallParserError.unknownTool("lookup")) {
            _ = try play(first, tokenizer: tok, open: false, allowed: [])
        }
        #expect(throws: ToolCallParserError.unknownTool("unlisted")) {
            _ = try play(first + "\n" + missing, tokenizer: tok, open: false)
        }
        let dangling = mini ? #"<function name="lookup">"# : "<tool_call>"
        #expect(throws: ToolCallParserError.malformed) {
            _ = try play(first + "\n" + dangling, tokenizer: tok, open: false)
        }
    }
}
