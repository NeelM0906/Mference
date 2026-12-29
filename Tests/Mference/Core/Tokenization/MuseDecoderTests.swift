import Foundation
import Synchronization
import Testing
import Tokenizers
@testable import Mference

/// Muse Glimmer 1.5's special tokens, with the ids of the shipped GGUF, over
/// one token per byte, so a stream can be cut anywhere a real one can. As
/// llama.cpp does, it spells `<|start|>` and `<|message|>` out even where
/// special tokens are skipped.
private struct MuseByteTokenizer: Tokenizer {
    static let special = [
        "<|begin_of_text|>": 200_000, "<|end_of_text|>": 200_001, "<|eom|>": 200_007, "<|eot|>": 200_008,
        "<|finetune_right_pad|>": 200_018, "<|start|>": 200_022, "<|message|>": 200_023,
    ]
    var missing = ""

    var bosToken: String? { "<|begin_of_text|>" }
    var bosTokenId: Int? { 200_000 }
    var eosToken: String? { "<|end_of_text|>" }
    var eosTokenId: Int? { 200_001 }
    var unknownToken: String? { nil }
    var unknownTokenId: Int? { nil }
    var hasChatTemplate: Bool { false }

    func convertTokenToId(_ token: String) -> Int? { token == missing ? nil : Self.special[token] }
    func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }
    func tokenize(text: String) -> [String] { [text] }
    func encode(text: String) -> [Int] { encode(text: text, addSpecialTokens: false) }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var ids: [Int] = []
        var rest = Array(text.utf8)[...]
        while let byte = rest.first {
            let token = Self.special.first { rest.starts(with: $0.key.utf8) }
            ids.append(token?.value ?? Int(byte))
            rest = rest.dropFirst(token?.key.utf8.count ?? 1)
        }
        return ids
    }
    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String {
        var bytes: [UInt8] = []
        for id in tokens {
            if let byte = UInt8(exactly: id) {
                bytes.append(byte)
            } else if let token = convertIdToToken(id),
                      !skipSpecialTokens || token == "<|start|>" || token == "<|message|>" {
                bytes += Array(token.utf8)
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }
    func applyChatTemplate(messages: [Message]) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool, maxLength: Int?, tools: [ToolSpec]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool, maxLength: Int?, tools: [ToolSpec]?, additionalContext: [String: any Sendable]?) throws -> [Int] { throw TokenizerError.missingChatTemplate }
}

/// StructuredAssistantDecoder in Muse mode. Every generation here is what the
/// model writes after a prompt that ends with `<|start|>assistant`.
@Suite("Muse Glimmer dialect and decoder")
struct MuseDecoderTests {
    let tok: MFTokenizer

    init() throws { tok = try MFTokenizer(tokenizer: MuseByteTokenizer()) }

    private final class IDs: Sendable {
        private let count = Mutex(0)
        func next() -> String {
            count.withLock { value in
                value += 1
                return "id-\(value)"
            }
        }
    }

    private struct Turn {
        let events: [StructuredAssistantEvent]
        let reasoning: String
        let counts: StructuredAssistantDecoder.PayloadTokenCounts?
        let isOver: Bool

        var content: String {
            events.reduce(into: "") { result, event in
                if case .content(let text) = event { result += text }
            }
        }
        var calls: [ParsedToolCall] {
            events.compactMap { if case .toolCall(let call) = $0 { call } else { nil } }
        }
    }

    private typealias Step = (id: Int32, delta: String)

    /// `text` as the engine's loop sees it: ids with their detokenized deltas.
    private func steps(_ text: String) -> [Step] {
        var detokenizer = TestDetokenizer(tokenizer: tok)
        return tok.encode(text, addBOS: false).map { ($0, detokenizer.push($0)) }
    }

    /// Runs `steps` as that loop does: a stop token ends it without reaching
    /// the decoder. A cancelled generation never finishes its decoder.
    private func run(_ steps: some Sequence<Step>, allowed: Set<String>,
                     cancelled: Bool = false, truncated: Bool = false) throws -> Turn {
        let ids = IDs()
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: allowed, startsInThought: false,
                                                 idGenerator: { ids.next() })
        var events: [StructuredAssistantEvent] = []
        var reasoning = ""
        decoder.onReasoning = { reasoning += $0 }
        for step in steps {
            if tok.stopTokenIDs.contains(step.id) { break }
            events += try decoder.consume(tokenID: step.id, delta: step.delta)
        }
        if !cancelled { events += try decoder.finish(truncated: truncated) }
        let turn = Turn(events: events, reasoning: reasoning, counts: decoder.payloadTokenCounts,
                        isOver: decoder.turnIsOver)
        #expect(decoder.hasToolCalls == !turn.calls.isEmpty)
        return turn
    }

    private func run(_ text: String, allowed: Set<String> = ["get_weather", "add_note"],
                     truncated: Bool = false) throws -> Turn {
        try run(steps(text), allowed: allowed, truncated: truncated)
    }

    private static func atem(_ name: String, _ parameters: [(String, String)]) -> String {
        "<atem:function_calls>\n<atem:invoke name=\"\(name)\">\n"
            + parameters.map { "<atem:parameter name=\"\($0.0)\">\($0.1)</atem:parameter>\n" }.joined()
            + "</atem:invoke>\n</atem:function_calls>"
    }

    private static let paris = atem("get_weather", [("city", "Paris")])

    // MARK: Tokens

    @Test func resolvesTheShippedTokens() async throws {
        #expect(tok.dialect == .museGlimmer)
        #expect(tok.bosID == 200_000)
        #expect(tok.eosID == 200_001)
        #expect(tok.padID == 200_018)
        #expect(tok.channelStartID == 200_022)
        #expect(tok.channelEndID == 200_023)
        #expect(tok.endOfTurnID == 200_008)
        // The end of a message must not end the generation: the answer
        // follows the reasoning's.
        #expect(tok.endOfMessageID == 200_007)
        #expect(tok.stopTokenIDs == [200_001, 200_008])
        // Calls and results are plain text, and -1 is flushed text.
        #expect([tok.toolCallStartID, tok.toolCallEndID, tok.toolResponseID, tok.toolResponseEndID]
            .allSatisfy { $0 < -1 })
        #expect(tok.thinkStartID == nil && tok.thinkEndID == nil)
        #expect(throws: MFTokenizerError.self) {
            _ = try MFTokenizer(tokenizer: MuseByteTokenizer(missing: "<|eom|>"))
        }
        #expect(try await MFTokenizer.chatMLFixture().endOfMessageID == nil)
    }

    @Test func theGenerationPromptIsNotInsideAThought() {
        let prompt = "<|start|>assistant to=self<|message|>Earlier.<|eom|>"
            + "<|start|>user<|message|>Hi<|eot|><|start|>assistant"
        #expect(!tok.startsInThinking(promptIDs: tok.encode(prompt)))
    }

    // MARK: Channels

    @Test func reasoningIsPrivateAndTheAnswerFollowsIt() throws {
        let turn = try run(" to=self<|message|>Plan é🙂.<|eom|>"
            + "<|start|>assistant to=user<|message|>Done é🙂.\n<|eot|>")
        #expect(turn.reasoning == "Plan é🙂.")
        #expect(turn.content == "Done é🙂.\n")
        #expect(turn.calls.isEmpty)
        // One token per byte; headers and markers are not counted.
        #expect(turn.counts?.reasoning == "Plan é🙂.".utf8.count)
        #expect(turn.counts?.visible == "Done é🙂.\n".utf8.count)
    }

    @Test func messagesInOneChannelDoNotRunTogether() throws {
        let turn = try run(" to=self<|message|>One.<|eom|><|start|>assistant to=commentary<|message|>Looking.<|eom|>"
            + "<|start|>assistant to=self<|message|>Two.<|eom|><|start|>assistant to=user<|message|>Found it.<|eot|>")
        #expect(turn.reasoning == "One.\n\nTwo.")
        #expect(turn.content == "Looking.\n\nFound it.")
    }

    @Test func aMessageWithoutARecipientIsForTheUser() throws {
        #expect(try run("<|message|>Hello.<|eot|>").content == "Hello.")
        #expect(throws: ToolCallParserError.malformed) { _ = try run(" commentary<|message|>Hello.<|eot|>") }
    }

    /// Text where a header belongs: the answer if the turn ends there, else private.
    @Test func textWithoutAHeaderIsNotLost() throws {
        #expect(try run(" Hello there.<|eot|>").content == "Hello there.")
        let turn = try run("The user wants<|eom|><|start|>assistant to=user<|message|>Hi.<|eot|>")
        #expect(turn.reasoning == "The user wants")
        #expect(turn.content == "Hi.")
        for cut in ["", " ", " t", " to=", " to=self", " to=us"] {
            #expect(try run(cut).events.isEmpty, "\(cut)")
        }
    }

    /// ATEM tags can be quoted anywhere; only a tool message calls.
    @Test func onlyAToolMessageCalls() throws {
        for recipient in ["self", "commentary", "user"] {
            let turn = try run(" to=\(recipient)<|message|>Write \(Self.paris)<|eot|>")
            #expect(turn.calls.isEmpty)
            #expect((recipient == "self" ? turn.reasoning : turn.content) == "Write " + Self.paris)
        }
    }

    // MARK: Calls

    private static let turn = " to=self<|message|>Two calls.<|eom|>"
        + "<|start|>assistant to=commentary<|message|>Checking é.<|eom|>"
        + "<|start|>assistant to=get_weather<|message|>\(paris)<|eom|>"
        + "<|start|>assistant to=add_note<|message|>\(atem("add_note", [("text", " a <b> & \"é\"\n"), ("n", "2")]))"

    private static let calls = [
        ParsedToolCall(id: "id-1", name: "get_weather", arguments: .object(["city": .string("Paris")]),
                       argumentsJSON: #"{"city":"Paris"}"#),
        ParsedToolCall(id: "id-2", name: "add_note",
                       arguments: .object(["text": .string(" a <b> & \"é\"\n"), "n": .integer(2)]),
                       argumentsJSON: #"{"n":2,"text":" a <b> & \"é\"\n"}"#),
    ]

    @Test func eachToolMessageIsOneCall() throws {
        // The last call ends the turn, so only the end of the stream closes it.
        let turn = try run(Self.turn + "<|eot|>")
        #expect(turn.calls == Self.calls)
        #expect(turn.content == "Checking é.")
        #expect(turn.reasoning == "Two calls.")
        #expect(turn.counts?.visible == "Checking é.".utf8.count)
    }

    /// Wherever the token budget or a cancellation cuts the stream, a call is
    /// whole or absent, and neither markup nor a header is shown.
    @Test func aCallIsWholeOrAbsentAtEveryCut() throws {
        let stream = steps(Self.turn)
        let allowed: Set<String> = ["get_weather", "add_note"]
        // How many steps leave each call open: from its `<|message|>` to the
        // last byte of its closing tag.
        let opened = stream.indices.filter { stream[$0].id == tok.channelEndID }.suffix(2).map { $0 + 1 }
        let firstEnd = try #require(stream[opened[0]...].firstIndex { $0.id == tok.endOfMessageID })
        let unfinished = [opened[0]..<firstEnd, opened[1]..<stream.count]
        for cut in 0...stream.count {
            let cancelled = try run(stream[..<cut], allowed: allowed, cancelled: true)
            #expect(cancelled.calls == Array(Self.calls.prefix(cut > firstEnd ? 1 : 0)), "cut at \(cut)")
            #expect("Checking é.".utf8.starts(with: cancelled.content.utf8), "cut at \(cut)")
            #expect("Two calls.".utf8.starts(with: cancelled.reasoning.utf8), "cut at \(cut)")

            if unfinished.contains(where: { $0.contains(cut) }) {
                #expect(throws: ToolCallParserError.malformed, "cut at \(cut)") {
                    _ = try run(stream[..<cut], allowed: allowed)
                }
            } else {
                let whole = unfinished.filter { $0.upperBound <= cut }.count
                let turn = try run(stream[..<cut], allowed: allowed)
                #expect(turn.calls == Array(Self.calls.prefix(whole)), "cut at \(cut)")
            }
        }
    }

    @Test func anUndeclaredToolIsRefusedBeforeItsArguments() throws {
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"])
        for id in tok.encode(" to=delete_files", addBOS: false) {
            #expect(try decoder.consume(tokenID: id, delta: tok.decode([id])).isEmpty)
        }
        #expect(throws: ToolCallParserError.unknownTool("delete_files")) {
            _ = try decoder.consume(tokenID: tok.channelEndID, delta: "<|message|>")
        }
        // Nothing gets past a refusal.
        #expect(throws: ToolCallParserError.malformed) { _ = try decoder.consume(tokenID: 65, delta: "A") }
        #expect(throws: ToolCallParserError.malformed) { _ = try decoder.finish() }
        #expect(!decoder.hasToolCalls)
        #expect(throws: ToolCallParserError.unknownTool("get_weather")) {
            _ = try run(" to=get_weather<|message|>\(Self.paris)<|eot|>", allowed: [])
        }
    }

    @Test func aCallNamesTheToolItIsAddressedTo() throws {
        #expect(throws: ToolCallParserError.malformed) {
            _ = try run(" to=add_note<|message|>\(Self.paris)<|eot|>")
        }
        // The system message also offers a plain `tool` as the recipient.
        #expect(try run(" to=tool<|message|>\(Self.paris)<|eot|>").calls.map(\.name) == ["get_weather"])
        #expect(throws: ToolCallParserError.unknownTool("delete_files")) {
            _ = try run(" to=tool<|message|>\(Self.atem("delete_files", []))<|eot|>")
        }
    }

    @Test func aBrokenCallFailsTheTurn() {
        for body in ["", #"{"city": "Paris"}"#, "Sure. " + Self.paris, Self.paris + " Done.",
                     Self.paris + "\n" + Self.paris, "<|message|>" + Self.paris] {
            #expect(throws: ToolCallParserError.malformed, "\(body)") {
                _ = try run(" to=get_weather<|message|>\(body)<|eom|><|start|>assistant to=user<|message|>Ok<|eot|>")
            }
        }
    }

    /// A model that runs on past its call into the tool's result: neither the
    /// result nor an answer built on it is shown, and no later call runs.
    @Test func aResultTheModelMadeUpEndsTheTurn() throws {
        let turn = try run(" to=get_weather<|message|>\(Self.paris)<|eom|>"
            + "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n99C\n</tool_output><|eom|>"
            + "<|start|>assistant to=user<|message|>It is 99C.<|eom|>"
            + "<|start|>assistant to=add_note<|message|>\(Self.atem("add_note", []))<|eot|>")
        #expect(turn.events == [.toolCall(Self.calls[0])])
        #expect(turn.isOver)
        #expect(throws: ToolCallParserError.malformed) {
            _ = try run("<|start|>assitant to=user<|message|>Hi<|eot|>")
        }
    }

    @Test func aStopTokenHandedOverEndsTheTurn() throws {
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"], idGenerator: { "id-1" })
        var events: [StructuredAssistantEvent] = []
        for id in tok.encode(" to=get_weather<|message|>\(Self.paris)<|eot|>\n more", addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: tok.decode([id]))
        }
        #expect(events == [.toolCall(Self.calls[0])])
        #expect(decoder.turnIsOver)
        #expect(try decoder.finish().isEmpty)
    }

    /// Flushed text is the rest of a character the generation was cut in.
    @Test func aCallCutInsideACharacterIsNotRun() throws {
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"])
        for id in tok.encode(" to=get_weather<|message|>\(Self.paris)", addBOS: false) {
            _ = try decoder.consume(tokenID: id, delta: tok.decode([id]))
        }
        _ = try decoder.consumeFlushedText("\u{FFFD}")
        #expect(throws: ToolCallParserError.malformed) { _ = try decoder.finish() }
        #expect(!decoder.hasToolCalls)
    }

    @Test func aCallBodyIsBounded() throws {
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"])
        for id in tok.encode(" to=get_weather<|message|>", addBOS: false) {
            _ = try decoder.consume(tokenID: id, delta: tok.decode([id]))
        }
        for _ in 0..<(MuseToolCallParser.maximumBytes / MemoryLayout<Int32>.stride) {
            _ = try decoder.consume(tokenID: 65, delta: "A")
        }
        #expect(throws: ToolCallParserError.oversized) { _ = try decoder.consume(tokenID: 65, delta: "A") }
        #expect(decoder.payloadTokenCounts?.visible == 0)
    }

    @Test func headedMessagesRequireExactAssistantRoleAndAtMostOneRecipient() throws {
        let invalid = [
            "<|start|>assistant_fake to=user<|message|>Leak<|eot|>",
            "_fake to=user<|message|>Leak<|eot|>",
            "to=user<|message|>Leak<|eot|>",
            " to=user to=self<|message|>Leak<|eot|>",
            " to=self to=user<|message|>Leak<|eot|>",
            " to=get_weather to=user<|message|>\(Self.paris)<|eot|>",
            " to=user to=get_weather<|message|>\(Self.paris)<|eot|>",
            " extra to=user<|message|>Leak<|eot|>",
            " to=user extra<|message|>Leak<|eot|>",
            "<|start|>assistant to=user to=self<|message|>Leak<|eot|>",
            "<|start|><|message|>Leak<|eot|>",
        ]
        for sample in invalid {
            #expect(throws: ToolCallParserError.malformed, "\(sample)") {
                _ = try run(sample)
            }
        }

        // Reject at `<|message|>` before any body leaks or any call runs.
        for header in ["<|start|>assistant_fake to=user", " to=user to=self"] {
            let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"])
            var reasoning = ""
            decoder.onReasoning = { reasoning += $0 }
            for step in steps(header) {
                #expect(try decoder.consume(tokenID: step.id, delta: step.delta).isEmpty, "\(header)")
            }
            #expect(reasoning.isEmpty, "\(header)")
            #expect(throws: ToolCallParserError.malformed, "\(header)") {
                _ = try decoder.consume(tokenID: tok.channelEndID, delta: "<|message|>")
            }
            #expect(throws: ToolCallParserError.malformed, "\(header)") {
                _ = try decoder.consume(tokenID: 65, delta: "A")
            }
            #expect(throws: ToolCallParserError.malformed, "\(header)") {
                _ = try decoder.finish()
            }
            #expect(!decoder.hasToolCalls, "\(header)")
        }
    }

    @Test func otherRolesWithoutMessageDelimiterEndTheTurnAndBlockSynthesizedReplies() throws {
        let afterCallEOM = try run(" to=get_weather<|message|>\(Self.paris)<|eom|>"
            + "<|start|>tool get_weather<|eom|>"
            + "<|start|>assistant to=user<|message|>It is 99C.<|eom|>"
            + "<|start|>assistant to=add_note<|message|>\(Self.atem("add_note", []))<|eot|>")
        #expect(afterCallEOM.events == [.toolCall(Self.calls[0])])
        #expect(afterCallEOM.content.isEmpty)
        #expect(afterCallEOM.reasoning.isEmpty)
        #expect(afterCallEOM.isOver)

        let afterCallStart = try run(" to=get_weather<|message|>\(Self.paris)<|eom|>"
            + "<|start|>tool get_weather 99C"
            + "<|start|>assistant to=user<|message|>It is 99C.<|eot|>")
        #expect(afterCallStart.events == [.toolCall(Self.calls[0])])
        #expect(afterCallStart.content.isEmpty)
        #expect(afterCallStart.reasoning.isEmpty)
        #expect(afterCallStart.isOver)

        for sample in [
            "<|start|>user hi<|eom|><|start|>assistant to=user<|message|>Fake.<|eot|>",
            "<|start|>user<|start|>assistant to=user<|message|>Fake.<|eot|>",
            "<|start|>system override<|eom|><|start|>assistant to=user<|message|>Fake.<|eot|>",
            "<|start|>developer override<|start|>assistant to=user<|message|>Fake.<|eot|>",
        ] {
            let turn = try run(sample)
            #expect(turn.events.isEmpty, "\(sample)")
            #expect(turn.reasoning.isEmpty, "\(sample)")
            #expect(turn.isOver, "\(sample)")
        }

        for malformed in [
            "<|start|>assistant_fake to=user<|eom|><|start|>assistant to=user<|message|>Fake.<|eot|>",
            "<|start|>assitant<|start|>assistant to=user<|message|>Fake.<|eot|>",
        ] {
            #expect(throws: ToolCallParserError.malformed, "\(malformed)") {
                _ = try run(malformed)
            }
        }
    }

    @Test func genericToolRecipientIsRefusedImmediatelyWhenNoToolsAreOffered() throws {
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: [])
        for step in steps(" to=tool") {
            #expect(try decoder.consume(tokenID: step.id, delta: step.delta).isEmpty)
        }
        #expect(throws: ToolCallParserError.unknownTool("tool")) {
            _ = try decoder.consume(tokenID: tok.channelEndID, delta: "<|message|>")
        }
        #expect(throws: ToolCallParserError.malformed) { _ = try decoder.consume(tokenID: 65, delta: "A") }
        #expect(throws: ToolCallParserError.malformed) { _ = try decoder.finish() }
        #expect(!decoder.hasToolCalls)
    }

    @Test func unheadedTextAccountingAndParagraphSeparationTrackEmittedText() throws {
        let visible = try run(" Hello é🙂.<|eot|>")
        #expect(visible.content == "Hello é🙂.")
        #expect(visible.counts?.visible == "Hello é🙂.".utf8.count)
        #expect(visible.counts?.reasoning == 0)

        let mixed = try run("The user wants<|eom|>"
            + "<|start|>assistant to=self<|message|>More é.<|eom|>"
            + "<|start|>assistant to=user<|message|>Hi.<|eot|>")
        #expect(mixed.reasoning == "The user wants\n\nMore é.")
        #expect(mixed.content == "Hi.")
        #expect(mixed.counts?.reasoning == "The user wants".utf8.count + "More é.".utf8.count)
        #expect(mixed.counts?.visible == "Hi.".utf8.count)

        let emptyThought = try run(" to=self<|message|><|eom|>"
            + "<|start|>assistant to=self<|message|>Only.<|eom|>"
            + "<|start|>assistant to=user<|message|>Hi.<|eot|>")
        #expect(emptyThought.reasoning == "Only.")

        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: [])
        var events: [StructuredAssistantEvent] = []
        for step in steps(" to=commentary<|message|>") {
            events += try decoder.consume(tokenID: step.id, delta: step.delta)
        }
        events += try decoder.consume(tokenID: 0xC3, delta: "")
        events += try decoder.consume(tokenID: try #require(tok.endOfMessageID), delta: "")
        for step in steps("<|start|>assistant to=user<|message|>Hi.<|eot|>") {
            if tok.stopTokenIDs.contains(step.id) { break }
            events += try decoder.consume(tokenID: step.id, delta: step.delta)
        }
        events += try decoder.finish()
        let content = events.reduce(into: "") { result, event in
            if case .content(let text) = event { result += text }
        }
        #expect(content == "Hi.")
    }

    @Test func bufferedAmbiguousHeaderlessTextIsNeverVisibleOnLengthCutoff() throws {
        for sample in [" Hello there.", "The user wants", "<|start|>assistant Hello there."] {
            let turn = try run(sample, truncated: true)
            #expect(turn.events.isEmpty, "\(sample)")
            #expect(turn.reasoning.isEmpty, "\(sample)")
            #expect(turn.counts?.visible == 0, "\(sample)")
            #expect(turn.counts?.reasoning == 0, "\(sample)")
        }

        let afterThought = try run(" to=self<|message|>Plan.<|eom|>Ambiguous tail", truncated: true)
        #expect(afterThought.content.isEmpty)
        #expect(afterThought.reasoning == "Plan.")
        #expect(afterThought.counts?.visible == 0)
        #expect(afterThought.counts?.reasoning == "Plan.".utf8.count)

        let afterCall = try run(" to=get_weather<|message|>\(Self.paris)<|eom|>Ambiguous tail", truncated: true)
        #expect(afterCall.calls == [Self.calls[0]])
        #expect(afterCall.content.isEmpty)
        #expect(afterCall.reasoning.isEmpty)
        #expect(afterCall.counts?.visible == 0)

        for partial in [" to=self", "<|start|>assistant to=user", "<|start|>us", "<|start|>"] {
            let turn = try run(partial, truncated: true)
            #expect(turn.events.isEmpty, "\(partial)")
            #expect(turn.reasoning.isEmpty, "\(partial)")
        }

        let partialVisible = try run(" to=user<|message|>Partial", truncated: true)
        #expect(partialVisible.content == "Partial")
        let partialThought = try run(" to=self<|message|>Partial", truncated: true)
        #expect(partialThought.reasoning == "Partial")
        #expect(partialThought.content.isEmpty)

        #expect(throws: ToolCallParserError.malformed) {
            _ = try run(" to=get_weather<|message|>\(Self.paris)", truncated: true)
        }

        let otherRoleCutoff = try run("<|start|>user", truncated: true)
        #expect(otherRoleCutoff.events.isEmpty)
        #expect(otherRoleCutoff.reasoning.isEmpty)
        #expect(otherRoleCutoff.isOver)
    }

    @Test func aHeaderBufferIsBounded() throws {
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: [])
        for _ in 0..<MuseToolCallParser.maximumBytes {
            #expect(try decoder.consume(tokenID: 65, delta: "A").isEmpty)
        }
        #expect(throws: ToolCallParserError.oversized) { _ = try decoder.consume(tokenID: 65, delta: "A") }
        #expect(throws: ToolCallParserError.malformed) { _ = try decoder.finish(truncated: true) }
        #expect(decoder.payloadTokenCounts?.visible == 0)
    }

    @Test func reservedAssistantNamesAreNeverExecutableEvenIfPassedAsAllowedTools() throws {
        // Passing only reserved destination names leaves no callable tools, so
        // `to=tool` is refused immediately at `<|message|>`.
        let onlyReserved = StructuredAssistantDecoder(
            tokenizer: tok, allowedTools: ["self", "user", "commentary"])
        for step in steps(" to=tool") {
            #expect(try onlyReserved.consume(tokenID: step.id, delta: step.delta).isEmpty)
        }
        #expect(throws: ToolCallParserError.unknownTool("tool")) {
            _ = try onlyReserved.consume(tokenID: tok.channelEndID, delta: "<|message|>")
        }

        // Even alongside a real tool, invoking a reserved name via `to=tool` fails.
        for reserved in ["self", "user", "commentary"] {
            #expect(throws: ToolCallParserError.malformed, "\(reserved)") {
                _ = try run(" to=tool<|message|>\(Self.atem(reserved, []))<|eot|>",
                            allowed: ["get_weather", reserved])
            }
        }

        // Literal `tool` is already a tool-calling recipient in Muse's protocol
        // and decodes cleanly without leaking markup into content or reasoning.
        let literalTool = try run(
            " to=tool<|message|>\(Self.atem("tool", [("q", "hi")]))<|eot|>",
            allowed: ["tool"])
        #expect(literalTool.content.isEmpty)
        #expect(literalTool.reasoning.isEmpty)
        #expect(literalTool.calls == [
            ParsedToolCall(id: "id-1", name: "tool",
                           arguments: .object(["q": .string("hi")]),
                           argumentsJSON: #"{"q":"hi"}"#),
        ])
    }
}
