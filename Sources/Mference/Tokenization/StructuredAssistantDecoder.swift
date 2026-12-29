import Foundation

public enum StructuredAssistantEvent: Equatable, Sendable {
    case content(String)
    case toolCall(ParsedToolCall)
}

public final class StructuredAssistantDecoder: @unchecked Sendable {
    /// Optional separate reasoning channel; never mixed into visible content.
    /// Source-template Qwen callers use this to round-trip the template's history.
    public var onReasoning: ((String) -> Void)?
    /// Generated payload tokens, not a re-tokenization of rendered text. Markers,
    /// tool syntax and EOS are excluded; buffered byte tokens still count.
    public struct PayloadTokenCounts: Equatable, Sendable {
        public fileprivate(set) var reasoning = 0
        public fileprivate(set) var visible = 0
    }
    private var payloadCounts = PayloadTokenCounts()
    public var payloadTokenCounts: PayloadTokenCounts? { payloadCounts }
    private enum Channel {
        case thought
        case label
        case visible
    }

    private let tokenizer: MFTokenizer
    private let allowedTools: Set<String>
    private let toolSchemas: [String: JSONValue]
    private let idGenerator: @Sendable () -> String
    private var channel: Channel = .visible
    private var label = ""
    private var toolTokens: [Int32]?
    /// The source template frames a turn as `</think>\n\n{content}`. When
    /// reasoning is reported separately those newlines are framing, not
    /// content: echoed back they would double the separator on re-render.
    private var afterThoughtFraming = false
    /// Muse: whom the open tool message is addressed to.
    private var callRecipient = ""
    /// Muse: the blank line owed to a message that follows another one in the
    /// same channel, so two messages do not run together.
    private var paragraphBreak = ""
    /// Whether nothing generated from here on can reach the caller: Muse ended
    /// its turn, or went on to write someone else's (a tool result it made
    /// up). A generation loop may stop sampling.
    public private(set) var turnIsOver = false
    private var emittedCalls = 0
    private var failed = false

    public convenience init(tokenizer: MFTokenizer,
                            allowedTools: Set<String>,
                            idGenerator: @escaping @Sendable () -> String = {
                                "call_" + (0..<24).map { _ in String(format: "%x", UInt8.random(in: 0...15)) }.joined()
                            }) {
        self.init(tokenizer: tokenizer, allowedTools: allowedTools,
                  toolDefinitions: [], idGenerator: idGenerator)
    }

    public init(tokenizer: MFTokenizer,
                allowedTools: Set<String>,
                toolDefinitions: [MFTokenizer.FunctionDefinition],
                idGenerator: @escaping @Sendable () -> String = {
                    "call_" + (0..<24).map { _ in String(format: "%x", UInt8.random(in: 0...15)) }.joined()
                }) {
        self.tokenizer = tokenizer
        self.allowedTools = allowedTools
        self.toolSchemas = toolDefinitions.reduce(into: [:]) { $0[$1.name] = $1.parameters }
        self.idGenerator = idGenerator
        if tokenizer.dialect == .museGlimmer {
            // The prompt ends with `<|start|>assistant`, inside a header.
            channel = .label
            label = Self.museRole
        }
    }

    public convenience init(tokenizer: MFTokenizer,
                            allowedTools: Set<String>,
                            startsInThought: Bool,
                            idGenerator: @escaping @Sendable () -> String = {
                                "call_" + (0..<24).map { _ in String(format: "%x", UInt8.random(in: 0...15)) }.joined()
                            }) {
        self.init(tokenizer: tokenizer, allowedTools: allowedTools,
                  startsInThought: startsInThought, toolDefinitions: [], idGenerator: idGenerator)
    }

    public convenience init(tokenizer: MFTokenizer,
                            allowedTools: Set<String>,
                            startsInThought: Bool,
                            toolDefinitions: [MFTokenizer.FunctionDefinition],
                            idGenerator: @escaping @Sendable () -> String = {
                                "call_" + (0..<24).map { _ in String(format: "%x", UInt8.random(in: 0...15)) }.joined()
                            }) {
        self.init(tokenizer: tokenizer, allowedTools: allowedTools,
                  toolDefinitions: toolDefinitions, idGenerator: idGenerator)
        if startsInThought { channel = .thought }
    }

    /// Route detokenizer flush text (no backing token, e.g. the end-of-stream
    /// `.tail`) through the same dialect handling as token deltas. `-1` never
    /// matches a special-token ID.
    public func consumeFlushedText(_ text: String) throws -> [StructuredAssistantEvent] {
        guard !text.isEmpty else { return [] }
        return try consume(tokenID: -1, delta: text)
    }

    public func consume(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw ToolCallParserError.malformed }
        // Inside a call only its delimiters affect parser state.
        // Skip payload accounting and stop-set lookups for its body.
        if toolTokens != nil, !isCallDelimiter(tokenID) {
            let limit: Int
            switch tokenizer.dialect {
            case .chatml: limit = QwenToolCallParser.maximumBytes
            case .minicpm: limit = MiniCPMToolCallParser.maximumBytes
            case .gemma: limit = GemmaToolCallParser.maximumBytes
            case .k2Horizon: limit = QwenToolCallParser.maximumBytes
            case .museGlimmer: limit = MuseToolCallParser.maximumBytes
            }
            try appendToolToken(tokenID, maximumBytes: limit)
            return []
        }
        if tokenID >= 0,
           !tokenizer.stopTokenIDs.contains(tokenID),
           tokenID != tokenizer.thinkStartID, tokenID != tokenizer.thinkEndID,
           tokenID != tokenizer.channelStartID, tokenID != tokenizer.channelEndID,
           tokenID != tokenizer.endOfMessageID,
           tokenID != tokenizer.toolCallStartID, tokenID != tokenizer.toolCallEndID,
           tokenID != tokenizer.toolResponseID, tokenID != tokenizer.toolResponseEndID,
           toolTokens == nil {
            if channel == .thought { payloadCounts.reasoning += 1 }
            else if channel == .visible { payloadCounts.visible += 1 }
        }
        switch tokenizer.dialect {
        case .chatml: return try consumeChatML(tokenID: tokenID, delta: delta)
        case .minicpm: return try consumeMiniCPM(tokenID: tokenID, delta: delta)
        case .gemma: return try consumeGemma(tokenID: tokenID, delta: delta)
        case .k2Horizon: return try consumeChatML(tokenID: tokenID, delta: delta)
        case .museGlimmer: return try consumeMuse(tokenID: tokenID, delta: delta)
        }
    }

    /// Whether `id` can open or close a call. A Muse call is a whole message,
    /// so what ends it is what ends any message.
    private func isCallDelimiter(_ id: Int32) -> Bool {
        guard tokenizer.dialect == .museGlimmer else {
            return id == tokenizer.toolCallStartID || id == tokenizer.toolCallEndID
        }
        return id == tokenizer.channelStartID || id == tokenizer.channelEndID
            || id == tokenizer.endOfMessageID || tokenizer.stopTokenIDs.contains(id)
    }

    // A local copy of the optional array would force a full copy on
    // every append. Only the closing marker needs a snapshot.
    private func appendToolToken(_ id: Int32, maximumBytes: Int) throws {
        guard let count = toolTokens?.count else { throw ToolCallParserError.malformed }
        guard count < maximumBytes / MemoryLayout<Int32>.stride else {
            failed = true
            throw ToolCallParserError.oversized
        }
        toolTokens?.append(id)
    }

    /// ChatML transitions: `<think>`…`</think>` suppress thought text, and
    /// `<tool_call>`…`</tool_call>` buffer the dialect's tool payload.
    private func consumeChatML(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        // Reasoning can discuss tool syntax; only the visible channel may
        // issue a call. Do not parse or reject examples inside <think>.
        // Once a real call is open, its payload owns all tokens (including
        // literal thinking markers in string arguments) until </tool_call>.
        if toolTokens == nil {
            if tokenID == tokenizer.thinkStartID {
                channel = .thought
                return []
            }
            if tokenID == tokenizer.thinkEndID {
                channel = .visible
                afterThoughtFraming = onReasoning != nil
                return []
            }
            if channel == .thought {
                if !delta.isEmpty { onReasoning?(delta) }
                return []
            }
        }
        if tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = []
            return []
        }
        if tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = tokenizer.dialect == .k2Horizon
                    ? try QwenToolCallParser().parseK2Horizon(
                        text, allowedTools: allowedTools, id: idGenerator(), toolSchemas: toolSchemas)
                    : try QwenToolCallParser().parse(
                        text, allowedTools: allowedTools, id: idGenerator(), toolSchemas: toolSchemas)
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                failed = true
                throw error
            }
        }
        if tokenizer.dialect == .k2Horizon,
           (delta == "<ifm|tool_calls>" || delta == "</ifm|tool_calls>") {
            return []
        }
        return visibleContent(delta)
    }

    /// Visible text, without the `\n`s that frame the turn after `</think>`
    /// when reasoning is reported separately (`afterThoughtFraming`).
    private func visibleContent(_ delta: String) -> [StructuredAssistantEvent] {
        guard afterThoughtFraming else {
            return delta.isEmpty ? [] : [.content(delta)]
        }
        let visible = String(delta.drop(while: { $0 == "\n" }))
        guard !visible.isEmpty else { return [] }
        afterThoughtFraming = false
        return [.content(visible)]
    }

    /// MiniCPM transitions: `<think>`…`</think>` (ids 8 / 9, added tokens
    /// that are not flagged special but still arrive as single ids) keep
    /// thought text out of content and hand it to `onReasoning`, as ChatML
    /// does; the `\n\n` after `</think>` is then framing, not content (the
    /// vendor templates strip it on re-render). `<function`…`</function>`
    /// (special tokens) buffer the XML tool-call body for
    /// `MiniCPMToolCallParser`. The `<param` special token inside the body
    /// decodes to its text and is parsed as part of the XML.
    private func consumeMiniCPM(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        // The MiniCPM template closes thought before emitting function calls.
        // An open public call already owns its payload in consume(tokenID:delta:).
        if tokenID == tokenizer.thinkStartID {
            channel = .thought
            return []
        }
        if tokenID == tokenizer.thinkEndID {
            channel = .visible
            afterThoughtFraming = onReasoning != nil
            return []
        }
        if channel == .thought {
            if !delta.isEmpty { onReasoning?(delta) }
            return []
        }
        if tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = []
            return []
        }
        if tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = try MiniCPMToolCallParser().parse(
                    text, allowedTools: allowedTools, id: idGenerator())
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                failed = true
                throw error
            }
        }
        return visibleContent(delta)
    }

    private func consumeGemma(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        if toolTokens == nil {
            if tokenID == tokenizer.channelStartID {
                channel = .label
                label = ""
                return []
            }
            if tokenID == tokenizer.channelEndID {
                channel = .visible
                label = ""
                return []
            }
            if channel == .label {
                label += delta
                guard let newline = label.firstIndex(of: "\n") else { return [] }
                let name = label[..<newline].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let rest = String(label[label.index(after: newline)...])
                label = ""
                if name == "final" || name == "answer" {
                    channel = .visible
                    return rest.isEmpty ? [] : [.content(rest)]
                }
                channel = .thought
                if !rest.isEmpty { onReasoning?(rest) }
                return []
            }
            if channel == .thought && tokenID != tokenizer.toolCallStartID {
                if !delta.isEmpty { onReasoning?(delta) }
                return []
            }
        }
        if tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            channel = .visible
            toolTokens = []
            return []
        }
        if tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = try GemmaToolCallParser().parse(
                    text, allowedTools: allowedTools, id: idGenerator())
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                failed = true
                throw error
            }
        }
        if tokenID == tokenizer.toolResponseID || tokenID == tokenizer.toolResponseEndID {
            return []
        }
        return delta.isEmpty ? [] : [.content(delta)]
    }

    private static let museRole = "assistant"

    /// Muse transitions. A turn is a run of messages, each with a recipient:
    ///
    ///     <|start|>assistant to=self<|message|>…<|eom|>
    ///     <|start|>assistant to=get_time<|message|>…<|eot|>
    ///
    /// `self` is private reasoning, `commentary` and `user` are what the
    /// person reads, and any other recipient is the tool that the message's
    /// ATEM body calls. ATEM tags outside a tool message are only text.
    ///
    /// The markers are matched by id: llama.cpp hands `<|start|>` and
    /// `<|message|>` over with their text as the delta.
    private func consumeMuse(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard !turnIsOver else { return [] }
        if tokenID == tokenizer.channelEndID {
            guard toolTokens == nil else { throw failure(.malformed) }
            if channel == .label { try openMuseMessage() }
            return []
        }
        if isCallDelimiter(tokenID) {
            turnIsOver = tokenizer.stopTokenIDs.contains(tokenID)
            let events = try closeMuseMessage(endsTurn: turnIsOver)
            // Only `<|start|>` lets the model name a role. After `<|eom|>`
            // the assistant still has the turn.
            channel = .label
            label = tokenID == tokenizer.channelStartID ? "" : Self.museRole
            return events
        }
        guard channel == .label else { return emit(delta) }
        guard label.utf8.count + delta.utf8.count <= MuseToolCallParser.maximumBytes else {
            throw failure(.oversized)
        }
        if tokenID >= 0 { label += delta }
        return []
    }

    /// Opens the message whose header `<|message|>` has just closed.
    private func openMuseMessage() throws {
        let header = label.trimmingCharacters(in: .whitespacesAndNewlines)
        label = ""
        guard header.hasPrefix(Self.museRole) else {
            // Someone else's turn is not the model's to write, and nothing
            // that follows one it made up is an answer or a call to run.
            let role = header.prefix { !$0.isWhitespace }
            guard MFTokenizer.Role(rawValue: String(role)) != nil else { throw failure(.malformed) }
            turnIsOver = true
            return
        }
        let words = header.dropFirst(Self.museRole.count).split(whereSeparator: \.isWhitespace)
        // The template addresses a message without a recipient to the user.
        let recipient = words.isEmpty
            ? "user" : words.first { $0.hasPrefix("to=") }.map { String($0.dropFirst(3)) }
        switch recipient {
        case "self"?: begin(.thought)
        case "user"?, "commentary"?: begin(.visible)
        case let tool? where MuseToolCallParser.isToolName(tool):
            // Refused before its arguments are written. The system message
            // also allows a plain `tool`; the call then names the tool.
            guard tool == "tool" || allowedTools.contains(tool) else { throw failure(.unknownTool(tool)) }
            callRecipient = tool
            toolTokens = []
        default: throw failure(.malformed)
        }
    }

    /// Ends the open message: a tool message is complete and can be parsed.
    ///
    /// Text where a header belongs has no recipient. If it ends the turn it is
    /// the answer; if the turn goes on it stays private, as thinking would.
    /// The start of a real header is dropped.
    private func closeMuseMessage(endsTurn: Bool) throws -> [StructuredAssistantEvent] {
        guard let tokens = toolTokens else {
            guard channel == .label, label.hasPrefix(Self.museRole) else { return [] }
            let text = label.dropFirst(Self.museRole.count).drop(while: \.isWhitespace)
            label = ""
            guard !text.hasPrefix("to="), !"to=".hasPrefix(text) else { return [] }
            begin(endsTurn ? .visible : .thought)
            return emit(String(text))
        }
        toolTokens = nil
        do {
            // Text without a token is a character the generation was cut in.
            guard !tokens.contains(-1) else { throw ToolCallParserError.malformed }
            let call = try MuseToolCallParser().parse(
                tokenizer.decode(tokens, skipSpecialTokens: false),
                allowedTools: allowedTools, id: idGenerator(), toolSchemas: toolSchemas)
            guard callRecipient == "tool" || callRecipient == call.name else {
                throw ToolCallParserError.malformed
            }
            emittedCalls += 1
            return [.toolCall(call)]
        } catch {
            failed = true
            throw error
        }
    }

    /// Starts a Muse message in `next`, a paragraph below any earlier one there.
    private func begin(_ next: Channel) {
        channel = next
        let earlier = next == .thought ? payloadCounts.reasoning : payloadCounts.visible
        paragraphBreak = earlier > 0 ? "\n\n" : ""
    }

    private func emit(_ delta: String) -> [StructuredAssistantEvent] {
        guard !delta.isEmpty else { return [] }
        let text = paragraphBreak + delta
        paragraphBreak = ""
        if channel == .visible { return [.content(text)] }
        onReasoning?(text)
        return []
    }

    private func failure(_ error: ToolCallParserError) -> ToolCallParserError {
        failed = true
        return error
    }

    /// End of stream: validates that no tool-call block was left unclosed.
    public func finish() throws -> [StructuredAssistantEvent] {
        if !failed, tokenizer.dialect == .museGlimmer {
            // The generation loop stops on `<|eot|>` without handing it over,
            // so this is what ends the last message. A call cut short throws.
            return try closeMuseMessage(endsTurn: true)
        }
        guard !failed, toolTokens == nil else {
            throw ToolCallParserError.malformed
        }
        return []
    }

    public var hasToolCalls: Bool { emittedCalls > 0 }
}
