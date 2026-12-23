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
    private var emittedCalls = 0
    private var failed = false

    /// Inkling 2: where the generation is. Between blocks, in a
    /// `<|message_model|>` header (a tool name may follow), or inside a
    /// thinking, visible or tool-call block; every block ends at
    /// `<|end_message|>`.
    private enum Inkling2Block { case between, header, thinking, visible, toolCall }
    private var inkling2Block: Inkling2Block = .between
    private var inkling2Header = ""
    private var inkling2CallHeader = ""

    /// Inkling 2 only, off by default: a JSON tool-call block that does not
    /// parse (invalid JSON, a tool the request did not offer, a header and
    /// body naming different tools) or is still open at the end becomes
    /// visible text, the block's body without framing, instead of an error.
    /// The servers turn it on so an OpenAI client gets the model's text with
    /// `finish_reason: stop` rather than a failed request. An oversized body
    /// still fails.
    public var inkling2MalformedToolCallsAsText = false

    /// How many tool-call blocks `inkling2MalformedToolCallsAsText` turned
    /// into text. A turn with any is not what a re-render of its reply gives
    /// (the KV holds tool-call framing, the reply is plain text), so servers
    /// do not keep it for prompt-prefix reuse.
    public private(set) var convertedInkling2MalformedToolCalls = 0

    /// The body of an Inkling 2 tool-call block as text: its tokens without
    /// any special token (EOS, when the block was still open).
    private func inkling2CallBody(_ tokens: [Int32]) -> String {
        tokenizer.decode(tokens.filter { !tokenizer.stopTokenIDs.contains($0) }, skipSpecialTokens: true)
    }

    /// A block's body turned into text: the content event, counted as visible
    /// payload (special tokens, which the text drops, are not counted).
    private func inkling2BodyAsText(_ tokens: [Int32]) -> [StructuredAssistantEvent] {
        convertedInkling2MalformedToolCalls += 1
        payloadCounts.visible += tokens.filter { id in
            !tokenizer.stopTokenIDs.contains(id)
                && !(tokenizer.decode([id], skipSpecialTokens: true).isEmpty
                     && !tokenizer.decode([id], skipSpecialTokens: false).isEmpty)
        }.count
        let body = inkling2CallBody(tokens)
        return body.isEmpty ? [] : [.content(body)]
    }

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
        channel = startsInThought ? .thought : .visible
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
        if tokenizer.dialect == .inkling2 {
            return try consumeInkling2(tokenID: tokenID, delta: delta)
        }
        // Inside a call only the two tool delimiters affect parser state.
        // Skip payload accounting and stop-set lookups for its body.
        if toolTokens != nil, tokenID != tokenizer.toolCallStartID, tokenID != tokenizer.toolCallEndID {
            let limit: Int
            switch tokenizer.dialect {
            case .chatml: limit = chatMLToolCallMaximumBytes
            case .minicpm: limit = MiniCPMToolCallParser.maximumBytes
            case .gemma: limit = GemmaToolCallParser.maximumBytes
            case .inkling2: limit = Inkling2ToolCallParser.maximumBytes
            }
            try appendToolToken(tokenID, maximumBytes: limit)
            return []
        }
        if tokenID >= 0,
           !tokenizer.stopTokenIDs.contains(tokenID),
           tokenID != tokenizer.thinkStartID, tokenID != tokenizer.thinkEndID,
           tokenID != tokenizer.channelStartID, tokenID != tokenizer.channelEndID,
           tokenID != tokenizer.toolCallStartID, tokenID != tokenizer.toolCallEndID,
           tokenID != tokenizer.toolResponseID, tokenID != tokenizer.toolResponseEndID,
           toolTokens == nil {
            if channel == .thought { payloadCounts.reasoning += 1 }
            else if channel == .visible { payloadCounts.visible += 1 }
        }
        switch tokenizer.dialect {
        case .chatml: return try consumeChatML(tokenID: tokenID, delta: delta)
        case .minicpm: return try consumeMiniCPM(tokenID: tokenID, delta: delta)
        case .inkling2: return try consumeInkling2(tokenID: tokenID, delta: delta)
        case .gemma: return try consumeGemma(tokenID: tokenID, delta: delta)
        }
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
                let call = try parseChatMLToolCall(text)
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                failed = true
                throw error
            }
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

    private var chatMLToolCallMaximumBytes: Int {
        usesJSONToolCalls
            ? MapleToolCallParser.maximumBytes
            : QwenToolCallParser.maximumBytes
    }

    // Thinking mode does not determine tool syntax: base Qwen 3.8 opens
    // thought blocks but its pinned template uses XML payloads.
    private var usesJSONToolCalls: Bool {
        tokenizer.usesJSONChatMLToolCalls
    }

    private func parseChatMLToolCall(_ text: String) throws -> ParsedToolCall {
        if usesJSONToolCalls {
            return try MapleToolCallParser().parse(
                text, allowedTools: allowedTools, id: idGenerator())
        }
        return try QwenToolCallParser().parse(
            text, allowedTools: allowedTools, id: idGenerator(), toolSchemas: toolSchemas)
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

    /// Inkling 2 transitions. A turn is a list of blocks,
    ///   `<|message_model|><|content_thinking|>…<|end_message|>`
    ///   `<|message_model|><|content_text|>…<|end_message|>`
    ///   `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":…}<|end_message|>`
    /// then `<|content_model_end_sampling|>`. Thinking goes to `onReasoning`;
    /// text, tool-error and text-invoke blocks are visible (the vendor's
    /// response template reads all three as content); a JSON block is a tool
    /// call for `Inkling2ToolCallParser`. Header text is a tool name, never
    /// content. Text outside any block is shown rather than dropped.
    private func consumeInkling2(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard let t = tokenizer.inkling2Tokens else {
            failed = true
            throw ToolCallParserError.malformed
        }
        if inkling2Block == .toolCall {
            if tokenID == t.endMessage {
                let tokens = toolTokens ?? []
                toolTokens = nil
                inkling2Block = .between
                inkling2Header = ""
                let text = tokenizer.decode(tokens, skipSpecialTokens: false)
                do {
                    let call = try Inkling2ToolCallParser().parse(
                        text, headerName: inkling2CallHeader,
                        allowedTools: allowedTools, id: idGenerator())
                    emittedCalls += 1
                    return [.toolCall(call)]
                } catch {
                    if inkling2MalformedToolCallsAsText {
                        return inkling2BodyAsText(tokens)
                    }
                    failed = true
                    throw error
                }
            }
            if tokenID >= 0 {
                try appendToolToken(tokenID, maximumBytes: Inkling2ToolCallParser.maximumBytes)
            } else if !delta.isEmpty, !inkling2MalformedToolCallsAsText {
                // Flushed text at the end: its bytes are already in `tokens`
                // by id, so the text fallback must not add them twice.
                for id in tokenizer.encode(delta, addBOS: false) {
                    try appendToolToken(id, maximumBytes: Inkling2ToolCallParser.maximumBytes)
                }
            }
            return []
        }
        switch tokenID {
        case t.messageModel:
            inkling2Block = .header
            inkling2Header = ""
            return []
        case t.contentThinking:
            inkling2Block = .thinking
            return []
        case t.contentText, t.contentToolError, t.contentInvokeToolText:
            inkling2Block = .visible
            return []
        case t.contentInvokeToolJSON:
            inkling2Block = .toolCall
            inkling2CallHeader = inkling2Header
            toolTokens = []
            return []
        case t.endMessage:
            // A header names only the block it opens.
            inkling2Block = .between
            inkling2Header = ""
            return []
        case _ where tokenizer.stopTokenIDs.contains(tokenID):
            return []
        default:
            break
        }
        switch inkling2Block {
        case .header:
            inkling2Header += delta
            return []
        case .thinking:
            if tokenID >= 0 { payloadCounts.reasoning += 1 }
            if !delta.isEmpty { onReasoning?(delta) }
            return []
        case .visible, .between:
            if tokenID >= 0 { payloadCounts.visible += 1 }
            return delta.isEmpty ? [] : [.content(delta)]
        case .toolCall:
            return []
        }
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

    /// Release any withheld text. Every supported dialect frames tool calls
    /// with special tokens, so nothing is ever withheld; kept so callers can
    /// drain before deciding whether to finish.
    public func drain() -> [StructuredAssistantEvent] { [] }

    /// End of stream: validates that no tool-call block was left unclosed.
    public func finish() throws -> [StructuredAssistantEvent] {
        if !failed, let tokens = toolTokens, inkling2MalformedToolCallsAsText, tokenizer.dialect == .inkling2 {
            // A tool-call block still open at the end: its body as text.
            toolTokens = nil
            return inkling2BodyAsText(tokens)
        }
        guard !failed, toolTokens == nil else {
            throw ToolCallParserError.malformed
        }
        return []
    }

    public var hasToolCalls: Bool { emittedCalls > 0 }
}
