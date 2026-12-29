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
        // Inside a call only the two tool delimiters affect parser state.
        // Skip payload accounting and stop-set lookups for its body.
        if toolTokens != nil, tokenID != tokenizer.toolCallStartID, tokenID != tokenizer.toolCallEndID {
            let limit: Int
            switch tokenizer.dialect {
            case .chatml: limit = QwenToolCallParser.maximumBytes
            case .minicpm: limit = MiniCPMToolCallParser.maximumBytes
            case .gemma: limit = GemmaToolCallParser.maximumBytes
            case .k2Horizon: limit = QwenToolCallParser.maximumBytes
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
        case .gemma: return try consumeGemma(tokenID: tokenID, delta: delta)
        case .k2Horizon: return try consumeChatML(tokenID: tokenID, delta: delta)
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
                let call = tokenizer.dialect == .k2Horizon
                    ? try parseK2HorizonToolCall(text)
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

    private func parseK2HorizonToolCall(_ text: String) throws -> ParsedToolCall {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let keyOpen = "<ifm|arg_key>"
        let keyClose = "</ifm|arg_key>"
        let valOpen = "<ifm|arg_value>"
        let valClose = "</ifm|arg_value>"
        let nameEnd = trimmed.range(of: keyOpen)?.lowerBound ?? trimmed.endIndex
        let fnName = trimmed[..<nameEnd].trimmingCharacters(in: .whitespacesAndNewlines)
        guard !fnName.isEmpty else { throw ToolCallParserError.malformed }
        var qwenXML = "<function=\(fnName)>\n"
        var cursor = nameEnd
        while let ko = trimmed.range(of: keyOpen, range: cursor..<trimmed.endIndex) {
            guard let kc = trimmed.range(of: keyClose, range: ko.upperBound..<trimmed.endIndex),
                  let vo = trimmed.range(of: valOpen, range: kc.upperBound..<trimmed.endIndex),
                  let vc = trimmed.range(of: valClose, range: vo.upperBound..<trimmed.endIndex) else {
                throw ToolCallParserError.malformed
            }
            let k = trimmed[ko.upperBound..<kc.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            let v = trimmed[vo.upperBound..<vc.lowerBound]
            qwenXML += "<parameter=\(k)>\n\(v)\n</parameter>\n"
            cursor = vc.upperBound
        }
        qwenXML += "</function>"
        return try QwenToolCallParser().parse(
            qwenXML, allowedTools: allowedTools, id: idGenerator(), toolSchemas: toolSchemas)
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

    /// End of stream: validates that no tool-call block was left unclosed.
    public func finish() throws -> [StructuredAssistantEvent] {
        guard !failed, toolTokens == nil else {
            throw ToolCallParserError.malformed
        }
        return []
    }

    public var hasToolCalls: Bool { emittedCalls > 0 }
}
