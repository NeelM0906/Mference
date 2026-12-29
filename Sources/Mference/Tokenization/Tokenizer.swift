import Foundation
import Tokenizers

public enum MFTokenizerError: Error, CustomStringConvertible {
    case missingSpecialToken(String)

    public var description: String {
        switch self {
        case .missingSpecialToken(let t): return "tokenizer missing required special token: \(t)"
        }
    }
}

/// Chat framing dialect, resolved from the loaded tokenizer's special tokens.
///
/// `.minicpm` is detected by the `<function` special token beside
/// `<|im_end|>`, `.chatml` by `<|im_end|>` alone, `.gemma` by its turn,
/// channel and tool delimiters, and `.museGlimmer` by its message markers.
/// A tokenizer with none of them is refused.
public enum ChatDialect: String, Sendable {
    /// Swift-Qwen4: ChatML framing with XML tool calls.
    case chatml
    /// MiniCPM5: ChatML framing with `<s>` first, XML `<function …>` tool
    /// calls, `<tool_response>` results inside user turns, two EOS ids.
    case minicpm
    /// Gemma 4 turn, channel and tool delimiters.
    case gemma
    /// K2-Horizon (`<|ifm|im_end|>`, `<ifm|think>`/`</ifm|think>`).
    case k2Horizon
    /// Muse Glimmer 1.5: `<|start|>role to=recipient<|message|>body`, ended by
    /// `<|eom|>` inside a turn and by `<|eot|>` at its end, with tool calls as
    /// ATEM tags in plain text.
    case museGlimmer
}

/// The tokenizer of a loaded model with typed accessors for the special-token
/// IDs the engine needs. Prompts are rendered by the GGUF's own chat template.
/// Literal control-token text in user content is a trusted-input limitation.
public struct MFTokenizer: @unchecked Sendable {
    public let dialect: ChatDialect
    public let bosID: Int32
    public let eosID: Int32
    public let padID: Int32
    public let endOfTurnID: Int32
    /// Muse's `<|eom|>`: a message ends and the turn goes on.
    public let endOfMessageID: Int32?
    /// The tool markers match no token where the dialect writes them as text (Muse).
    public let toolCallStartID: Int32
    public let toolCallEndID: Int32
    public let toolResponseID: Int32
    public let toolResponseEndID: Int32
    /// `<think>` / `</think>`, Gemma's channel markers, or Muse's `<|start|>` /
    /// `<|message|>` around a message header.
    public let channelStartID: Int32
    public let channelEndID: Int32
    /// `<think>` / `</think>` special-token IDs.
    public let thinkStartID: Int32?
    public let thinkEndID: Int32?
    public let stopTokenIDs: Set<Int32>

    /// BOS prepended by `encode(_:addBOS:)`; nil for ChatML, which has none.
    private let bosPrefixID: Int32?
    let tokenizer: any Tokenizer

    public init(tokenizer: any Tokenizer) throws {
        self.tokenizer = tokenizer
        func has(_ token: String) -> Bool { Self.specialTokenID(tokenizer, token) != nil }
        let resolved: ResolvedSpecialTokens
        if has(Self.imEndMark) {
            // Both share `<|im_end|>`; the `<function` special token is what
            // no Qwen tokenizer carries.
            if has(Self.miniCPMFunctionOpen) {
                dialect = .minicpm
                resolved = try Self.resolveMiniCPMTokens(tokenizer)
            } else {
                dialect = .chatml
                resolved = try Self.resolveChatMLTokens(tokenizer)
            }
        } else if ["<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"].allSatisfy(has) {
            dialect = .gemma
            resolved = try Self.resolveGemmaTokens(tokenizer)
        } else if has("<|ifm|im_end|>") {
            dialect = .k2Horizon
            resolved = try Self.resolveK2HorizonTokens(tokenizer)
        } else if ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"].allSatisfy(has) {
            dialect = .museGlimmer
            resolved = try Self.resolveMuseGlimmerTokens(tokenizer)
        } else {
            throw MFTokenizerError.missingSpecialToken(Self.imEndMark)
        }
        bosID = resolved.bosID
        bosPrefixID = resolved.bosPrefixID
        eosID = resolved.eosID
        padID = resolved.padID
        endOfTurnID = resolved.endOfTurnID
        endOfMessageID = resolved.endOfMessageID
        toolCallStartID = resolved.toolCallStartID
        toolCallEndID = resolved.toolCallEndID
        toolResponseID = resolved.toolResponseID
        toolResponseEndID = resolved.toolResponseEndID
        channelStartID = resolved.channelStartID
        channelEndID = resolved.channelEndID
        thinkStartID = resolved.thinkStartID
        thinkEndID = resolved.thinkEndID
        stopTokenIDs = resolved.stopTokenIDs
    }

    private struct ResolvedSpecialTokens {
        let bosID: Int32
        let bosPrefixID: Int32?
        let eosID: Int32
        let padID: Int32
        let endOfTurnID: Int32
        let toolCallStartID: Int32
        let toolCallEndID: Int32
        let toolResponseID: Int32
        let toolResponseEndID: Int32
        let channelStartID: Int32
        let channelEndID: Int32
        let thinkStartID: Int32?
        let thinkEndID: Int32?
        let stopTokenIDs: Set<Int32>
        var endOfMessageID: Int32?
    }

    /// Resolves a token string to its ID, rejecting the unk-token fallback
    /// some tokenizers substitute for out-of-vocabulary strings.
    private static func specialTokenID(_ tokenizer: any Tokenizer, _ token: String) -> Int? {
        guard let id = tokenizer.convertTokenToId(token),
              tokenizer.convertIdToToken(id) == token else { return nil }
        return id
    }

    private static func resolveChatMLTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw MFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        // `<|im_start|>` is required even though no stored property holds it;
        // template rendering relies on the tokenizer recognizing its text.
        _ = try id(Self.imStartMark)
        let imEnd = try id(Self.imEndMark)
        let endOfText = try id("<|endoftext|>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        return ResolvedSpecialTokens(
            bosID: endOfText,
            bosPrefixID: nil,
            eosID: endOfText,
            padID: endOfText,
            endOfTurnID: imEnd,
            toolCallStartID: try id("<tool_call>"),
            toolCallEndID: try id("</tool_call>"),
            toolResponseID: try id("<tool_response>"),
            toolResponseEndID: try id("</tool_response>"),
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [imEnd, endOfText])
    }

    static let miniCPMFunctionOpen = "<function"
    static let miniCPMFunctionClose = "</function>"

    /// MiniCPM5: ChatML framing with `<s>` first, thinking markers that are not
    /// flagged special but are still single ids, and two EOS ids, `</s>` and
    /// `<|im_end|>`; both stop generation.
    private static func resolveMiniCPMTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw MFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        let bos = try id("<s>")
        let eos = try id("</s>")
        _ = try id(Self.imStartMark)
        let imEnd = try id(Self.imEndMark)
        let functionOpen = try id(Self.miniCPMFunctionOpen)
        let functionClose = try id(Self.miniCPMFunctionClose)
        _ = try id("<param")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        return ResolvedSpecialTokens(
            bosID: bos,
            bosPrefixID: bos,
            eosID: imEnd,
            padID: eos,
            endOfTurnID: imEnd,
            toolCallStartID: functionOpen,
            toolCallEndID: functionClose,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [eos, imEnd])
    }

    private static func resolveK2HorizonTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw MFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        let bos = try id("<|ifm|begin_of_text|>")
        let eos = try id("<|ifm|endoftext|>")
        let imEnd = try id("<|ifm|im_end|>")
        let thinkStart = try id("<ifm|think>")
        let thinkEnd = try id("</ifm|think>")
        let toolCallStart = try id("<ifm|tool_call>")
        let toolCallEnd = try id("</ifm|tool_call>")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        return ResolvedSpecialTokens(
            bosID: bos,
            bosPrefixID: nil,
            eosID: eos,
            padID: eos,
            endOfTurnID: imEnd,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [eos, imEnd])
    }

    private static func resolveMuseGlimmerTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw MFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        // No token has a negative id, and -1 already stands for flushed text.
        let absent: Int32 = -2
        let bos = try id("<|begin_of_text|>")
        let eos = try id("<|end_of_text|>")
        let eot = try id("<|eot|>")
        return ResolvedSpecialTokens(
            bosID: bos,
            bosPrefixID: bos,
            eosID: eos,
            padID: try id("<|finetune_right_pad|>"),
            endOfTurnID: eot,
            toolCallStartID: absent,
            toolCallEndID: absent,
            toolResponseID: absent,
            toolResponseEndID: absent,
            channelStartID: try id("<|start|>"),
            channelEndID: try id("<|message|>"),
            thinkStartID: nil,
            thinkEndID: nil,
            // Not `<|eom|>`: reasoning, commentary and every tool call but
            // the turn's last end with it, and the answer comes after.
            stopTokenIDs: [eos, eot],
            endOfMessageID: try id("<|eom|>"))
    }

    private static func resolveGemmaTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw MFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        let bos = try id("<bos>")
        let eos = try id("<eos>")
        let pad = try id("<pad>")
        let eot = try id("<turn|>")
        let toolCallStart = try id("<|tool_call>")
        let toolCallEnd = try id("<tool_call|>")
        let toolResponse = try id("<|tool_response>")
        let toolResponseEnd = try id("<tool_response|>")
        let channelStart = try id("<|channel>")
        let channelEnd = try id("<channel|>")
        return ResolvedSpecialTokens(
            bosID: bos,
            bosPrefixID: bos,
            eosID: eos,
            padID: pad,
            endOfTurnID: eot,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: channelStart,
            channelEndID: channelEnd,
            thinkStartID: nil,
            thinkEndID: nil,
            // The first tool-response token hands control back to the host.
            stopTokenIDs: [eos, eot, toolResponse])
    }

    static let imStartMark = "<|im_start|>"
    static let imEndMark = "<|im_end|>"

    /// Encode UTF-8 text to token IDs. `addBOS = true` prepends the dialect's
    /// BOS where it has one; ChatML has none.
    public func encode(_ text: String, addBOS: Bool = true) -> [Int32] {
        let base = tokenizer.encode(text: text, addSpecialTokens: false).map(Int32.init)
        guard addBOS, let bosPrefixID else { return base }
        return [bosPrefixID] + base
    }

    /// Decode token IDs to text. `skipSpecialTokens` strips BOS/EOS/turn markers from the output.
    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        tokenizer.decode(tokens: ids.map(Int.init), skipSpecialTokens: skipSpecialTokens)
    }

    // MARK: - Chat messages

    public enum Role: String, Sendable { case system, developer, user, assistant, tool }
    public struct HistoricalToolCall: Sendable, Equatable {
        public let id: String
        public let name: String
        public let arguments: JSONValue

        public init(id: String, name: String, arguments: JSONValue) {
            self.id = id
            self.name = name
            self.arguments = arguments
        }
    }

    public struct FunctionDefinition: Sendable, Equatable {
        public let name: String
        public let description: String
        public let parameters: JSONValue

        public init(name: String, description: String, parameters: JSONValue) {
            self.name = name
            self.description = description
            self.parameters = parameters
        }
    }

    public struct Message: Sendable, Equatable {
        public let role: Role
        public let content: String?
        public let toolCalls: [HistoricalToolCall]
        public let toolCallID: String?
        public let name: String?
        public let reasoningContent: String?

        public init(role: Role, content: String) {
            self.role = role
            self.content = content
            self.toolCalls = []
            self.toolCallID = nil
            self.name = nil
            self.reasoningContent = nil
        }

        public init(role: Role,
                    content: String?,
                    toolCalls: [HistoricalToolCall] = [],
                    toolCallID: String? = nil,
                    name: String? = nil,
                    reasoningContent: String? = nil) {
            self.role = role
            self.content = content
            self.toolCalls = toolCalls
            self.toolCallID = toolCallID
            self.name = name
            self.reasoningContent = reasoningContent
        }
    }
}
