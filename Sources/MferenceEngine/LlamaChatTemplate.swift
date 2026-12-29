import Foundation
import Jinja
import Mference

/// A GGUF model's own chat template (`tokenizer.chat_template`), rendered with
/// the repository's patched swift-jinja.
///
/// The context is the one swift-transformers builds (`lstripBlocks` and
/// `trimBlocks`, `messages`, `tools`, `add_generation_prompt`, `bos_token` /
/// `eos_token`, plus keyword arguments). The rendered bytes are checked by
/// committed fixtures.
struct LlamaChatTemplate: Sendable {
    let source: String
    private let template: Template
    private let bosToken: String?
    private let eosToken: String?
    /// Muse Glimmer's template, the only one that writes ATEM tool calls.
    private let isMuse: Bool

    init(source: String, bosToken: String?, eosToken: String?) throws {
        self.source = source
        isMuse = source.contains("<atem:function_calls>")
        do {
            template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))
        } catch {
            throw LlamaBackendError.invalidChatTemplate("\(error)")
        }
        self.bosToken = bosToken
        self.eosToken = eosToken
    }

    /// Removes a leading BOS / trailing EOS the template printed when
    /// tokenization adds that token itself, as llama.cpp's
    /// `common_chat_templates_apply` does, so the prompt never carries it
    /// twice.
    func strippingImplicitSpecialTokens(_ rendered: String, addsBOS: Bool, addsEOS: Bool) -> String {
        var text = Substring(rendered)
        if addsBOS, let bosToken, !bosToken.isEmpty, text.hasPrefix(bosToken) {
            text = text.dropFirst(bosToken.count)
        }
        if addsEOS, let eosToken, !eosToken.isEmpty, text.hasSuffix(eosToken) {
            text = text.dropLast(eosToken.count)
        }
        return String(text)
    }

    /// Whether the template reads `enable_thinking`, the Qwen thinking switch.
    var readsEnableThinking: Bool { source.contains("enable_thinking") }

    /// Whether the template reads `reasoning_effort` (`xhigh`, `medium`,
    /// `low`, and Muse's `high`).
    var readsReasoningEffort: Bool { source.contains("reasoning_effort") }

    /// What this template calls the engine's `medium` effort: `medium` where it
    /// names that level, else `high`. Qwen4's
    /// template takes xhigh, high, low and off and raises on any other level.
    var mediumEffortName: String { source.contains("medium") ? "medium" : "high" }

    /// Gemma R4 was trained with low, medium and high. Preserve the
    /// xhigh spelling on Qwen and on templates without this convention.
    var highEffortName: String {
        source.contains("<|channel>thought") && source.contains("effort_meaning") ? "high" : "xhigh"
    }

    /// The template kwargs for a request, as llama-server passes them: an
    /// omitted effort sets nothing, so the template's own default holds;
    /// `none` turns thinking off; any other effort turns it on and, for a
    /// template that reads it, names the level (`medium` by the template's own
    /// name for it, `mediumEffortName`). An effort that only stands for
    /// `enable_thinking: true` names no level, so the template's default holds.
    /// `none` is passed on even to a template that does not read the switch:
    /// `render` refuses it for Muse, which would otherwise think at `xhigh`.
    static func keywordArguments(reasoningEffort: QwenReasoningEffort?,
                                 preserveThinking: Bool,
                                 readsEnableThinking: Bool,
                                 readsReasoningEffort: Bool = false,
                                 mediumEffortName: String = "medium",
                                 highEffortName: String = "xhigh",
                                 effortFromThinkingSwitch: Bool = false) -> [String: any Sendable] {
        var kwargs: [String: any Sendable] = [:]
        if let reasoningEffort, readsEnableThinking || reasoningEffort == .off {
            kwargs["enable_thinking"] = reasoningEffort != .off
        }
        // A bare switch names no level only where the template has the switch.
        let namesLevel = !(effortFromThinkingSwitch && readsEnableThinking)
        if readsReasoningEffort, namesLevel, let reasoningEffort, reasoningEffort != .off {
            switch reasoningEffort {
            case .medium: kwargs["reasoning_effort"] = mediumEffortName
            case .xhigh: kwargs["reasoning_effort"] = highEffortName
            default: kwargs["reasoning_effort"] = reasoningEffort.rawValue
            }
        }
        if preserveThinking { kwargs["preserve_thinking"] = true }
        return kwargs
    }

    /// Renders the prompt. `mediaCounts` gives, by message index, how many
    /// images that message carries; each becomes one `mediaMarker` ahead of
    /// its text, for `mtmd_tokenize` to replace with the image.
    func render(messages: [MFTokenizer.Message],
                tools: [MFTokenizer.FunctionDefinition],
                addGenerationPrompt: Bool = true,
                keywordArguments: [String: any Sendable] = [:],
                mediaCounts: [Int: Int] = [:],
                mediaMarker: String = "") throws -> String {
        if isMuse {
            try EngineRequest.validateTools(messages: messages, tools: tools, dialect: .museGlimmer)
        }
        let messages = isMuse ? try messages.map(MuseText.message) : messages
        let tools = isMuse ? try tools.map(MuseText.tool) : tools
        var context: [String: Value] = [
            "messages": try .array(messages.enumerated().map { index, message in
                try Value(any: Self.templateMessage(message, mediaMarkers: mediaCounts[index] ?? 0,
                                                    marker: mediaMarker))
            }),
            "add_generation_prompt": .boolean(addGenerationPrompt),
        ]
        if !tools.isEmpty {
            context["tools"] = try .array(tools.map { try Self.templateTool($0, closingSchema: isMuse) })
        }
        if let bosToken { context["bos_token"] = .string(bosToken) }
        if let eosToken { context["eos_token"] = .string(eosToken) }
        for (key, value) in keywordArguments {
            context[key] = try Value(any: value)
        }
        if isMuse,
           context["enable_thinking"] == .boolean(false)
            || context["reasoning_effort"] == .string(QwenReasoningEffort.off.rawValue) {
            throw EngineError.invalidRequest(
                message: "this model always reasons; reasoning_effort must be low, medium, high, or xhigh",
                param: "reasoning_effort", code: "unsupported_value")
        }
        let environment: Jinja.Environment?
        if isMuse {
            context.removeValue(forKey: "replace")
            let museEnvironment = Jinja.Environment()
            museEnvironment["replace"] = MuseText.replaceFilter
            environment = museEnvironment
        } else {
            environment = nil
        }
        do {
            return try template.render(context, environment: environment)
        } catch {
            throw EngineError.invalidRequest(message: "chat template failed: \(error)",
                                             param: "messages", code: "invalid_chat_template")
        }
    }

    /// The dictionary a template sees for a message.
    ///
    /// A message with `mediaMarkers` images is the content-part list
    /// llama.cpp's server builds for it (one media-marker part per image,
    /// then the text part) joined into one string as llama.cpp's
    /// `common_chat_msg` does whenever a message holds media: the parts are
    /// concatenated with no newline beside a marker. The template then sees
    /// plain text, and `mtmd_tokenize` turns each marker into
    /// `<|vision_start|>` image `<|vision_end|>`. A message without images is
    /// passed exactly as before.
    static func templateMessage(_ message: MFTokenizer.Message,
                                mediaMarkers: Int = 0,
                                marker: String = "") throws -> [String: any Sendable] {
        let content: String? = mediaMarkers > 0
            ? String(repeating: marker, count: mediaMarkers) + (message.content ?? "")
            : message.content
        var value: [String: any Sendable] = [
            "role": message.role.rawValue,
            "content": content as (any Sendable)?,
        ]
        if !message.toolCalls.isEmpty {
            value["tool_calls"] = try message.toolCalls.map { call -> [String: any Sendable] in
                [
                    "id": call.id,
                    "type": "function",
                    "function": [
                        "name": call.name,
                        "arguments": try call.arguments.jinjaSendableValue(),
                    ] as [String: any Sendable],
                ]
            }
        }
        if let toolCallID = message.toolCallID { value["tool_call_id"] = toolCallID }
        if let name = message.name { value["name"] = name }
        if let reasoning = message.reasoningContent { value["reasoning_content"] = reasoning }
        return value
    }

    /// A tool in the OpenAI shape, keyed in the order llama.cpp builds it
    /// (`type`, then `function` with `name`, `description`, `parameters`), so
    /// a template's `tool | tojson` prints the same bytes as llama.cpp's
    /// renderer. The schema itself is a `JSONValue`, whose object keys carry
    /// no order; they render sorted.
    ///
    /// `closingSchema` states `additionalProperties: false`, last, in a schema
    /// that leaves it out. Muse's template prints the same bytes by slicing
    /// the schema's JSON, which takes this renderer quadratic time.
    static func templateTool(_ tool: MFTokenizer.FunctionDefinition, closingSchema: Bool = false) throws -> Value {
        var parameters = try Value(any: tool.parameters.jinjaSendableValue())
        if closingSchema, case .object(var schema) = parameters, !schema.isEmpty,
           !schema.keys.contains("additionalProperties") {
            schema[.string("additionalProperties")] = .boolean(false)
            parameters = .object(schema)
        }
        let function: OrderedDictionary<String, Value> = [
            "name": .string(tool.name),
            "description": .string(tool.description),
            "parameters": parameters,
        ]
        let wrapper: OrderedDictionary<String, Value> = [
            "type": .string("function"),
            "function": .object(function),
        ]
        return .object(wrapper)
    }
}

/// Request text made safe for Muse Glimmer's template.
///
/// The template breaks each `<|` it is given into `< |`, so that no text can
/// become a control token, and uses `replace` in `esc_header` and `esc_attr`
/// to scrub newlines and XML attribute delimiters. Swift's default `replace`
/// filter matches by `Character`, so CRLF (`\r\n`) and joining marks (`U+0600`
/// before a delimiter, `U+0301` after one) slip past it. Muse renders with a
/// byte/scalar-exact `replace` filter in its own `Environment`, and `MuseText`
/// breaks the frames the template writes as plain text (ATEM argument values
/// and `<tool_output>` tool results) while keeping top-level ATEM argument
/// keys (escaped by `esc_attr`) and ordinary user/assistant prose intact and
/// refusing colliding object keys deterministically.
private enum MuseText {
    private static let control = [Array("|".utf8)]
    private static let call = control + ["atem:", "/atem:"].map { Array($0.utf8) }
    private static let result = call + ["tool_output", "/tool_output"].map { Array($0.utf8) }

    static func message(_ message: MFTokenizer.Message) throws -> MFTokenizer.Message {
        MFTokenizer.Message(
            role: message.role,
            content: message.content.map { broken($0, at: message.role == .tool ? result : control) },
            toolCalls: try message.toolCalls.map {
                MFTokenizer.HistoricalToolCall(id: broken($0.id, at: control), name: broken($0.name, at: control),
                                               arguments: try arguments($0.arguments))
            },
            toolCallID: message.toolCallID.map { broken($0, at: control) },
            name: message.name.map { broken($0, at: control) },
            reasoningContent: message.reasoningContent.map { broken($0, at: control) })
    }

    static func tool(_ tool: MFTokenizer.FunctionDefinition) throws -> MFTokenizer.FunctionDefinition {
        MFTokenizer.FunctionDefinition(name: broken(tool.name, at: control),
                                       description: broken(tool.description, at: control),
                                       parameters: try broken(tool.parameters, at: control, param: "tools"))
    }

    /// Top-level argument keys become ATEM attribute names, whose `<` is
    /// escaped by `esc_attr` (`&lt;`), so keys like `<atem:x` keep their name
    /// while values (including nested object keys) still protect the frame.
    private static func arguments(_ value: JSONValue) throws -> JSONValue {
        guard case .object(let members) = value else {
            return try broken(value, at: call, param: "messages")
        }
        var sanitized: [String: JSONValue] = [:]
        sanitized.reserveCapacity(members.count)
        var renderedKeys: Set<String> = []
        renderedKeys.reserveCapacity(members.count)
        for (rawKey, rawValue) in members {
            let key = broken(rawKey, at: control)
            let renderedKey = escapedHeader(key)
            guard sanitized[key] == nil, renderedKeys.insert(renderedKey).inserted else {
                throw keyCollision(param: "messages")
            }
            sanitized[key] = try broken(rawValue, at: call, param: "messages")
        }
        return .object(sanitized)
    }

    /// `text` with a space put in after each `<` that one of `openings` follows.
    private static func broken(_ text: String, at openings: [[UInt8]]) -> String {
        let less = UInt8(ascii: "<")
        guard text.utf8.contains(less) else { return text }
        let bytes = Array(text.utf8)
        var result: [UInt8] = []
        result.reserveCapacity(bytes.count + 16)
        for (index, byte) in bytes.enumerated() {
            result.append(byte)
            if byte == less, openings.contains(where: { bytes[(index + 1)...].starts(with: $0) }) {
                result.append(UInt8(ascii: " "))
            }
        }
        return String(decoding: result, as: UTF8.self)
    }

    private static func broken(_ value: JSONValue, at openings: [[UInt8]], param: String) throws -> JSONValue {
        switch value {
        case .string(let text):
            return .string(broken(text, at: openings))
        case .array(let items):
            return .array(try items.map { try broken($0, at: openings, param: param) })
        case .object(let members):
            var sanitized: [String: JSONValue] = [:]
            sanitized.reserveCapacity(members.count)
            var renderedKeys: Set<String> = []
            renderedKeys.reserveCapacity(members.count)
            for (rawKey, rawValue) in members {
                let key = broken(rawKey, at: openings)
                let renderedKey = escapedText(key)
                guard sanitized[key] == nil, renderedKeys.insert(renderedKey).inserted else {
                    throw keyCollision(param: param)
                }
                sanitized[key] = try broken(rawValue, at: openings, param: param)
            }
            return .object(sanitized)
        default:
            return value
        }
    }

    private static func keyCollision(param: String) -> EngineError {
        .invalidRequest(
            message: "object keys collide after escaping for this model's chat template",
            param: param, code: "invalid_value")
    }

    private static func escapedText(_ text: String) -> String {
        let noControl = replacingBytes(in: text, old: "<|", with: "< |", limit: nil)
        let noImage = replacingBytes(in: noControl, old: "<image>", with: "< image>", limit: nil)
        return replacingBytes(in: noImage, old: "<video>", with: "< video>", limit: nil)
    }

    private static func escapedHeader(_ text: String) -> String {
        let noCR = replacingBytes(in: escapedText(text), old: "\r", with: " ", limit: nil)
        return replacingBytes(in: noCR, old: "\n", with: " ", limit: nil)
    }

    /// Byte/scalar-exact `replace` filter scoped to Muse's render environment.
    static let replaceFilter: Value = .function { args, kwargs, _ in
        let text = (args.first ?? .undefined).description
        let positional = Array(args.dropFirst())
        func resolve(_ index: Int, _ name: String, required: Bool) throws -> Value? {
            let hasPositional = index < positional.count
            let hasKeyword = kwargs[name] != nil
            if hasPositional && hasKeyword {
                throw JinjaError.runtime("Argument '\(name)' passed both positionally and as keyword.")
            }
            if hasPositional { return positional[index] }
            if let value = kwargs[name] { return value }
            if required {
                throw JinjaError.runtime("Missing required argument '\(name)' for filter.")
            }
            return nil
        }
        for name in kwargs.keys where name != "old" && name != "new" && name != "count" {
            throw JinjaError.runtime("Unexpected keyword argument '\(name)' for filter.")
        }
        guard let old = try resolve(0, "old", required: true)?.description,
              let new = try resolve(1, "new", required: true)?.description else {
            throw JinjaError.runtime("Missing required argument for filter.")
        }
        let countValue = try resolve(2, "count", required: false)
        let limit: Int?
        if case .int(let count)? = countValue, count >= 0 {
            limit = count
        } else {
            limit = nil
        }
        return .string(replacingBytes(in: text, old: old, with: new, limit: limit))
    }

    private static func replacingBytes(in text: String, old: String, with new: String, limit: Int?) -> String {
        if let limit, limit == 0 { return text }
        if old.isEmpty {
            var out = ""
            var count = 0
            if limit.map({ count < $0 }) ?? true {
                out += new
                count += 1
            }
            for scalar in text.unicodeScalars {
                out.unicodeScalars.append(scalar)
                if limit.map({ count < $0 }) ?? true {
                    out += new
                    count += 1
                }
            }
            return out
        }
        let bytes = Array(text.utf8)
        let needle = Array(old.utf8)
        guard needle.count <= bytes.count else { return text }
        let replacement = Array(new.utf8)
        var out: [UInt8] = []
        var copyStart = 0
        var index = 0
        var replacements = 0
        let first = needle[0]
        let lastStart = bytes.count - needle.count
        while index <= lastStart {
            if let limit, replacements >= limit { break }
            if bytes[index] == first,
               bytes[index..<(index + needle.count)].elementsEqual(needle) {
                if out.isEmpty { out.reserveCapacity(bytes.count) }
                out.append(contentsOf: bytes[copyStart..<index])
                out.append(contentsOf: replacement)
                index += needle.count
                copyStart = index
                replacements += 1
            } else {
                index += 1
            }
        }
        guard replacements > 0 else { return text }
        out.append(contentsOf: bytes[copyStart...])
        return String(decoding: out, as: UTF8.self)
    }
}
