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
        let messages = isMuse ? messages.map(MuseText.message) : messages
        let tools = isMuse ? tools.map(MuseText.tool) : tools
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
        if isMuse, context["enable_thinking"] == .boolean(false) {
            throw EngineError.invalidRequest(
                message: "this model always reasons; reasoning_effort must be low, medium, high, or xhigh",
                param: "reasoning_effort", code: "unsupported_value")
        }
        do {
            return try template.render(context)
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
/// become a control token. The renderer looks for the pair by `Character`,
/// though, and passes over one whose `<` is joined to the mark before it,
/// while llama.cpp reads bytes and still finds the token. The template also
/// leaves open the two frames it writes as plain text: an argument can close
/// its own ATEM tag, and a tool result can close `<tool_output>` and go on
/// with a call the model never made. All of it is broken here by bytes, with
/// the template's own space after the `<`. Other text is not touched.
private enum MuseText {
    private static let control = [Array("|".utf8)]
    private static let call = control + ["atem:", "/atem:"].map { Array($0.utf8) }
    private static let result = call + ["tool_output", "/tool_output"].map { Array($0.utf8) }

    static func message(_ message: MFTokenizer.Message) -> MFTokenizer.Message {
        MFTokenizer.Message(
            role: message.role,
            content: message.content.map { broken($0, at: message.role == .tool ? result : control) },
            toolCalls: message.toolCalls.map {
                MFTokenizer.HistoricalToolCall(id: broken($0.id, at: control), name: broken($0.name, at: control),
                                               arguments: broken($0.arguments, at: call))
            },
            toolCallID: message.toolCallID.map { broken($0, at: control) },
            name: message.name.map { broken($0, at: control) },
            reasoningContent: message.reasoningContent.map { broken($0, at: control) })
    }

    static func tool(_ tool: MFTokenizer.FunctionDefinition) -> MFTokenizer.FunctionDefinition {
        MFTokenizer.FunctionDefinition(name: broken(tool.name, at: control),
                                       description: broken(tool.description, at: control),
                                       parameters: broken(tool.parameters, at: control))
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

    private static func broken(_ value: JSONValue, at openings: [[UInt8]]) -> JSONValue {
        switch value {
        case .string(let text): .string(broken(text, at: openings))
        case .array(let items): .array(items.map { broken($0, at: openings) })
        case .object(let members):
            .object(Dictionary(members.map { (broken($0.key, at: openings), broken($0.value, at: openings)) },
                               uniquingKeysWith: { first, _ in first }))
        default: value
        }
    }
}
