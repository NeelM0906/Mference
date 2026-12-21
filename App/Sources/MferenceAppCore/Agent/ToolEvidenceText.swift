import Foundation

/// llama.cpp recognizes control tokens in the fully rendered prompt. Keep
/// literal examples in third-party data from becoming turns or tool calls.
/// The original document, citation, saved arguments and draft stay intact.
enum ToolEvidenceText {
    static func escapingControls(_ text: String) -> String {
        guard text.contains("<") else { return text }
        return text.replacingOccurrences(of: "<|", with: "‹|")
            .replacingOccurrences(of: "|>", with: "|›")
            .replacing(#/<(\/?(?:s>|bos>|eos>|pad>|think>|tool_response>|tool_call>|tool_sep>|tool_def_sep>|function|param))/#) {
                "‹" + $0.1
            }
    }

    static func external(_ text: String) -> String {
        escapingControls(text).replacingOccurrences(of: "<<<", with: "‹‹‹").replacingOccurrences(of: ">>>", with: "›››")
    }

    /// Historical calls are rendered from their structured values. Changing
    /// only the JSON display string would still leave a live control token.
    static func replay(_ call: ToolCall) -> ToolCall {
        var call = call
        let escaped = replay(call.arguments)
        if escaped != call.arguments {
            call.arguments = escaped
            call.argumentsJSON = escaped.canonicalText
        }
        return call
    }

    private static func replay(_ value: ToolJSON) -> ToolJSON {
        switch value {
        case .array(let elements): .array(elements.map(replay))
        case .object(let fields): .object(fields.mapValues(replay))
        case .string(let text): .string(escapingControls(text))
        default: value
        }
    }
}
