import Foundation

/// llama.cpp recognizes control tokens in the fully rendered prompt. Keep
/// literal examples in third-party data from becoming turns or tool calls.
/// The original document, citation, saved arguments and draft stay intact.
///
/// Everything here compares bytes, as the engine does. An accent or a joining
/// sign beside "<" makes one `Character` with it, and a search by character
/// passes over a control token the engine still finds.
enum ToolEvidenceText {
    /// What follows "<", or "</", in a control token without bars, and in the
    /// plain-text markup Muse's template puts around calls and tool results.
    private static let names = ["s>", "bos>", "eos>", "pad>", "unk>", "think>", "tools>", "arguments>",
                                "tool_response>", "tool_call>", "tool_sep>", "tool_def_sep>", "function", "param",
                                "unused_token_", "tts_", "ifm|", "atem:", "tool_output"].map { Array($0.utf8) }

    static func escapingControls(_ text: String) -> String {
        let less = UInt8(ascii: "<"), greater = UInt8(ascii: ">"), bar = UInt8(ascii: "|")
        guard text.utf8.contains(less) else { return text }
        let bytes = Array(text.utf8)
        var escaped: [UInt8] = []
        escaped.reserveCapacity(bytes.count + 64)
        for (index, byte) in bytes.enumerated() {
            let rest = bytes[(index + 1)...]
            if byte == less, rest.first == bar || startsName(rest) {
                escaped += "‹".utf8
            } else if byte == greater, index > 0, bytes[index - 1] == bar {
                escaped += "›".utf8
            } else {
                escaped.append(byte)
            }
        }
        return String(decoding: escaped, as: UTF8.self)
    }

    private static func startsName(_ rest: ArraySlice<UInt8>) -> Bool {
        let name = rest.first == UInt8(ascii: "/") ? rest.dropFirst() : rest
        return names.contains { name.starts(with: $0) }
    }

    static func external(_ text: String) -> String {
        replacing(">>>", with: "›››", in: replacing("<<<", with: "‹‹‹", in: escapingControls(text)))
    }

    /// `replacingOccurrences(of:with:)`, byte for byte.
    static func replacing(_ target: String, with replacement: String, in text: String) -> String {
        guard let first = target.utf8.first, text.utf8.contains(first) else { return text }
        let target = Array(target.utf8), bytes = Array(text.utf8)
        var result: [UInt8] = []
        result.reserveCapacity(bytes.count)
        var index = 0
        while index < bytes.count {
            if bytes[index] == first, bytes[index...].starts(with: target) {
                result += replacement.utf8
                index += target.count
            } else {
                result.append(bytes[index])
                index += 1
            }
        }
        return String(decoding: result, as: UTF8.self)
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
