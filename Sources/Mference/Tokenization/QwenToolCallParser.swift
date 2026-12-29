import Foundation

/// Parses the Qwen ChatML tool-call body — the text BETWEEN the `<tool_call>`
/// and `</tool_call>` special tokens:
///
///     \n<function=NAME>\n
///     <parameter=KEY>\nVALUE\n</parameter>\n
///     ...
///     </function>\n
///
/// Each VALUE is everything between the newline following the parameter open
/// tag and the newline before `</parameter>`; multi-line values are allowed.
/// Values that parse as structural JSON (object / array / number / bool /
/// null) become typed `JSONValue`s; everything else is kept as a raw string,
/// unless the tool schema explicitly declares a string. Qwen serializes
/// strings unquoted, so `123`, `true`, and JSON text can all be string payloads.
/// Without an unambiguous string declaration, retain the legacy JSON inference;
/// a declared boolean also accepts case-insensitive true/false spellings seen
/// in Qwen XML output. No arbitrary value is coerced to false. This parser is
/// not a general JSON Schema validator.
public struct QwenToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024

    public init() {}

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      id: String) throws -> ParsedToolCall {
        try parse(text, allowedTools: allowedTools, id: id, toolSchemas: [:])
    }

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      id: String,
                      toolSchemas: [String: JSONValue]) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        var body = Substring(text)
        trimOuterWhitespace(&body)

        let name = try functionName(&body)
        guard isValidFunctionName(name) else {
            throw ToolCallParserError.malformed
        }
        guard allowedTools.contains(name) else {
            throw ToolCallParserError.unknownTool(name)
        }

        var pairs: [(String, String)] = []
        while !body.hasPrefix("</function>") {
            pairs.append(try parameter(&body))
        }
        body.removeFirst("</function>".count)
        trimOuterWhitespace(&body)
        guard body.isEmpty else { throw ToolCallParserError.malformed }

        return try buildCall(name: name, parameters: pairs,
                             allowedTools: allowedTools, id: id, toolSchemas: toolSchemas)
    }

    public func parseK2Horizon(_ text: String,
                               allowedTools: Set<String>,
                               id: String,
                               toolSchemas: [String: JSONValue] = [:]) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let keyOpen = "<ifm|arg_key>"
        let keyClose = "</ifm|arg_key>"
        let valOpen = "<ifm|arg_value>"
        let valClose = "</ifm|arg_value>"
        let nameEnd = trimmed.range(of: keyOpen)?.lowerBound ?? trimmed.endIndex
        let name = trimmed[..<nameEnd].trimmingCharacters(in: .whitespacesAndNewlines)
        guard isValidFunctionName(name) else {
            throw ToolCallParserError.malformed
        }
        guard allowedTools.contains(name) else {
            throw ToolCallParserError.unknownTool(name)
        }
        var pairs: [(String, String)] = []
        var cursor = nameEnd
        while let ko = trimmed.range(of: keyOpen, range: cursor..<trimmed.endIndex) {
            guard trimmed[cursor..<ko.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  let kc = trimmed.range(of: keyClose, range: ko.upperBound..<trimmed.endIndex),
                  let vo = trimmed.range(of: valOpen, range: kc.upperBound..<trimmed.endIndex),
                  trimmed[kc.upperBound..<vo.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  let vc = trimmed.range(of: valClose, range: vo.upperBound..<trimmed.endIndex) else {
                throw ToolCallParserError.malformed
            }
            let key = trimmed[ko.upperBound..<kc.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty, !key.contains("\n"), !key.contains("<") else {
                throw ToolCallParserError.malformed
            }
            let raw = String(trimmed[vo.upperBound..<vc.lowerBound])
            pairs.append((key, raw))
            cursor = vc.upperBound
        }
        guard trimmed[cursor..<trimmed.endIndex].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ToolCallParserError.malformed
        }
        return try buildCall(name: name, parameters: pairs,
                             allowedTools: allowedTools, id: id, toolSchemas: toolSchemas)
    }

    private func buildCall(name: String,
                           parameters: [(String, String)],
                           allowedTools: Set<String>,
                           id: String,
                           toolSchemas: [String: JSONValue]) throws -> ParsedToolCall {
        var arguments: [String: JSONValue] = [:]
        let properties = toolSchemas[name]?.objectValue?["properties"]?.objectValue ?? [:]
        for (key, raw) in parameters {
            let declaredType = properties[key]?.objectValue?["type"]
            if declaredType == .string("string") {
                arguments[key] = .string(raw)
            } else if declaredType == .string("boolean"),
                      let value = booleanLiteral(raw) {
                arguments[key] = .bool(value)
            } else {
                arguments[key] = try parsedValue(raw)
            }
        }
        let argumentsValue = JSONValue.object(arguments)
        return ParsedToolCall(id: id,
                              name: name,
                              arguments: argumentsValue,
                              argumentsJSON: try argumentsValue.encoded())
    }

    private func trimOuterWhitespace(_ body: inout Substring) {
        while let first = body.first, first.isWhitespace { body.removeFirst() }
        while let last = body.last, last.isWhitespace { body.removeLast() }
    }

    private func functionName(_ body: inout Substring) throws -> String {
        guard body.hasPrefix("<function=") else {
            throw ToolCallParserError.malformed
        }
        body.removeFirst("<function=".count)
        guard let close = body.firstIndex(of: ">") else {
            throw ToolCallParserError.malformed
        }
        let name = String(body[..<close])
        body = body[body.index(after: close)...]
        guard body.first == "\n" else { throw ToolCallParserError.malformed }
        body.removeFirst()
        return name
    }

    private func parameter(_ body: inout Substring) throws -> (String, String) {
        guard body.hasPrefix("<parameter=") else {
            throw ToolCallParserError.malformed
        }
        body.removeFirst("<parameter=".count)
        guard let close = body.firstIndex(of: ">") else {
            throw ToolCallParserError.malformed
        }
        let key = String(body[..<close])
        guard !key.isEmpty, !key.contains("\n"), !key.contains("<") else {
            throw ToolCallParserError.malformed
        }
        body = body[body.index(after: close)...]
        guard body.first == "\n" else { throw ToolCallParserError.malformed }
        body.removeFirst()
        // VALUE runs to the newline before `</parameter>`; the newline that
        // opened it may double as that closer for an empty value.
        guard let closeRange = body.range(of: "\n</parameter>\n")
                ?? emptyValueCloseRange(body) else {
            throw ToolCallParserError.malformed
        }
        let value = String(body[..<closeRange.lowerBound])
        body = body[closeRange.upperBound...]
        return (key, value)
    }

    /// Handles `<parameter=k>\n</parameter>\n` where the single newline both
    /// opens the value and precedes the close tag (empty value, no blank line).
    private func emptyValueCloseRange(_ body: Substring) -> Range<Substring.Index>? {
        guard body.hasPrefix("</parameter>\n") else { return nil }
        return body.startIndex..<body.index(body.startIndex,
                                            offsetBy: "</parameter>\n".count)
    }

    private func isValidFunctionName(_ name: String) -> Bool {
        name.range(of: "^[A-Za-z0-9_-]{1,64}$", options: .regularExpression) != nil
    }

    private func booleanLiteral(_ raw: String) -> Bool? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "true": return true
        case "false": return false
        default: return nil
        }
    }

    private func parsedValue(_ raw: String) throws -> JSONValue {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let first = trimmed.first,
              "{[-0123456789tfn".contains(first) else {
            return .string(raw)
        }
        // The decode below bounds depth via `JSONValue.init(from:)`, but a
        // failed decode falls back to `.string`, which would smuggle an
        // over-deep value through as raw text instead of rejecting the call
        // the way the Gemma parser does. Bound it explicitly first — but only
        // for values that really are structural JSON: unquoted string
        // arguments may legitimately start with a bracket and nest deeply
        // (code, minified JSON as string content), and those keep the
        // raw-string fallback. `JSONSerialization` settles which case this is
        // without hazard: its scanner caps nesting at 512, and it never
        // builds a `JSONValue` tree.
        if "{[".contains(first), nestsBeyondLimit(trimmed) {
            if (try? JSONSerialization.jsonObject(with: Data(trimmed.utf8))) != nil {
                throw ToolCallParserError.malformed
            }
            return .string(raw)
        }
        guard let value = try? JSONDecoder().decode(JSONValue.self,
                                                    from: Data(trimmed.utf8)) else {
            return .string(raw)
        }
        // Quoted strings stay raw text: the template writes string arguments
        // unquoted, so literal quotes belong to the argument itself.
        if case .string = value { return .string(raw) }
        return value
    }

    /// Iteratively counts container nesting, ignoring brackets inside string
    /// literals, so no input can drive recursion — this scan is the depth
    /// guard for the recursive walks downstream of the parse (`JSONValue`
    /// itself, `jinjaSendableValue`), matching `JSONValue.maximumDepth` on
    /// the `Codable` boundary and the Gemma parser's descent guard.
    private func nestsBeyondLimit(_ text: String) -> Bool {
        var depth = 0
        var isInString = false
        var isEscaped = false
        for character in text {
            if isInString {
                if isEscaped {
                    isEscaped = false
                } else if character == "\\" {
                    isEscaped = true
                } else if character == "\"" {
                    isInString = false
                }
                continue
            }
            switch character {
            case "\"": isInString = true
            case "{", "[":
                depth += 1
                if depth > JSONValue.maximumDepth { return true }
            case "}", "]": depth -= 1
            default: break
            }
        }
        return false
    }
}
