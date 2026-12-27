import Foundation

/// Parses the MiniCPM XML tool-call body — the text BETWEEN the `<function`
/// and `</function>` special tokens:
///
///     ` name="NAME"><param name="KEY">VALUE</param>…`
///
/// A VALUE is either a CDATA block (`<![CDATA[…]]>`, always a string) or
/// bare text. Bare text that parses as a JSON number / `true` / `false` /
/// `null` / object / array — or Python's `True` / `False` / `None`, which is
/// what the template prints for those types — becomes typed; anything else
/// stays a string.
public struct MiniCPMToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024

    public init() {}

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      id: String) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        var body = Substring(text)
        trimOuterWhitespace(&body)

        guard body.hasPrefix("name=\"") else { throw ToolCallParserError.malformed }
        body.removeFirst("name=\"".count)
        guard let nameEnd = body.firstIndex(of: "\"") else { throw ToolCallParserError.malformed }
        let name = String(body[..<nameEnd])
        body = body[body.index(after: nameEnd)...]
        guard body.first == ">" else { throw ToolCallParserError.malformed }
        body.removeFirst()
        guard name.range(of: #"^[A-Za-z0-9_.\-]{1,64}$"#, options: .regularExpression) != nil else {
            throw ToolCallParserError.malformed
        }
        guard allowedTools.contains(name) else { throw ToolCallParserError.unknownTool(name) }

        var arguments: [String: JSONValue] = [:]
        while true {
            trimOuterWhitespace(&body)
            if body.isEmpty { break }
            guard body.hasPrefix("<param name=\"") else { throw ToolCallParserError.malformed }
            body.removeFirst("<param name=\"".count)
            guard let keyEnd = body.firstIndex(of: "\"") else { throw ToolCallParserError.malformed }
            let key = String(body[..<keyEnd])
            body = body[body.index(after: keyEnd)...]
            guard body.first == ">" else { throw ToolCallParserError.malformed }
            body.removeFirst()
            guard !key.isEmpty, arguments[key] == nil else { throw ToolCallParserError.malformed }
            let value: JSONValue
            if body.hasPrefix("<![CDATA[") {
                body.removeFirst("<![CDATA[".count)
                guard let end = body.range(of: "]]>") else { throw ToolCallParserError.malformed }
                value = .string(String(body[..<end.lowerBound]))
                body = body[end.upperBound...]
                guard body.hasPrefix("</param>") else { throw ToolCallParserError.malformed }
            } else {
                guard let end = body.range(of: "</param>") else { throw ToolCallParserError.malformed }
                value = Self.typedValue(String(body[..<end.lowerBound]))
                body = body[end.lowerBound...]
            }
            body.removeFirst("</param>".count)
            arguments[key] = value
        }
        let argumentsValue = JSONValue.object(arguments)
        return ParsedToolCall(id: id,
                              name: name,
                              arguments: argumentsValue,
                              argumentsJSON: try argumentsValue.encoded())
    }

    static func typedValue(_ raw: String) -> JSONValue {
        switch raw {
        case "True": return .bool(true)
        case "False": return .bool(false)
        case "None": return .null
        default: break
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let first = trimmed.first,
           first == "{" || first == "[" || first == "-" || first.isNumber
            || trimmed == "true" || trimmed == "false" || trimmed == "null",
           let decoded = try? JSONDecoder().decode(JSONValue.self, from: Data(trimmed.utf8)) {
            return decoded
        }
        return .string(raw)
    }

    private func trimOuterWhitespace(_ body: inout Substring) {
        while let first = body.first, first.isWhitespace { body.removeFirst() }
        while let last = body.last, last.isWhitespace { body.removeLast() }
    }
}
