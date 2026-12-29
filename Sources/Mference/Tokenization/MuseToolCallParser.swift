import Foundation

/// Parses the body of a Muse Glimmer tool message, which is one ATEM call:
///
///     <atem:function_calls>
///     <atem:invoke name="NAME">
///     <atem:parameter name="KEY">VALUE</atem:parameter>
///     …
///     </atem:invoke>
///     </atem:function_calls>
///
/// The chat template writes a name with `&`, quotes and angle brackets as
/// entities, and a VALUE as it is: a string untrimmed and unquoted, a list or
/// an object as JSON. A VALUE cannot escape its own closing tag, so text left
/// over after one is refused, never dropped: a shortened path or message
/// would still look like a complete call. For the same reason a second call
/// in the message, which the template rules out, is refused too.
public struct MuseToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024

    public init() {}

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      id: String,
                      toolSchemas: [String: JSONValue] = [:]) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        var body = Body(text)
        guard body.take("<atem:function_calls>"),
              body.take("<atem:invoke name=\""),
              let name = body.attribute(), Self.isToolName(name) else {
            throw ToolCallParserError.malformed
        }
        guard allowedTools.contains(name) else { throw ToolCallParserError.unknownTool(name) }

        let properties = toolSchemas[name]?.objectValue?["properties"]?.objectValue ?? [:]
        var arguments: [String: JSONValue] = [:]
        while body.take("<atem:parameter name=\"") {
            // A later value must never replace an earlier recipient, time or amount.
            guard let key = body.attribute(), !key.isEmpty, arguments[key] == nil,
                  let value = body.text(until: "</atem:parameter>") else {
                throw ToolCallParserError.malformed
            }
            arguments[key] = try Self.typed(value, schema: properties[key])
        }
        guard body.take("</atem:invoke>"), body.take("</atem:function_calls>"), body.isAtEnd else {
            throw ToolCallParserError.malformed
        }
        let argumentsValue = JSONValue.object(arguments)
        return ParsedToolCall(id: id,
                              name: name,
                              arguments: argumentsValue,
                              argumentsJSON: try argumentsValue.encoded())
    }

    static func isToolName(_ name: String) -> Bool {
        name.range(of: #"^[A-Za-z0-9_.\-]{1,64}$"#, options: .regularExpression) != nil
    }

    /// `raw` as its schema types it. Text can read as any other type (`123`,
    /// `true`, `null`), so a parameter that may be a string stays one unless
    /// the schema also allows what the text reads as. Without a declared type
    /// the value is inferred, as `QwenToolCallParser` does.
    static func typed(_ raw: String, schema: JSONValue?) throws -> JSONValue {
        let types = declaredTypes(schema)
        guard types != ["string"] else { return .string(raw) }
        let json = QwenToolCallParser()
        if types.contains("boolean"), let flag = json.booleanLiteral(raw) { return .bool(flag) }
        let value = try json.parsedValue(raw)
        return types.contains("string") && !allows(value, types) ? .string(raw) : value
    }

    /// The JSON types `schema` names in `type` (one or a list) and in its
    /// `anyOf` and `oneOf` branches.
    private static func declaredTypes(_ schema: JSONValue?) -> Set<String> {
        guard let schema = schema?.objectValue else { return [] }
        var types: Set<String> = []
        switch schema["type"] {
        case .string(let name)?: types.insert(name)
        case .array(let names)?:
            for case .string(let name) in names { types.insert(name) }
        default: break
        }
        for key in ["anyOf", "oneOf"] {
            guard case .array(let branches)? = schema[key] else { continue }
            for branch in branches { types.formUnion(declaredTypes(branch)) }
        }
        return types
    }

    private static func allows(_ value: JSONValue, _ types: Set<String>) -> Bool {
        switch value {
        case .null: types.contains("null")
        case .bool: types.contains("boolean")
        case .integer, .unsignedInteger: types.contains("integer") || types.contains("number")
        case .decimal, .number: types.contains("number")
        case .array: types.contains("array")
        case .object: types.contains("object")
        case .string: true
        }
    }

    /// What is left of the message, read as bytes: a VALUE that begins or ends
    /// with a joining mark makes one `Character` with the tag beside it, and a
    /// search by character would run on into the next parameter.
    private struct Body {
        private var rest: ArraySlice<UInt8>

        init(_ text: String) { rest = ArraySlice(text.utf8) }

        private static func isWhitespace(_ byte: UInt8) -> Bool {
            byte == 0x20 || (0x09...0x0D).contains(byte)
        }

        var isAtEnd: Bool { rest.allSatisfy(Self.isWhitespace) }

        /// Passes `tag`, and whitespace before it, if it comes next.
        mutating func take(_ tag: String) -> Bool {
            let next = rest.drop(while: Self.isWhitespace)
            guard next.starts(with: tag.utf8) else { return false }
            rest = next.dropFirst(tag.utf8.count)
            return true
        }

        /// The text before `end`, which is passed too; nil when it never comes.
        mutating func text(until end: String) -> String? {
            let end = Array(end.utf8)
            guard let index = rest.indices.first(where: {
                rest[$0] == end[0] && rest[$0...].starts(with: end)
            }) else { return nil }
            let text = String(decoding: rest[..<index], as: UTF8.self)
            rest = rest[(index + end.count)...]
            return text
        }

        /// A name up to its closing quote, with the template's entities undone.
        /// `&amp;` goes last, so a name that spells an entity comes back whole.
        mutating func attribute() -> String? {
            guard let raw = text(until: "\">"),
                  !raw.utf8.contains(where: { "\"<>\n\r".utf8.contains($0) }) else { return nil }
            return [("&quot;", "\""), ("&#39;", "'"), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")]
                .reduce(raw) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
        }
    }
}
