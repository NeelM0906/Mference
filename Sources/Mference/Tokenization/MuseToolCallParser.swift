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

    /// Assistant destinations reserved by Muse's message header protocol.
    /// `self` routes to private reasoning and `user` / `commentary` route to
    /// visible assistant text, so an offered tool or historical call with one
    /// of these names collides with assistant destinations and could leak raw
    /// ATEM markup. Literal `tool` is not reserved: Muse's protocol already
    /// treats `to=tool` as a tool-call destination.
    public static let reservedToolNames: Set<String> = ["self", "user", "commentary"]

    /// Returns the reserved Muse assistant destination (`self`, `user`, or
    /// `commentary`) that `name` collides with, or nil.
    public static func reservedToolName(for name: String) -> String? {
        var scalars = name.unicodeScalars[...]
        while let first = scalars.first, first.properties.isWhitespace { scalars = scalars.dropFirst() }
        while let last = scalars.last, last.properties.isWhitespace { scalars = scalars.dropLast() }
        let candidate = String(scalars)
        return reservedToolNames.contains(candidate) ? candidate : nil
    }

    static func isToolName(_ name: String) -> Bool {
        !Self.reservedToolNames.contains(name)
            && (1...64).contains(name.utf8.count)
            && name.utf8.allSatisfy { byte in
                (UInt8(ascii: "A")...UInt8(ascii: "Z")).contains(byte)
                    || (UInt8(ascii: "a")...UInt8(ascii: "z")).contains(byte)
                    || (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(byte)
                    || byte == UInt8(ascii: "_") || byte == UInt8(ascii: ".") || byte == UInt8(ascii: "-")
            }
    }

    /// `raw` as its schema types it. Text can read as any other type (`123`,
    /// `true`, `null`), so a parameter that may be a string stays one unless
    /// the schema also allows what the text reads as and `raw` is an unpadded
    /// exact JSON value. Without a declared type the value is inferred, as
    /// `QwenToolCallParser` does. Any decoded JSON object or array refuses
    /// duplicate keys at every nesting level.
    static func typed(_ raw: String, schema: JSONValue?) throws -> JSONValue {
        let types = declaredTypes(schema)
        guard types != ["string"] else { return .string(raw) }
        let mayBeString = types.contains("string")
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if mayBeString {
            guard trimmed == raw else { return .string(raw) }
            if raw.utf8.first == UInt8(ascii: "{"), !types.contains("object") { return .string(raw) }
            if raw.utf8.first == UInt8(ascii: "["), !types.contains("array") { return .string(raw) }
        }
        let json = QwenToolCallParser()
        if !mayBeString, types.contains("boolean"), let flag = json.booleanLiteral(raw) {
            return .bool(flag)
        }
        let value = try json.parsedValue(raw)
        if mayBeString, !allows(value, types) { return .string(raw) }
        switch value {
        case .object, .array: try rejectDuplicateKeys(in: trimmed)
        default: break
        }
        return value
    }

    /// Foundation's JSON decoding lets a later key replace an earlier one.
    /// Walks a valid JSON object or array iteratively so duplicate keys
    /// (including escaped spellings of the same name and objects inside arrays)
    /// are refused at every nesting level.
    private static func rejectDuplicateKeys(in json: String) throws {
        struct Frame {
            var keys: Set<String>?
            var expectingKey: Bool
        }
        let bytes = Array(json.utf8)
        let decoder = JSONDecoder()
        var stack: [Frame] = []
        var i = 0
        while i < bytes.count {
            switch bytes[i] {
            case 0x20, 0x09, 0x0A, 0x0D:
                i += 1
            case UInt8(ascii: "{"):
                stack.append(Frame(keys: Set<String>(), expectingKey: true))
                i += 1
            case UInt8(ascii: "["):
                stack.append(Frame(keys: nil, expectingKey: false))
                i += 1
            case UInt8(ascii: "}"):
                guard stack.popLast()?.keys != nil else { throw ToolCallParserError.malformed }
                i += 1
            case UInt8(ascii: "]"):
                guard let frame = stack.popLast(), frame.keys == nil else {
                    throw ToolCallParserError.malformed
                }
                i += 1
            case UInt8(ascii: ","):
                if !stack.isEmpty, stack[stack.count - 1].keys != nil {
                    stack[stack.count - 1].expectingKey = true
                }
                i += 1
            case UInt8(ascii: "\""):
                let start = i
                i += 1
                var hasEscape = false
                var closed = false
                while i < bytes.count {
                    if bytes[i] == UInt8(ascii: "\\") {
                        hasEscape = true
                        i += 2
                        continue
                    }
                    if bytes[i] == UInt8(ascii: "\"") {
                        i += 1
                        closed = true
                        break
                    }
                    i += 1
                }
                guard closed else { throw ToolCallParserError.malformed }
                if !stack.isEmpty, stack[stack.count - 1].expectingKey {
                    let key: String
                    if hasEscape {
                        guard let decoded = try? decoder.decode(
                            String.self, from: Data(bytes[start..<i])) else {
                            throw ToolCallParserError.malformed
                        }
                        key = decoded
                    } else {
                        key = String(decoding: bytes[(start + 1)..<(i - 1)], as: UTF8.self)
                    }
                    guard stack[stack.count - 1].keys != nil,
                          stack[stack.count - 1].keys!.insert(key).inserted else {
                        throw ToolCallParserError.malformed
                    }
                    stack[stack.count - 1].expectingKey = false
                }
            default:
                i += 1
            }
        }
        guard stack.isEmpty else { throw ToolCallParserError.malformed }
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

        private static let entityAmp = Array("&amp;".utf8)
        private static let entityQuot = Array("&quot;".utf8)
        private static let entityApos = Array("&#39;".utf8)
        private static let entityLt = Array("&lt;".utf8)
        private static let entityGt = Array("&gt;".utf8)

        /// A name up to its closing quote, with the template's entities undone
        /// in a single byte-exact pass so combining or joining marks next to
        /// `&` or `;` cannot hide an entity and double-escaped spellings like
        /// `&amp;quot;` decode once to `&quot;`.
        mutating func attribute() -> String? {
            guard let raw = text(until: "\">") else { return nil }
            let bytes = Array(raw.utf8)
            guard !bytes.contains(where: {
                $0 == UInt8(ascii: "\"") || $0 == UInt8(ascii: "<") || $0 == UInt8(ascii: ">")
                    || $0 == UInt8(ascii: "\n") || $0 == UInt8(ascii: "\r")
            }) else { return nil }
            let amp = UInt8(ascii: "&")
            guard bytes.contains(amp) else { return raw }
            var decoded: [UInt8] = []
            decoded.reserveCapacity(bytes.count)
            var index = 0
            while index < bytes.count {
                if bytes[index] == amp {
                    let tail = bytes[index...]
                    if tail.starts(with: Self.entityAmp) {
                        decoded.append(amp)
                        index += Self.entityAmp.count
                        continue
                    } else if tail.starts(with: Self.entityQuot) {
                        decoded.append(UInt8(ascii: "\""))
                        index += Self.entityQuot.count
                        continue
                    } else if tail.starts(with: Self.entityApos) {
                        decoded.append(UInt8(ascii: "'"))
                        index += Self.entityApos.count
                        continue
                    } else if tail.starts(with: Self.entityLt) {
                        decoded.append(UInt8(ascii: "<"))
                        index += Self.entityLt.count
                        continue
                    } else if tail.starts(with: Self.entityGt) {
                        decoded.append(UInt8(ascii: ">"))
                        index += Self.entityGt.count
                        continue
                    }
                }
                decoded.append(bytes[index])
                index += 1
            }
            return String(decoding: decoded, as: UTF8.self)
        }
    }
}
