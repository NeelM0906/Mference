import CryptoKit
import Foundation

/// A tool as a connection's server describes it. Every word is the server's:
/// the person reads it as it is, the model only what `definition` makes of it.
public struct ConnectionTool: Sendable, Hashable, Codable {
    /// The server's own name, which it is called by.
    public let name: String
    public let title: String
    /// Its start: the model reads less, and it is kept on this Mac.
    public let description: String
    /// What it accepts, as the server sent it; null when that is too long or
    /// too nested to keep.
    public let schema: ToolJSON
    /// A hint can restrict what the person may allow. It never grants permission.
    public let isMarkedReadOnly: Bool
    public let isMarkedDestructive: Bool

    /// Only an explicitly read-only tool can be allowed without asking each time.
    public var mayAllow: Bool { isMarkedReadOnly && !isMarkedDestructive }

    /// `otherHints`: labels Mference does nothing with. A change of one is a
    /// change of the tool all the same.
    public init(name: String, title: String?, description: String?, schema: ToolJSON, isMarkedReadOnly: Bool = false,
                isMarkedDestructive: Bool = false, otherHints: [String: Bool] = [:]) {
        self.name = name
        let shown = ToolPresentation.line(title ?? "", limit: 80)
        self.title = shown.isEmpty ? ToolPresentation.line(name, limit: 80) : shown
        self.description = String(String.UnicodeScalarView((description ?? "").unicodeScalars.prefix(2_000)))
        self.schema = Self.isShallow(schema, levels: 40) && schema.canonicalText.utf8.count <= 20_000 ? schema : .null
        self.isMarkedReadOnly = isMarkedReadOnly
        self.isMarkedDestructive = isMarkedDestructive
        // Of everything the server sent, also what is not kept.
        let all = ToolJSON.object(["name": .string(name), "title": .string(title ?? ""),
                                   "description": .string(description ?? ""), "schema": schema,
                                   "readOnly": .bool(isMarkedReadOnly), "destructive": .bool(isMarkedDestructive),
                                   "hints": .object(otherHints.mapValues(ToolJSON.bool))])
        fingerprint = SHA256.hash(data: Data(all.canonicalText.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    private static func isShallow(_ value: ToolJSON, levels: Int) -> Bool {
        guard levels > 0 else { return false }
        return switch value {
        case .array(let items): items.allSatisfy { isShallow($0, levels: levels - 1) }
        case .object(let fields): fields.values.allSatisfy { isShallow($0, levels: levels - 1) }
        default: true
        }
    }

    /// Changes when the server changes anything about the tool.
    public let fingerprint: String

    /// The name in a chat: the connection's, then the tool's. Letters, digits
    /// and "_" only: the models' parsers read no other sign in a name.
    static func chatName(connection: String, tool: String) -> String {
        connection + "_" + identifier(tool)
    }

    static func identifier(_ text: String) -> String {
        String(text.unicodeScalars.map { scalar in
            scalar.isASCII && (scalar.properties.isAlphabetic || scalar.properties.numericType != nil)
                ? Character(scalar) : "_"
        })
    }

    /// Why Mference cannot offer the tool; nil when it can.
    public var problem: String? {
        guard !name.isEmpty, name.utf8.count <= 64, name.utf8.allSatisfy({ (0x21...0x7E).contains($0) }) else {
            return "Not supported yet: Mference can't use its name"
        }
        return ConnectionSchema.checked(schema) == nil ? "Not supported yet: Mference can't check what it accepts" : nil
    }

    /// The service's description as the model reads it: cleaned and cut.
    public var words: String { ConnectionSchema.plain(description, limit: 500) }

    /// A line for each thing it accepts, for the person: "title: text, needed".
    public var accepts: [String] {
        guard case .object(let fields)? = ConnectionSchema.checked(schema), case .object(let properties)? = fields["properties"]
        else { return [] }
        var needed: Set<String> = []
        if case .array(let names)? = fields["required"] {
            needed = Set(names.compactMap { if case .string(let name) = $0 { name } else { nil } })
        }
        return properties.keys.sorted().map { name in
            let words = properties[name]?[string: "description"].map { ". " + $0 } ?? ""
            return "\(name): \(ConnectionSchema.kind(properties[name] ?? .null))\(needed.contains(name) ? ", needed" : "")\(words)"
        }
    }

    /// What the model reads; nil when the tool has a problem.
    func definition(chatName: String, connection: String) -> ToolDefinition? {
        // The model parser reads the full name, including the service prefix.
        // Check here too for approvals stored by earlier versions.
        guard chatName.utf8.count <= 64, problem == nil, let parameters = ConnectionSchema.checked(schema) else { return nil }
        return ToolDefinition(name: chatName, description: "From \(connection), an outside service: "
            + (words.isEmpty ? ConnectionSchema.plain(title, limit: 80) : words), parameters: parameters)
    }
}

/// The part of JSON Schema that `ToolArguments` can check, so that what the
/// person approves is what the tool accepts. A schema with anything else that
/// decides what is valid is refused, not simplified. The exception is a limit
/// on a value (`pattern`, `format`, `multipleOf` and such): it is left out here
/// and the server checks it, so a call can at most be turned down there.
enum ConnectionSchema {
    private static let depthLimit = 5
    private static let propertyLimit = 60

    /// The schema for the model and for `ToolArguments`: known keywords only,
    /// words cut and cleaned. Nil when it cannot be checked.
    static func checked(_ schema: ToolJSON) -> ToolJSON? {
        guard case .object(var fields) = schema else { return nil }
        if fields["type"] == nil { fields["type"] = .string("object") }
        guard fields["type"] == .string("object") else { return nil }
        var room = propertyLimit
        return value(.object(fields), depth: 0, room: &room)
    }

    /// Decides what is valid and cannot be checked here.
    private static let unchecked: Set<String> = [
        "$ref", "$dynamicRef", "allOf", "oneOf", "not", "if", "then", "else", "const", "patternProperties",
        "propertyNames", "dependentSchemas", "dependentRequired", "dependencies", "prefixItems", "contains",
        "unevaluatedProperties", "unevaluatedItems",
    ]
    private static let types: Set<String> = ["string", "integer", "number", "boolean", "array", "object", "null"]

    private static func value(_ schema: ToolJSON, depth: Int, room: inout Int) -> ToolJSON? {
        // `true` and `{}` accept anything, which nobody could check.
        guard depth <= depthLimit, case .object(let given) = schema, let fields = withoutNullChoice(given),
              unchecked.isDisjoint(with: fields.keys) else { return nil }
        var result: [String: ToolJSON] = [:]
        switch fields["type"] {
        case .string(let type)? where types.contains(type): result["type"] = .string(type)
        case .array(let list)?:
            let named = list.compactMap { if case .string(let type) = $0, types.contains(type) { type } else { nil } }
            guard !named.isEmpty, named.count == list.count else { return nil }
            result["type"] = .array(named.map(ToolJSON.string))
        case nil where fields["enum"] != nil: break
        default: return nil
        }
        if case .string(let text)? = fields["description"] ?? fields["title"] {
            let words = plain(text, limit: 200)
            if !words.isEmpty { result["description"] = .string(words) }
        }
        if let choices = fields["enum"] {
            guard case .array(let list) = choices, !list.isEmpty, list.count <= 50, list.allSatisfy(isPlainChoice)
            else { return nil }
            result["enum"] = choices
        }
        // The server checks these itself; the model is told.
        for key in ["minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"] {
            switch fields[key] {
            case .integer?, .number?: result[key] = fields[key]
            default: break
            }
        }
        let allowed = typeNames(result)
        if allowed.contains("array") {
            guard let items = fields["items"], let item = value(items, depth: depth + 1, room: &room) else { return nil }
            result["items"] = item
        }
        if allowed.contains("object") {
            var properties: [String: ToolJSON] = [:]
            if let given = fields["properties"] {
                guard case .object(let given) = given else { return nil }
                room -= given.count
                guard room >= 0 else { return nil }
                for (key, property) in given {
                    guard isName(key), let property = value(property, depth: depth + 1, room: &room) else { return nil }
                    properties[key] = property
                }
            }
            // Only what the person can see on the card may be sent. Fields
            // the server would take but does not name stay out.
            result["properties"] = .object(properties)
            result["additionalProperties"] = .bool(false)
            if let required = fields["required"] {
                guard case .array(let names) = required, names.allSatisfy({ name in
                    if case .string(let name) = name { properties[name] != nil } else { false }
                }) else { return nil }
                result["required"] = required
            }
        }
        return .object(result)
    }

    /// `anyOf: [X, null]`, how many servers write an optional value, is X
    /// that can be null. Any other choice cannot be checked.
    private static func withoutNullChoice(_ fields: [String: ToolJSON]) -> [String: ToolJSON]? {
        guard let choices = fields["anyOf"] else { return fields }
        guard case .array(let list) = choices, list.count == 2,
              let null = list.firstIndex(of: .object(["type": .string("null")])),
              case .object(var other) = list[1 - null], case .string(let type)? = other["type"],
              other["enum"] == nil else { return nil }
        other["type"] = .array([.string(type), .string("null")])
        for (key, value) in fields where key != "anyOf" && key != "default" { other[key] = value }
        return other
    }

    private static func typeNames(_ fields: [String: ToolJSON]) -> Set<String> {
        switch fields["type"] {
        case .string(let type)?: [type]
        case .array(let list)?: Set(list.compactMap { if case .string(let type) = $0 { type } else { nil } })
        default: []
        }
    }

    /// The kind of value a checked schema takes, for the person.
    static func kind(_ schema: ToolJSON) -> String {
        guard case .object(let fields) = schema else { return "anything" }
        if case .array(let choices)? = fields["enum"] {
            return "one of " + choices.map { if case .string(let text) = $0 { text } else { $0.canonicalText } }
                .joined(separator: ", ")
        }
        return typeNames(fields).sorted().compactMap { type in
            switch type {
            case "string": "text"
            case "integer", "number": "a number"
            case "boolean": "yes or no"
            case "array": "a list of " + kind(fields["items"] ?? .null)
            case "object": "several fields"
            default: nil
            }
        }.joined(separator: " or ")
    }

    /// Goes back to the server as it is, so it is refused rather than cleaned.
    private static func isPlainChoice(_ choice: ToolJSON) -> Bool {
        switch choice {
        case .string(let text): text.unicodeScalars.count <= 100 && isClean(text)
        case .integer, .number, .bool, .null: true
        case .array, .object: false
        }
    }

    private static func isName(_ key: String) -> Bool {
        !key.isEmpty && key.utf8.count <= 64
            && key.utf8.allSatisfy { (0x30...0x39).contains($0) || (0x41...0x5A).contains($0)
                || (0x61...0x7A).contains($0) || $0 == 0x5F || $0 == 0x2D }
    }

    private static func isClean(_ text: String) -> Bool {
        ToolPresentation.line(text, limit: nil) == text && ToolEvidenceText.external(text) == text
    }

    /// A server's words on one line for the model: no markup, no signs that
    /// end a turn or that nobody sees, and at most `limit` characters.
    static func plain(_ text: String, limit: Int) -> String {
        // `ToolPresentation.line` shows a line break to the person as "⏎".
        var bare = text.split(whereSeparator: \.isNewline).joined(separator: " ")
        bare = bare.replacing(/<[^<>]{0,200}>/, with: " ")
        bare = bare.replacing(/!?\[([^\[\]]{0,200})\]\([^()]{0,500}\)/) { $0.output.1 }
        bare = bare.replacing(/https?:\/\/\S+/, with: "")
        bare.removeAll { "`*#~|".contains($0) }
        // By scalar: one character can carry any number of marks.
        let line = ToolPresentation.line(bare, limit: nil).unicodeScalars
        let short = String(String.UnicodeScalarView(line.prefix(limit)))
        return ToolEvidenceText.external(short) + (line.count > limit ? "…" : "")
    }
}
