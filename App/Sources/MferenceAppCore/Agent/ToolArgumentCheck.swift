import Foundation

/// Checks a tool call's arguments against the tool's JSON Schema before it
/// runs (spec 3.1). A call that does not fit gets a tool result the model
/// can read and correct ("`date` must look like 2026-12-09"), never a failed
/// answer. Covers what the app's tools declare: an object of properties,
/// `required`, `type` (one or a list), `enum`, `pattern` and the `date`
/// format; anything else is left to the tool.
enum ToolArgumentCheck {
    /// The tool result for a call whose arguments do not fit, or nil when
    /// they do (or the tool is not listed: the engine refuses those calls).
    static func problem(_ call: ToolCall, in definitions: [ToolDefinition]) -> String? {
        guard let definition = definitions.first(where: { $0.name == call.name }) else { return nil }
        let problems = problems(call.arguments, schema: definition.parameters)
        guard !problems.isEmpty else { return nil }
        return "Not run: the arguments do not fit \(call.name): " + problems.joined(separator: "; ")
            + ". Call it again with arguments that fit."
    }

    static func problems(_ arguments: ToolJSON, schema: ToolJSON) -> [String] {
        guard case .object(let schema) = schema else { return [] }
        guard case .object(let fields) = arguments else {
            if case .null = arguments, required(schema).isEmpty { return [] }
            return ["the arguments must be a JSON object"]
        }
        let properties: [String: ToolJSON] = if case .object(let properties)? = schema["properties"] { properties }
            else { [:] }
        var problems: [String] = []
        for name in required(schema) {
            let value = fields[name]
            if value == nil || value == .null {
                problems.append("`\(name)` is required" + (properties[name].flatMap(kind).map { " (\($0))" } ?? ""))
            }
        }
        for name in fields.keys.sorted() {
            guard let value = fields[name], value != .null, case .object(let property)? = properties[name] else { continue }
            if let problem = problem(value, name: name, property: property) { problems.append(problem) }
        }
        return problems
    }

    private static func required(_ schema: [String: ToolJSON]) -> [String] {
        guard case .array(let names)? = schema["required"] else { return [] }
        return names.compactMap { if case .string(let name) = $0 { name } else { nil } }
    }

    private static func problem(_ value: ToolJSON, name: String, property: [String: ToolJSON]) -> String? {
        let types = types(property)
        if !types.isEmpty, !types.contains(where: { matches(value, type: $0) }) {
            return "`\(name)` must be " + (kind(.object(property)) ?? types.joined(separator: " or "))
        }
        if case .array(let allowed)? = property["enum"], !allowed.contains(value) {
            let listed = allowed.map(\.shownValue).joined(separator: ", ")
            return "`\(name)` must be one of \(listed)"
        }
        if case .string(let text) = value {
            if case .string("date")? = property["format"], text.range(of: #"^\d{4}-\d{2}-\d{2}$"#,
                                                                       options: .regularExpression) == nil {
                return "`\(name)` must be a date written YYYY-MM-DD"
            }
            if case .string(let pattern)? = property["pattern"],
               let regex = try? NSRegularExpression(pattern: pattern),
               regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) == nil {
                return "`\(name)` must match \(pattern)"
            }
        }
        return nil
    }

    private static func types(_ property: [String: ToolJSON]) -> [String] {
        switch property["type"] {
        case .string(let type)?: [type]
        case .array(let types)?: types.compactMap { if case .string(let type) = $0 { type } else { nil } }
        default: []
        }
    }

    private static func matches(_ value: ToolJSON, type: String) -> Bool {
        switch (type, value) {
        case ("string", .string), ("boolean", .bool), ("array", .array), ("object", .object),
             ("null", .null), ("integer", .integer), ("number", .integer), ("number", .number):
            true
        case ("integer", .number(let number)):
            number.rounded() == number
        default:
            false
        }
    }

    /// "a string", "an integer", ... for a property's schema.
    private static func kind(_ property: ToolJSON) -> String? {
        guard case .object(let property) = property, let type = types(property).first else { return nil }
        return switch type {
        case "string": "a string"
        case "integer": "an integer"
        case "number": "a number"
        case "boolean": "true or false"
        case "array": "a list"
        case "object": "an object"
        default: nil
        }
    }
}

private extension ToolJSON {
    var shownValue: String {
        switch self {
        case .null: "null"
        case .bool(let value): String(value)
        case .integer(let value): String(value)
        case .number(let value): String(value)
        case .string(let value): "\"\(value)\""
        case .array, .object: "a value"
        }
    }
}
