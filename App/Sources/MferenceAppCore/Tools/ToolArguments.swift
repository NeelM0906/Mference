import Foundation

/// Checks a call's arguments against its tool's JSON Schema before it runs
/// (harness spec 3.1, "Bad arguments"). Covers what the app's schemas use:
/// `type`, `required`, `properties`, `enum`, `items`, `pattern` and the
/// `date` / `date-time` formats. Unknown properties are allowed: small models
/// add them, and the tool ignores them.
public enum ToolArguments {
    /// The first problem, phrased for the model ("\"date\" must be
    /// YYYY-MM-DD."); nil when the arguments fit the schema.
    public static func problem(with arguments: ToolJSON, schema: ToolJSON) -> String? {
        guard case .object(let schema) = schema, !schema.isEmpty else { return nil }
        // No arguments at all reads as an empty object.
        let value: ToolJSON = arguments == .null && types(of: schema) == ["object"] ? .object([:]) : arguments
        return problem(value, schema: schema, path: nil)
    }

    private static func problem(_ value: ToolJSON, schema: [String: ToolJSON], path: String?) -> String? {
        let name = path.map { "\"\($0)\"" } ?? "The arguments"
        let allowed = types(of: schema)
        if !allowed.isEmpty, !allowed.contains(where: { matches(value, type: $0) }) {
            return "\(name) must be \(describe(allowed))."
        }
        if case .array(let options)? = schema["enum"], !options.contains(where: { same($0, value) }) {
            let list = options.map(display).joined(separator: ", ")
            return "\(name) must be one of: \(list)."
        }
        switch value {
        case .string(let string):
            if case .string(let format)? = schema["format"], let problem = formatProblem(string, format: format) {
                return "\(name) \(problem)"
            }
            if case .string(let pattern)? = schema["pattern"], let regex = try? Regex(pattern),
               (try? regex.firstMatch(in: string)) == nil {
                return "\(name) must match the pattern \(pattern)."
            }
        case .object(let object):
            if case .array(let required)? = schema["required"] {
                for case .string(let key) in required where object[key] == nil || object[key] == ToolJSON.null {
                    return "\"\(qualified(key, in: path))\" is required."
                }
            }
            if case .object(let properties)? = schema["properties"] {
                for key in properties.keys.sorted() {
                    guard let child = object[key], child != .null,
                          case .object(let childSchema)? = properties[key] else { continue }
                    if let problem = problem(child, schema: childSchema, path: qualified(key, in: path)) {
                        return problem
                    }
                }
            }
        case .array(let items):
            if case .object(let itemSchema)? = schema["items"] {
                for (index, item) in items.enumerated() {
                    if let problem = problem(item, schema: itemSchema, path: "\(path ?? "arguments")[\(index)]") {
                        return problem
                    }
                }
            }
        default:
            break
        }
        return nil
    }

    private static func qualified(_ key: String, in path: String?) -> String {
        path.map { "\($0).\(key)" } ?? key
    }

    private static func types(of schema: [String: ToolJSON]) -> [String] {
        switch schema["type"] {
        case .string(let type)?: [type]
        case .array(let types)?: types.compactMap { if case .string(let type) = $0 { type } else { nil } }
        default: []
        }
    }

    private static func matches(_ value: ToolJSON, type: String) -> Bool {
        switch (type, value) {
        case ("string", .string), ("boolean", .bool), ("array", .array), ("object", .object), ("null", .null),
             ("integer", .integer), ("number", .integer), ("number", .number):
            true
        case ("integer", .number(let number)):
            number.rounded() == number && number.isFinite
        default:
            false
        }
    }

    /// Equal as JSON values: 1 and 1.0 are the same number.
    private static func same(_ a: ToolJSON, _ b: ToolJSON) -> Bool {
        switch (a, b) {
        case (.integer(let x), .number(let y)), (.number(let y), .integer(let x)): Double(x) == y
        default: a == b
        }
    }

    private static func describe(_ types: [String]) -> String {
        let words = types.map { type -> String in
            switch type {
            case "string": "a string"
            case "integer": "a whole number"
            case "number": "a number"
            case "boolean": "true or false"
            case "array": "a list"
            case "object": "an object"
            case "null": "null"
            default: type
            }
        }
        return words.count == 1 ? words[0] : words.dropLast().joined(separator: ", ") + " or " + words.last!
    }

    private static func display(_ value: ToolJSON) -> String {
        switch value {
        case .string(let string): string
        case .integer(let integer): String(integer)
        case .number(let number): String(number)
        case .bool(let bool): String(bool)
        case .null: "null"
        case .array, .object: "…"
        }
    }

    private static func formatProblem(_ string: String, format: String) -> String? {
        switch format {
        case "date":
            return isDate(string) ? nil : "must be a date written YYYY-MM-DD."
        case "date-time":
            // YYYY-MM-DDTHH:MM, optional :SS and fraction, optional Z or ±HH:MM.
            let pattern = #"^([0-9]{4}-[0-9]{2}-[0-9]{2})T([0-9]{2}):([0-9]{2})(:([0-9]{2})(\.[0-9]+)?)?(Z|[+-][0-9]{2}:?[0-9]{2})?$"#
            if let regex = try? Regex(pattern), let match = try? regex.wholeMatch(in: string),
               let day = match.output[1].substring, isDate(String(day)),
               let hour = match.output[2].substring.flatMap({ Int($0) }), hour < 24,
               let minute = match.output[3].substring.flatMap({ Int($0) }), minute < 60,
               (match.output[5].substring.flatMap { Int($0) } ?? 0) < 61 {
                return nil
            }
            return "must be a date and time written YYYY-MM-DDTHH:MM."
        default:
            return nil
        }
    }

    private static func isDate(_ string: String) -> Bool {
        // ASCII digits only: Regex's \d also matches other scripts' digits,
        // which Int(_:) does not parse.
        guard let regex = try? Regex(#"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"#),
              (try? regex.wholeMatch(in: string)) != nil else { return false }
        let parts = string.split(separator: "-").compactMap { Int($0) }
        guard parts.count == 3 else { return false }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "UTC")!
        let components = DateComponents(year: parts[0], month: parts[1], day: parts[2])
        guard components.isValidDate(in: calendar) else { return false }
        return true
    }
}
