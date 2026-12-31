import Foundation

/// Checks a call's arguments against its tool's JSON Schema before it runs
/// (harness spec 3.1, "Bad arguments"). Covers what the app's schemas use:
/// `type`, `required`, `properties`, `enum`, `items`, `pattern` and the
/// `date` / `date-time` formats. Schemas for write tools reject unknown
/// properties so an unsupported part of a change cannot silently disappear.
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
                    // A required key can carry an explicit null if its schema allows it.
                    if object[key] == .null, case .object(let properties)? = schema["properties"],
                       case .object(let childSchema)? = properties[key],
                       problem(.null, schema: childSchema, path: qualified(key, in: path)) == nil { continue }
                    return "\"\(qualified(key, in: path))\" is required."
                }
            }
            if case .object(let properties)? = schema["properties"] {
                if schema["additionalProperties"] == .bool(false),
                   let key = object.keys.filter({ properties[$0] == nil }).min() {
                    guard (1...64).contains(key.utf8.count),
                          key.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_" || $0 == "-") })
                    else { return "There is an unsupported field." }
                    return "\"\(qualified(key, in: path))\" is unsupported."
                }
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

    static func isSingleLine(_ string: String) -> Bool {
        string.rangeOfCharacter(from: .newlines.union(.controlCharacters)) == nil
            && !string.trimmingCharacters(in: .whitespaces).isEmpty
    }

    private static func formatProblem(_ string: String, format: String) -> String? {
        switch format {
        case "date":
            return isDate(string) ? nil : "must be a date written YYYY-MM-DD."
        case "date-time":
            if AppleChangeTools.dateTime(string) != nil { return nil }
            return "must be a date and time written YYYY-MM-DDTHH:MM."
        case "email":
            // Match the single-recipient composer and keep every field on
            // its own line in the approval preview.
            let address = string.trimmingCharacters(in: .whitespaces)
            guard AppleMailSender.isPlausibleAddress(address),
                  address.filter({ $0 == "@" }).count == 1,
                  !address.contains(where: { ",;".contains($0) }),
                  address.rangeOfCharacter(from: .controlCharacters) == nil,
                  !address.contains(".."), !address.contains("@."), !address.hasSuffix(".") else {
                return "must be one email address."
            }
            return nil
        case "single-line":
            return isSingleLine(string) ? nil : "must be one non-empty line."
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
