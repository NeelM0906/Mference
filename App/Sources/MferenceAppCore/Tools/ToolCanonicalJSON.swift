import Foundation

extension ToolJSON {
    /// Canonical JSON text: object keys sorted by their UTF-8 bytes, no
    /// spaces, integers as digits, other numbers in Swift's shortest
    /// round-trip form. Equal values always give the same bytes.
    public var canonicalText: String {
        var out = ""
        Self.write(self, to: &out)
        return out
    }

    /// A tool list as canonical JSON, in list order.
    public static func canonicalText(of definitions: [ToolDefinition]) -> String {
        ToolJSON.array(definitions.map { definition in
            .object(["name": .string(definition.name), "description": .string(definition.description),
                     "parameters": definition.parameters])
        }).canonicalText
    }

    private static func write(_ value: ToolJSON, to out: inout String) {
        switch value {
        case .null: out += "null"
        case .bool(let bool): out += bool ? "true" : "false"
        case .integer(let integer): out += String(integer)
        case .number(let number):
            if number.isFinite, number.rounded() == number, abs(number) < 1e15 {
                out += String(Int64(number))
            } else if number.isFinite {
                out += String(number)
            } else {
                out += "null"
            }
        case .string(let string): writeString(string, to: &out)
        case .array(let items):
            out += "["
            for (index, item) in items.enumerated() {
                if index > 0 { out += "," }
                write(item, to: &out)
            }
            out += "]"
        case .object(let object):
            out += "{"
            for (index, key) in object.keys.sorted(by: { Array($0.utf8).lexicographicallyPrecedes($1.utf8) })
                .enumerated() {
                if index > 0 { out += "," }
                writeString(key, to: &out)
                out += ":"
                write(object[key]!, to: &out)
            }
            out += "}"
        }
    }

    private static func writeString(_ string: String, to out: inout String) {
        out += "\""
        for scalar in string.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case _ where scalar.value < 0x20:
                out += String(format: "\\u%04x", scalar.value)
            default: out.unicodeScalars.append(scalar)
            }
        }
        out += "\""
    }
}
