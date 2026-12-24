import Foundation

/// The lines between the two `---` at the top of a `SKILL.md`, read as the
/// small part of YAML that skills use: text (plain, quoted, or a `|` or `>`
/// block), lists, and one level of keys under `metadata`. Anything else in a
/// field Mference reads is a problem, never a guess; a field it does not read
/// is skipped. `Scripts/check_skill.py` holds the same rules.
struct SkillFrontmatter {
    struct Field {
        /// What follows the colon on the key's own line.
        var value: String
        /// The lines under it that belong to it.
        var lines: [String]
    }

    private(set) var fields: [String: Field] = [:]
    /// Lines that are no field, and keys written twice.
    private(set) var problems: [SkillProblem] = []

    init(_ lines: [String]) {
        var current: String?
        for line in lines {
            if line.first == " " || line.first == "\t" || Self.isItem(line) {
                if let current { fields[current]?.lines.append(line) } else { problems.append(.unreadableLine(line)) }
            } else if line.isEmpty || line.first == "#" {
                // A blank line can be part of a block.
                if let current, line.isEmpty { fields[current]?.lines.append(line) }
            } else if let (key, value) = Self.pair(line) {
                if fields[key] != nil { problems.append(.fieldTwice(key)) }
                fields[key] = Field(value: value, lines: [])
                current = key
            } else {
                problems.append(.unreadableLine(line))
                current = nil
            }
        }
    }

    /// A field as text; nil when it is written another way.
    static func text(_ field: Field) -> String? {
        let value = field.value
        if value.first == "|" || value.first == ">" {
            guard ["", "-", "+"].contains(withoutComment(String(value.dropFirst()))) else { return nil }
            return block(field.lines, folded: value.first == ">")
        }
        let lines = field.lines.map(trimmed).filter { !$0.isEmpty }
        if value.first == "\"" || value.first == "'" {
            return quoted(([value] + lines).joined(separator: " "))
        }
        guard value.first.map({ !"&*!{}[]%@`".contains($0) }) ?? true else { return nil }
        // Items or keys under an empty field: a list or a map.
        if withoutComment(value).isEmpty, let first = lines.first(where: { $0.first != "#" }),
           isItem(first) || pair(first) != nil { return nil }
        return ([value] + lines).map(withoutComment).filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// A field as a list: `- one` lines or `[one, two]`; nil when it is neither.
    static func list(_ field: Field) -> [String]? {
        let lines = field.lines.map(trimmed).filter { !$0.isEmpty && $0.first != "#" }
        if withoutComment(field.value).isEmpty {
            guard !lines.isEmpty, lines.allSatisfy(isItem) else { return nil }
            return texts(lines.map { trimmed(String($0.dropFirst())) })
        }
        let whole = withoutComment(([field.value] + lines).joined(separator: " "))
        guard whole.first == "[", whole.last == "]" else { return nil }
        let inside = String(whole.dropFirst().dropLast())
        return trimmed(inside).isEmpty ? [] : texts(inside.split(separator: ",").map { trimmed(String($0)) })
    }

    /// The keys one level under a field. Values that are not text are left
    /// out: other programs keep things of their own here.
    static func map(_ field: Field) -> [String: String] {
        guard withoutComment(field.value).isEmpty else { return [:] }
        var entries: [(key: String, field: Field)] = []
        var indent: Int?
        for line in field.lines {
            let text = trimmed(line)
            if text.first == "#" { continue }
            let depth = indentation(line)
            if !text.isEmpty, depth <= indent ?? depth, let (key, value) = pair(text) {
                indent = depth
                entries.append((key, Field(value: value, lines: [])))
            } else if !entries.isEmpty {
                entries[entries.count - 1].field.lines.append(line)
            }
        }
        return Dictionary(entries.compactMap { entry in text(entry.field).map { (entry.key, $0) } },
                          uniquingKeysWith: { _, last in last })
    }

    // MARK: Pieces

    /// "key: value", or "key:" with nothing after it.
    private static func pair(_ line: String) -> (key: String, value: String)? {
        guard let colon = line.firstIndex(of: ":") else { return nil }
        let key = trimmed(String(line[..<colon])), rest = line[line.index(after: colon)...]
        guard !key.isEmpty, rest.isEmpty || rest.first == " " || rest.first == "\t",
              key.unicodeScalars.allSatisfy({ $0.isASCII && ($0.properties.isAlphabetic || "0123456789_-.".unicodeScalars.contains($0)) })
        else { return nil }
        return (key, trimmed(String(rest)))
    }

    private static func isItem(_ line: String) -> Bool { line == "-" || line.hasPrefix("- ") }

    private static func texts(_ items: [String]) -> [String]? {
        let texts = items.compactMap { text(Field(value: $0, lines: [])) }
        return texts.count == items.count ? texts : nil
    }

    private static func indentation(_ line: String) -> Int { line.prefix { $0 == " " || $0 == "\t" }.count }

    static func trimmed(_ text: String) -> String { text.trimmingCharacters(in: CharacterSet(charactersIn: " \t")) }

    /// Plain text up to a " #" comment.
    private static func withoutComment(_ text: String) -> String {
        if text.first == "#" { return "" }
        let end = ["\u{20}#", "\t#"].compactMap { text.range(of: $0)?.lowerBound }.min()
        return trimmed(String(text[..<(end ?? text.endIndex)]))
    }

    /// The text of `"…"` or `'…'`; nil when it does not end where the value does.
    private static func quoted(_ value: String) -> String? {
        let quote = value.first
        var out = "", rest = value.dropFirst()
        while let character = rest.popFirst() {
            if character == quote {
                if quote == "'", rest.first == "'" {
                    out.append("'")
                    rest.removeFirst()
                    continue
                }
                return withoutComment(trimmed(String(rest))).isEmpty ? out : nil
            }
            guard quote == "\"", character == "\\" else {
                out.append(character)
                continue
            }
            switch rest.popFirst() {
            case "n": out.append("\n")
            case "t": out.append("\t")
            case let escaped? where "\"\\/".contains(escaped): out.append(escaped)
            default: return nil
            }
        }
        return nil
    }

    /// A `|` block keeps its line breaks; a `>` block joins its lines, and a
    /// blank line in it starts a new one.
    private static func block(_ lines: [String], folded: Bool) -> String {
        let indent = lines.first { !trimmed($0).isEmpty }.map(indentation) ?? 0
        let texts = lines.map { String($0.dropFirst(min(indent, indentation($0)))) }
        guard folded else { return texts.joined(separator: "\n").trimmingCharacters(in: .newlines) }
        return texts.map(trimmed).split(separator: "", omittingEmptySubsequences: true)
            .map { $0.joined(separator: " ") }.joined(separator: "\n")
    }
}
