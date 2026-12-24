import Foundation

/// What a skill's `SKILL.md` says, in the open Agent Skills format. All of it
/// is its author's text: nothing in it can give the skill a permission.
public struct SkillDocument: Sendable, Hashable {
    public var name: String
    public var description: String
    public var license: String?
    public var compatibility: String?
    public var metadata: [String: String]
    /// The only tools the skill may use, as its author wrote them. Empty:
    /// none. Nil, with no `allowed-tools` line: tools that only look.
    public var allowedTools: [String]?
    /// What the model reads when the skill is used.
    public var instructions: String

    /// What the author says the skill does, for its card.
    public var does: [String] { Self.points(metadata["mference-does"]) }
    /// What the author says it never does.
    public var never: [String] { Self.points(metadata["mference-never"]) }

    /// `allowed-tools` as Mference reads it: the tools it has, and what else
    /// the author asks for. A narrower form of a tool, such as
    /// `search_files(work)`, is unknown: Mference cannot hold the skill to it.
    public func tools(known: Set<String>) -> (known: [String], unknown: [String]) {
        let asked = allowedTools ?? []
        return (asked.filter(known.contains), asked.filter { !known.contains($0) })
    }

    /// One point per line, or between semicolons.
    private static func points(_ text: String?) -> [String] {
        (text ?? "").split { $0 == ";" || $0.isNewline }.map { point in
            let point = SkillFrontmatter.trimmed(String(point))
            return point.hasPrefix("- ") ? SkillFrontmatter.trimmed(String(point.dropFirst(2))) : point
        }.filter { !$0.isEmpty }
    }
}

/// Why a folder cannot be used as a skill.
public struct SkillProblem: Sendable, Hashable {
    public enum Code: String, Sendable, CaseIterable {
        case noSkillFile, notText, hiddenCharacters, noFrontmatter, unreadableField
        case name, description, compatibility, allowedTools
        case noInstructions, tooLong, linkLeavesFolder, tooManyFiles, tooLarge
        /// Another skill in the library has the name.
        case nameTaken
    }

    public var code: Code
    /// For the person, and for whoever wrote the skill.
    public var message: String

    init(_ code: Code, _ message: String) {
        self.code = code
        self.message = message
    }

    static func unreadableLine(_ line: String) -> SkillProblem {
        SkillProblem(.unreadableField, "The top of SKILL.md has a line that is not “field: value”: “\(line.prefix(60))”.")
    }

    static func unreadable(_ path: String) -> SkillProblem { SkillProblem(.notText, "“\(path)” can't be read.") }

    static let toolLine = SkillProblem(.allowedTools, "The tools must stand on a line of their own that starts with "
        + "“allowed-tools:”.")

    static func fieldTwice(_ key: String) -> SkillProblem {
        SkillProblem(.unreadableField, "The top of SKILL.md has “\(key)” twice.")
    }
}

/// Something worth knowing about a skill that can be used as it is.
public struct SkillNote: Sendable, Hashable {
    public enum Code: String, Sendable, CaseIterable {
        case folderName, scripts, unreadableLink
    }

    public var code: Code
    public var message: String

    init(_ code: Code, _ message: String) {
        self.code = code
        self.message = message
    }
}

extension SkillDocument {
    /// The most instructions a skill may have, in estimated tokens: they stay
    /// in the chat for as long as the skill is used.
    public static let instructionTokenLimit = 4_000
    static let fileLimit = 100_000

    /// Reads a `SKILL.md`. The document is nil exactly when there are problems.
    static func read(_ data: Data) -> (document: SkillDocument?, problems: [SkillProblem]) {
        guard data.count <= fileLimit else {
            return (nil, [SkillProblem(.tooLong, "SKILL.md is larger than 100 KB. Move details into files under "
                + "references/.")])
        }
        guard var text = String(data: data, encoding: .utf8) else {
            return (nil, [SkillProblem(.notText, "SKILL.md is not plain text in UTF-8.")])
        }
        text = withoutWindowsMarks(text)
        if let line = lineWithHiddenCharacters(text) {
            return (nil, [SkillProblem(.hiddenCharacters, "Line \(line) of SKILL.md has characters nobody can see. "
                + "They could hide instructions, so remove them.")])
        }
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        guard isFence(lines[0]), let end = lines.dropFirst().firstIndex(where: isFence) else {
            return (nil, [SkillProblem(.noFrontmatter, "SKILL.md must start with a line “---”, then its name and "
                + "description, then another line “---”.")])
        }
        let frontmatter = SkillFrontmatter(Array(lines[1..<end]))
        var problems = frontmatter.problems
        func value(_ key: String) -> String? {
            guard let field = frontmatter.fields[key] else { return nil }
            guard let text = SkillFrontmatter.text(field) else {
                problems.append(SkillProblem(.unreadableField, "“\(key)” must be text. Put it in quotes if it has "
                    + "special characters."))
                return nil
            }
            return text.isEmpty ? nil : text
        }

        let name = value("name") ?? "", description = value("description") ?? ""
        let license = value("license"), compatibility = value("compatibility")
        if (try? /[a-z0-9]+(-[a-z0-9]+)*/.wholeMatch(in: name)) == nil || name.utf8.count > 64 {
            problems.append(SkillProblem(.name, "The name must be 1 to 64 lowercase letters (a to z), digits and "
                + "single hyphens, like “trip-packing”."))
        }
        if description.isEmpty || description.unicodeScalars.count > 1_024 {
            problems.append(SkillProblem(.description, "The description must say what the skill does and when to use "
                + "it, in at most 1,024 characters."))
        }
        if let compatibility, compatibility.unicodeScalars.count > 500 {
            problems.append(SkillProblem(.compatibility, "“compatibility” can be at most 500 characters."))
        }
        var allowedTools: [String]?
        if let field = frontmatter.fields["allowed-tools"] {
            allowedTools = SkillFrontmatter.list(field).map(unique)
                ?? SkillFrontmatter.text(field).map { unique(SkillFrontmatter.names(in: $0, spaces: true)) }
            // "search_files (work)" is one narrowed tool, not all of
            // search_files.
            if !(allowedTools?.allSatisfy(startsAsAName) ?? false) {
                allowedTools = nil
                problems.append(SkillProblem(.allowedTools, "“allowed-tools” must be tool names with spaces between."))
            }
        }
        let instructions = lines[(end + 1)...].joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        let tokens = ContextBudget.tokens(characters: instructions.unicodeScalars.count)
        if instructions.isEmpty {
            problems.append(SkillProblem(.noInstructions, "There are no instructions below the second “---”."))
        } else if tokens > instructionTokenLimit {
            let count = tokens.formatted(.number.locale(Locale(identifier: "en_US")))
            problems.append(SkillProblem(.tooLong, "The instructions are about \(count) tokens long. The limit is "
                + "4,000. Move details into files under references/."))
        }
        guard problems.isEmpty else { return (nil, Array(problems.prefix(20))) }
        let document = SkillDocument(name: name, description: description, license: license,
                                     compatibility: compatibility,
                                     metadata: frontmatter.fields["metadata"].map(SkillFrontmatter.map) ?? [:],
                                     allowedTools: allowedTools, instructions: instructions)
        return (document, [])
    }

    private static func isFence(_ line: String) -> Bool {
        line.hasPrefix("---") && SkillFrontmatter.trimmed(String(line.dropFirst(3))).isEmpty
    }

    private static func unique(_ names: [String]) -> [String] {
        var seen: Set<String> = []
        return names.filter { !$0.isEmpty && seen.insert($0).inserted }
    }

    /// Without the byte order mark and the line ends Windows programs write.
    static func withoutWindowsMarks(_ text: String) -> String {
        var text = text.replacingOccurrences(of: "\r\n", with: "\n")
        if text.unicodeScalars.first == "\u{FEFF}" { text.unicodeScalars.removeFirst() }
        return text
    }

    /// The same for a file's name, where a line break hides text too.
    static func hidesText(inName name: String) -> Bool {
        lineWithHiddenCharacters(name) != nil || name.unicodeScalars.contains { $0 == "\n" || $0 == "\t" }
    }

    /// The first line with characters the person would not see on the card
    /// but the model would read: control, zero width and direction
    /// characters, tags, more invisible ones in a row than any emoji or
    /// script needs, and those after a sign that never takes one.
    static func lineWithHiddenCharacters(_ text: String) -> Int? {
        var line = 1, joined = 0, previous: UInt32 = 0x0A
        for scalar in text.unicodeScalars {
            defer { previous = scalar.value }
            switch scalar.value {
            case 0x0A: (line, joined) = (line + 1, 0)
            case 0x09: joined = 0
            case 0x00...0x1F, 0x7F...0x9F, 0xAD, 0x061C, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180B...0x180F, 0x200B,
                 0x200E, 0x200F, 0x2028, 0x2029, 0x202A...0x202E, 0x2060...0x206F, 0x3164, 0xFEFF, 0xFFA0, 0xFFF0...0xFFFB,
                 0x1BCA0...0x1BCA3, 0x1D173...0x1D17A, 0xE0000...0xE0FFF:
                return line
            case 0x034F, 0x200C, 0x200D, 0xFE00...0xFE0F:
                joined += 1
                if joined == 3 || takesNone(previous, scalar.value) { return line }
            default: joined = 0
            }
        }
        return nil
    }

    private static func startsAsAName(_ tool: String) -> Bool {
        guard let first = tool.utf8.first else { return true }
        return (0x61...0x7A).contains(first | 0x20) || (0x30...0x39).contains(first) || first == UInt8(ascii: "_")
    }

    /// Whether `mark` after `letter` can only hide something: a joiner after
    /// a Latin letter, or a variation selector after another one, a plain
    /// sign or a letter of a script that has no variants. "1", "#" and "*"
    /// can become emoji.
    private static func takesNone(_ letter: UInt32, _ mark: UInt32) -> Bool {
        let isLatin = (0x41...0x5A).contains(letter) || (0x61...0x7A).contains(letter)
        if (0xFE00...0xFE0F).contains(mark) {
            if letter < 0x7F { return !(0x30...0x39).contains(letter) && letter != 0x23 && letter != 0x2A }
            return (0xC0...0x24F).contains(letter) || (0x370...0xFFF).contains(letter)
                || (0x10A0...0x1FFF).contains(letter) || (0xFE00...0xFE0F).contains(letter)
        }
        return isLatin && (mark == 0x034F || mark == 0x200C || mark == 0x200D)
    }
}
