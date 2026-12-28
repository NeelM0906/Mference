import Foundation
@testable import MferenceAppCore
import Testing

/// The `SKILL.md` reader. The cases are shared with `Scripts/check_skill.py`,
/// so a skill its author has checked is one the app can add.
@Suite struct SkillFolderTests {
    static let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()

    struct Case: Decodable, CustomTestStringConvertible {
        var name: String
        var folder: String?
        var files: [String: PlainJSON]
        var links: [String: String]?
        var beside: [String: String]?
        var folders: [String: Int]?
        var expect: [String: PlainJSON]
        var testDescription: String { name }
    }

    /// JSON as written. `ToolJSON`'s own coding names each of its cases.
    struct PlainJSON: Decodable {
        var json: ToolJSON
        init(from decoder: any Decoder) throws {
            let value = try decoder.singleValueContainer()
            json = if value.decodeNil() { .null }
                else if let text = try? value.decode(String.self) { .string(text) }
                else if let number = try? value.decode(Int64.self) { .integer(number) }
                else if let items = try? value.decode([PlainJSON].self) { .array(items.map(\.json)) }
                else { .object(try value.decode([String: PlainJSON].self).mapValues(\.json)) }
        }
    }

    static func load() throws -> [Case] {
        struct File: Decodable { var cases: [Case] }
        let file = repository.appending(path: "Scripts/tests/skill_cases.json")
        return try JSONDecoder().decode(File.self, from: Data(contentsOf: file)).cases
    }

    static let cases = (try? load()) ?? []

    static func temporary<T>(_ work: (URL) throws -> T) throws -> T {
        let parent = FileManager.default.temporaryDirectory.appending(path: "skills-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }
        return try work(parent)
    }

    /// The case's folder, as `skill_cases.json` describes it.
    static func write(_ files: [String: ToolJSON], links: [String: String] = [:], to folder: URL) throws {
        let manager = FileManager.default
        try manager.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("outside".utf8).write(to: folder.deletingLastPathComponent().appending(path: "outside.txt"))
        func place(_ path: String) throws -> URL {
            let url = folder.appending(path: path)
            try manager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            return url
        }
        for (path, content) in files {
            guard case .object(let fields) = content else {
                guard case .string(let text) = content else { continue }
                try Data(text.utf8).write(to: place(path))
                continue
            }
            var data = Data((content[string: "text"] ?? "").utf8), paths = [path]
            if case .integer(let times)? = fields["times"] {
                data += Data(String(repeating: content[string: "repeat"] ?? "", count: Int(times)).utf8)
            }
            if case .array(let bytes)? = fields["bytes"] {
                data = Data(bytes.compactMap { if case .integer(let byte) = $0 { UInt8(byte) } else { nil } })
            }
            if case .integer(let copies)? = fields["copies"] {
                paths = (0..<copies).map { path.replacingOccurrences(of: "{}", with: "\($0)") }
            }
            for path in paths { try data.write(to: place(path)) }
        }
        for (path, target) in links {
            try manager.createSymbolicLink(atPath: place(path).path, withDestinationPath: target)
        }
    }

    /// An unreadable file would skip the test below, not fail it.
    @Test func thereAreCases() throws { #expect(try Self.load().count > 50) }

    @Test(arguments: cases) func readsLikeTheChecker(_ given: Case) throws {
        try Self.temporary { parent in
            let folder = parent.appending(path: given.folder ?? "trip-packing")
            for (path, text) in given.beside ?? [:] {
                let url = parent.appending(path: path)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data(text.utf8).write(to: url)
            }
            try Self.write(given.files.mapValues(\.json), links: given.links ?? [:], to: folder)
            for (path, copies) in given.folders ?? [:] {
                for number in 0..<copies {
                    let empty = folder.appending(path: path.replacingOccurrences(of: "{}", with: "\(number)"))
                    try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
                }
            }
            let read = SkillFolder(folder)
            var expect = given.expect.mapValues(\.json)
            func codes(_ key: String) -> ToolJSON { expect.removeValue(forKey: key) ?? .array([]) }
            #expect(ToolJSON.array(read.problems.map { .string($0.code.rawValue) }) == codes("problems"))
            #expect(ToolJSON.array(read.notes.map { .string($0.code.rawValue) }) == codes("notes"))
            #expect((read.document == nil) == !read.problems.isEmpty)
            func list(_ texts: [String]?) -> ToolJSON { texts.map { .array($0.map(ToolJSON.string)) } ?? .null }
            func text(_ text: String?) -> ToolJSON { text.map(ToolJSON.string) ?? .null }
            let document = read.document
            let found: [String: ToolJSON] = [
                "name": text(document?.name), "description": text(document?.description),
                "license": text(document?.license), "compatibility": text(document?.compatibility),
                "instructions": text(document?.instructions), "allowedTools": list(document?.allowedTools),
                "does": list(document?.does), "never": list(document?.never), "references": list(read.references),
            ]
            for (key, value) in expect { #expect(found[key] == value, "\(key)") }
        }
    }

    @Test func aChangeToAnyFileChangesTheFingerprint() throws {
        try Self.temporary { parent in
            let folder = parent.appending(path: "trip-packing")
            let skill = ToolJSON.string("---\nname: trip-packing\ndescription: A list.\n---\nList.\n")
            try Self.write(["SKILL.md": skill, "references/a.md": .string("one"), "scripts/run.sh": .string("x")],
                           to: folder)
            let first = SkillFolder(folder).fingerprint
            #expect(first == SkillFolder(folder).fingerprint)
            func after(_ change: () throws -> Void) rethrows -> String {
                try change()
                return SkillFolder(folder).fingerprint
            }
            let edited = try after { try Data("two".utf8).write(to: folder.appending(path: "references/a.md")) }
            let script = try after { try Data("y".utf8).write(to: folder.appending(path: "scripts/run.sh")) }
            let renamed = try after {
                try FileManager.default.moveItem(at: folder.appending(path: "references/a.md"),
                                                 to: folder.appending(path: "references/b.md"))
            }
            #expect(Set([first, edited, script, renamed]).count == 4)
            // Finder writes this file when the folder is opened.
            let finder = try after { try Data("z".utf8).write(to: folder.appending(path: ".DS_Store")) }
            #expect(finder == renamed)
        }
    }

    @Test func aFolderThatMayNotBeReadSaysSo() throws {
        try Self.temporary { parent in
            let folder = parent.appending(path: "trip-packing")
            try Self.write(["SKILL.md": .string("---\nname: trip-packing\n")], to: folder)
            try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: folder.path)
            defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: folder.path) }
            #expect(SkillFolder(folder).problems.map(\.message) == ["This folder can't be read."])
        }
    }

    /// Its names can be listed, but nothing can be asked about them. The app
    /// names the folder then, the checker the first file in it.
    @Test func aFolderThatOnlyShowsItsNamesSaysSo() throws {
        try Self.temporary { parent in
            let folder = parent.appending(path: "trip-packing"), references = folder.appending(path: "references")
            try Self.write(["SKILL.md": .string("---\nname: trip-packing\ndescription: A list.\n---\nList.\n"),
                            "references/sizes.md": .string("Sizes.\n")], to: folder)
            try FileManager.default.setAttributes([.posixPermissions: 0o400], ofItemAtPath: references.path)
            defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: references.path) }
            #expect(SkillFolder(folder).problems.map(\.code) == [.notText])
        }
    }

    @Test func aNarrowerFormOfAToolIsUnknown() {
        let document = SkillDocument.read(Data("""
            ---
            name: notes
            description: Notes.
            allowed-tools: find_events git search_files(work)
            ---
            Go.
            """.utf8)).document
        let tools = document?.tools(known: ["find_events", "search_files"])
        #expect(tools?.known == ["find_events"])
        #expect(tools?.unknown == ["git", "search_files(work)"])
    }

    /// `check_skill.py` tells authors which tools Mference has. A new tool in
    /// the app belongs in `TOOLS` or `MAIL_TOOLS`.
    @MainActor
    @Test func theCheckerKnowsEveryTool() throws {
        let checker = try String(contentsOf: Self.repository.appending(path: "Scripts/check_skill.py"), encoding: .utf8)
        let lists = checker.matches(of: /(?m)^(?:MAIL_)?TOOLS = \{\n((?:    .*\n)*)\}/)
        let listed = Set(lists.flatMap { list in
            list.output.1.matches(of: /(?m)^    "([^"]+)":/).map { String($0.output.1) }
        })
        let (chat, _) = ChatChangeToolsTests.chat(AppServices.preview(), mode: .askFirst)
        #expect(listed == Set(chat.settingsRegistry().listing.flatMap(\.tools).map(\.name)))
    }

    /// The examples in the repository, as the app reads them.
    @Test func theExamplesCanBeAdded() throws {
        let folder = Self.repository.appending(path: "examples/skills")
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path).filter { !$0.hasPrefix(".") }
        #expect(names.count == 3)
        for name in names {
            let read = SkillFolder(folder.appending(path: name))
            #expect(read.problems.isEmpty && read.notes.isEmpty, "\(name)")
            #expect(read.document?.does.isEmpty == false && read.document?.never.isEmpty == false, "\(name)")
        }
    }
}
