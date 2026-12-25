import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// The Skills screen against its board, and the words it shows for the
/// library's skills.
@MainActor
@Suite(.serialized) struct SkillsScreenTests {
    /// Main.dc.html without the window's own bar and sidebar.
    private static let size = CGSize(width: 1074, height: 774)

    @Test(arguments: [ColorScheme.light, .dark])
    func theBoard(scheme: ColorScheme) throws {
        let suffix = scheme == .dark ? "-dark" : ""
        _ = try HarnessSnapshotTests.render(SkillsScreen(page: PreviewSkillsPage(), selected: "weekly-review"),
                                            name: "skills" + suffix, size: Self.size, colorScheme: scheme)
        _ = try HarnessSnapshotTests.render(SkillsScreen(page: PreviewSkillsPage(rows: [], cards: [:])),
                                            name: "skills-empty" + suffix, size: Self.size, colorScheme: scheme)
        let failure = SkillAddFailure(folder: "trip", reasons: ["There is no file named SKILL.md in this folder."])
        _ = try HarnessSnapshotTests.render(SkillsScreen(page: PreviewSkillsPage(), failure: failure),
                                            name: "skills-refused" + suffix, size: Self.size, colorScheme: scheme)
        _ = try HarnessSnapshotTests.render(SkillsScreen(page: PreviewSkillsPage(), selected: "trip-packing"),
                                            name: "skills-narrow" + suffix, size: CGSize(width: 734, height: 600),
                                            colorScheme: scheme)
    }

    private static let tools = [
        ToolSpec(definition: ToolDefinition(name: "find_events", description: "", parameters: .object([:])),
                 effect: .reads, title: "Find events"),
        ToolSpec(definition: ToolDefinition(name: "create_note", description: "", parameters: .object([:])),
                 effect: .changes, title: "Create a note"),
    ]

    private static func skill(_ top: String, state: SkillLibrary.State = .new, scripts: Bool = false,
                              builtIn: Bool = false) throws -> SkillLibrary.Skill {
        let text = "---\nname: weekly-review\ndescription: Looks over your week. Use it on Friday.\n\(top)---\nLook.\n"
        let read = SkillDocument.read(Data(text.utf8))
        let document = try #require(read.document)
        return SkillLibrary.Skill(folder: URL(filePath: "/skills/weekly-review"), isBuiltIn: builtIn, document: document,
                                  problems: [], notes: scripts ? [SkillNote(.scripts, "")] : [], references: [],
                                  fingerprint: "", state: state)
    }

    @Test func theCardSaysWhatThePersonDecidesOn() throws {
        let skill = try Self.skill("license: MIT\nallowed-tools: find_events create_note git\n", scripts: true)
        let card = LiveSkillsPage.card(skill, tools: Self.tools, staysOff: nil)
        #expect(card.title == "Weekly review")
        #expect(card.summary == "Looks over your week. Use it on Friday. Licence: MIT.")
        #expect(card.notice == "Off until you've looked it over. Written by its author, not checked by Mference.")
        #expect(card.tools == [.init("Find events"), .init("Create a note", asks: true)])
        #expect(card.toolNote == "It can't use any other tool. Your chat's permission still applies. Includes scripts, "
                + "which Mference doesn't run. Asks for “git”, which Mference doesn't have.")
        #expect(card.instructions == "Look." && card.problems.isEmpty && !card.isOn)
    }

    @Test func noToolListAndNoToolsAreNotTheSame() throws {
        let looks = LiveSkillsPage.card(try Self.skill(""), tools: Self.tools, staysOff: nil)
        #expect(looks.toolNote.hasPrefix("It doesn't list its tools, so it can only use tools that look"))
        let none = LiveSkillsPage.card(try Self.skill("allowed-tools:\n"), tools: Self.tools, staysOff: nil)
        #expect(none.toolNote.hasPrefix("It uses no tools."))
    }

    @Test func aChangedSkillSaysSoAndOneThatCannotWorkHasNoTurnOn() throws {
        let changed = try Self.skill("allowed-tools: find_events\n", state: .changed)
        #expect(LiveSkillsPage.card(changed, tools: Self.tools, staysOff: nil).notice?
            .hasPrefix("Its files changed since you turned it on") == true)
        #expect(LiveSkillsPage.row(changed).status == .review)
        let blocked = LiveSkillsPage.card(changed, tools: Self.tools, staysOff: "None of its tools.")
        #expect(blocked.problems == ["None of its tools."])
        // Mference's own needs no warning about its author.
        #expect(LiveSkillsPage.card(try Self.skill("", state: .on, builtIn: true), tools: Self.tools, staysOff: nil)
            .notice == nil)
    }

    /// With no row clicked the page shows the first skill that waits. Turning
    /// it on must not bring the next one that waits, unread, in its place.
    @Test func turningOnASkillKeepsItOnScreen() {
        let rows = ["first", "second"].map {
            SkillRow(id: $0, title: $0, detail: "", systemImage: "doc", isBuiltIn: false, status: .review)
        }
        let page = PreviewSkillsPage(rows: rows, cards: [:])
        var selected: SkillRow.ID?
        #expect(SkillsScreen.shown(selected, in: page.rows) == "first")
        SkillsScreen.setOn(true, for: "first", on: page, selected: &selected)
        #expect(page.rows.map(\.status) == [.on, .review])
        #expect(SkillsScreen.shown(selected, in: page.rows) == "first")
        // A chosen skill that is gone gives way.
        #expect(SkillsScreen.shown("removed", in: page.rows) == "second")
    }

    /// Added, turned on and off through the page the screen uses.
    @Test func thePageWorksOnTheLibrary() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "page-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(path: "weekly-review")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        let library = SkillLibrary(store: InMemorySettingsStore(), personalFolder: root.appending(path: "added"))
        library.knownTools = { Self.tools }
        let page = LiveSkillsPage(library: library)
        guard case .failure(let refused) = await page.add(source) else { return #expect(Bool(false)) }
        #expect(refused.reasons == ["There is no file named SKILL.md in this folder."])
        try Data("---\nname: weekly-review\ndescription: Looks.\nallowed-tools: find_events\n---\nLook.\n".utf8)
            .write(to: source.appending(path: "SKILL.md"))
        let id = try await page.add(source).get()
        #expect(page.rows.map(\.status) == [.review])
        page.setOn(true, for: id)
        #expect(page.rows.map(\.status) == [.on] && page.card(for: id)?.isOn == true)
        page.setOn(false, for: id)
        #expect(page.rows.map(\.status) == [.off])
        // A folder changed by hand is found when the screen opens.
        try Data("x".utf8).write(to: root.appending(path: "added/weekly-review/notes.md"))
        await page.refresh()
        #expect(page.rows.map(\.status) == [.review])
    }
}
