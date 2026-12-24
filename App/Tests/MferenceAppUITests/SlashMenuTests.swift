import AppKit
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// The composer's "/" menu: when it is open, what each key does in it, and
/// that a pick never takes words with it.
@MainActor
@Suite struct SlashMenuTests {
    private let skills = HarnessPreview.skills

    private func ids(_ draft: String, _ menu: SlashMenu = SlashMenu()) -> [String] {
        menu.rows(for: draft, in: skills).map(\.id)
    }

    @Test(arguments: ["/", "/un", "/UN", "/weekly-review"])
    func aCommandOpensIt(_ draft: String) {
        #expect(!ids(draft).isEmpty)
    }

    @Test(arguments: ["", "un", " /un", "a /un", "/un ", "/un\n", "/un now", "/Users/me", "/un.", "12/24", "/ün", "//",
                      "/" + String(repeating: "u", count: 65)])
    func anythingElseIsAMessage(_ draft: String) {
        #expect(SlashMenu.query(in: draft) == nil)
        #expect(ids(draft).isEmpty)
    }

    @Test func namesAreFoundByTheirStartThenByALaterWord() {
        #expect(ids("/") == ["unsubscribe", "unpay", "weekly-review"])
        #expect(ids("/Un") == ["unsubscribe", "unpay"])
        #expect(ids("/review") == ["weekly-review"])
        #expect(ids("/scribe").isEmpty, "the middle of a word is not a name")
        let menu = SlashMenu()
        #expect(menu.completion(for: "/un", in: skills) == "subscribe")
        #expect(menu.completion(for: "/", in: skills) == nil)
        #expect(menu.completion(for: "/review", in: skills) == nil)
        #expect(menu.completion(for: "/unpay", in: skills) == nil)
    }

    @Test func arrowsStayInTheListAndReturnPicksTheHighlightedOne() {
        var menu = SlashMenu()
        #expect(menu.handle(.up, draft: "/un", choices: skills, composing: false) == .handled)
        #expect(menu.highlight == 0)
        for _ in 0..<5 { _ = menu.handle(.down, draft: "/un", choices: skills, composing: false) }
        #expect(menu.highlight == 1)
        #expect(menu.handle(.pick, draft: "/un", choices: skills, composing: false) == .pick("unpay"))
        #expect(menu.completion(for: "/un", in: skills) == "pay")
        // A list that got shorter under the highlight.
        #expect(menu.handle(.pick, draft: "/un", choices: [skills[0]], composing: false) == .pick("unsubscribe"))
        menu.draftChanged(to: "/uns")
        #expect(menu.highlight == 0)
    }

    @Test func spacePicksOnlyAWholeName() {
        var menu = SlashMenu()
        #expect(menu.handle(.space, draft: "/un", choices: skills, composing: false) == .passThrough)
        #expect(menu.handle(.space, draft: "/unpay", choices: skills, composing: false) == .pick("unpay"))
        #expect(menu.handle(.space, draft: "/Weekly-Review", choices: skills, composing: false) == .pick("weekly-review"))
    }

    @Test func escapeOrAClickBesideItClosesItUntilTheCommandIsGone() {
        var menu = SlashMenu()
        #expect(menu.handle(.escape, draft: "/un", choices: skills, composing: false) == .handled)
        #expect(ids("/un", menu).isEmpty)
        #expect(menu.handle(.pick, draft: "/un", choices: skills, composing: false) == .passThrough, "Return sends the text then")
        #expect(menu.handle(.escape, draft: "/un", choices: skills, composing: false) == .passThrough)
        menu.draftChanged(to: "/uns")
        #expect(ids("/uns", menu).isEmpty)
        menu.draftChanged(to: "")
        #expect(!ids("/uns", menu).isEmpty)
        menu.close()
        #expect(ids("/uns", menu).isEmpty)
    }

    @Test(arguments: [SlashMenu.Key.up, .down, .pick, .space, .escape])
    func everyKeyIsTheFieldsWhileComposingOrWithoutAMatch(_ key: SlashMenu.Key) {
        var menu = SlashMenu()
        #expect(menu.handle(key, draft: "/unpay", choices: skills, composing: true) == .passThrough)
        #expect(menu.handle(key, draft: "/home", choices: skills, composing: false) == .passThrough)
        #expect(menu.handle(key, draft: "/unpay", choices: [], composing: false) == .passThrough)
        #expect(menu == SlashMenu())
    }

    @Test func keysWithModifiersAndHeldOnesAreNotTheMenus() {
        #expect(SlashMenu.key(for: .upArrow, modifiers: [.numericPad], isRepeat: true) == .up)
        #expect(SlashMenu.key(for: .tab, modifiers: [], isRepeat: false) == .pick)
        #expect(SlashMenu.key(for: .tab, modifiers: .shift, isRepeat: false) == nil)
        #expect(SlashMenu.key(for: .tab, modifiers: [], isRepeat: true) == nil)
        #expect(SlashMenu.key(for: .space, modifiers: [], isRepeat: true) == nil)
        #expect(SlashMenu.key(for: .downArrow, modifiers: .option, isRepeat: false) == nil)
    }

    @Test func itGivesWayToASeatMenuAndToARunningAnswer() {
        let chat = HarnessPreviewChat(skillChoices: skills)
        #expect(ComposerLayout.offeredSkills(chat, menu: nil, isAnswering: false) == skills)
        #expect(ComposerLayout.offeredSkills(chat, menu: .model(.root), isAnswering: false).isEmpty)
        #expect(ComposerLayout.offeredSkills(chat, menu: nil, isAnswering: true).isEmpty)
        #expect(ComposerLayout.offeredSkills(nil, menu: nil, isAnswering: false).isEmpty)
    }

    @Test func aChatUsesOneSkillAndCanStop() {
        let chat = HarnessPreviewChat(skillChoices: skills)
        #expect(chat.useSkill("unpay"))
        #expect(chat.skillInUse == SkillInUse(title: "Unpay"))
        #expect(!chat.useSkill("gone"), "the message stays then")
        #expect(chat.skillInUse == SkillInUse(title: "Unpay"))
        #expect(chat.useSkill(nil))
        #expect(chat.skillInUse == nil)
    }
}
