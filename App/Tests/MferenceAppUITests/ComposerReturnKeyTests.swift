import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// Return sends; Shift+Return and Option+Return start a new line; Return
/// while an input method composes is the input method's (owner bugs
/// 2026-12-10).
@Suite struct ComposerReturnKeyTests {
    @Test func returnSendsAndShiftOrOptionReturnStartsANewLine() {
        #expect(ComposerReturnKey.action(modifiers: [], composing: false) == .submit(.returnKey))
        #expect(ComposerReturnKey.action(modifiers: .command, composing: false) == .submit(.commandReturn))
        #expect(ComposerReturnKey.action(modifiers: .shift, composing: false) == .newline)
        #expect(ComposerReturnKey.action(modifiers: .option, composing: false) == .newline)
        #expect(ComposerReturnKey.action(modifiers: [.shift, .option], composing: false) == .newline)
    }

    @Test func returnWhileComposingIsTheInputMethods() {
        for modifiers: EventModifiers in [[], .shift, .option, .command] {
            #expect(ComposerReturnKey.action(modifiers: modifiers, composing: true) == .passThrough)
        }
    }

    /// The same keys while an answer runs: Shift+Return is a new line, not
    /// a queued message.
    @Test func whileAnsweringShiftReturnIsStillANewLine() {
        var keys = BusyComposerKeys()
        guard case .submit(let key) = ComposerReturnKey.action(modifiers: [], composing: false) else {
            Issue.record("Return must submit"); return
        }
        #expect(ComposerSubmit.route(key, isAnswering: true, canSend: true, hasText: true, keys: &keys, at: 0) == .queue)
        #expect(ComposerReturnKey.action(modifiers: .shift, composing: false) == .newline)
    }

    /// A held key repeats: a held Shift+Return keeps adding lines; a held
    /// Return or ⌘Return sends once and never reaches the field's editor,
    /// whose own Return would select the whole field (review R2-1).
    @Test func heldKeysNeverReachTheFieldsEditor() {
        #expect(ComposerReturnKey.action(modifiers: .shift, composing: false, isRepeat: true) == .newline)
        #expect(ComposerReturnKey.action(modifiers: [], composing: false, isRepeat: true) == .swallow)
        #expect(ComposerReturnKey.action(modifiers: .command, composing: false, isRepeat: true) == .swallow)
        #expect(ComposerReturnKey.action(modifiers: [], composing: true, isRepeat: true) == .passThrough)
    }

    /// The keypad's Enter is Return too (review R2-2).
    @Test func theKeypadEnterIsReturn() {
        #expect(ComposerReturnKey.keys.contains(.return))
        #expect(ComposerReturnKey.keys.contains(KeyEquivalent("\u{3}")))
    }

    /// On the approval card that replaced the field, Shift+Return or
    /// Option+Return is a line in the message being typed, never Allow
    /// once (review R2-3).
    @Test func shiftReturnOnTheApprovalCardIsALineNotAnAnswer() {
        #expect(ApprovalGate.key(for: .return, modifiers: []) == .returnKey)
        #expect(ApprovalGate.key(for: KeyEquivalent("\u{3}"), modifiers: []) == .returnKey)
        #expect(ApprovalGate.key(for: .return, modifiers: .shift) == nil)
        #expect(ApprovalGate.key(for: .return, modifiers: .option) == nil)
        #expect(ApprovalGate.key(for: .escape, modifiers: []) == .escape)
        #expect(ApprovalGate.cardKey(ApprovalGate.key(for: .return, modifiers: .shift), isRepeat: false, armed: true)
                == .rearm)
        #expect(ApprovalGate.typedNewline(for: .return, modifiers: .shift) == "\n")
        #expect(ApprovalGate.typedNewline(for: .return, modifiers: []) == nil)
    }

    /// Without the field's editor at hand, a new line goes at the end.
    @Test func aNewLineWithoutAnEditorGoesAtTheEnd() {
        #expect(ComposerReturnKey.appendingNewline(to: "Line one") == "Line one\n")
    }

    /// Sending empties the draft, idle and while an answer runs (queued).
    @MainActor
    @Test func sendingEmptiesTheDraft() async throws {
        let container = try AppModelContainer.inMemory()
        let service = ScriptedEngineService(fallback: .init(content: String(repeating: "word ", count: 40), chunk: 1,
                                                            delay: .milliseconds(20)))
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        chat.draft = "First question"
        chat.send()
        #expect(chat.draft == "")
        #expect(chat.isGenerating)
        chat.draft = "Second question"
        chat.send()
        #expect(chat.draft == "", "a queued message leaves the field empty too")
        chat.stop()
        await chat.waitUntilIdle()
    }
}
