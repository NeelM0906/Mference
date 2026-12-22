import AppKit
@testable import MferenceAppUI
import SwiftUI
import Testing

@MainActor
@Suite struct SelectedReviewWindowTests {
    @Test func userCloseAsksOnlyForUnsavedEditsAndKeepEditingWinsByDefault() throws {
        var unsaved = false
        var prompts: [NSAlert] = []
        var reply: SelectedReviewWindow.Reply?
        var closed = 0
        let owner = SelectedReviewWindow(show: { _ in }, beginSheet: { alert, _, completion in
            prompts.append(alert)
            reply = completion
        })
        owner.present(content: Text("Draft"), shouldDiscard: { unsaved }, onClose: { closed += 1 })
        let window = try #require(owner.window)
        #expect(owner.windowShouldClose(window))
        #expect(prompts.isEmpty)
        unsaved = true
        #expect(!owner.windowShouldClose(window))
        #expect(!owner.windowShouldClose(window))
        #expect(prompts.count == 1)
        let alert = try #require(prompts.first)
        #expect(alert.messageText == "Discard unsaved draft?")
        #expect(alert.buttons.map(\.title) == ["Keep Editing", "Discard"])
        #expect(alert.buttons.first?.keyEquivalent == "\r")
        reply?(.alertFirstButtonReturn)
        #expect(owner.window === window)
        #expect(closed == 0)
        #expect(!owner.windowShouldClose(window))
        #expect(prompts.count == 2)
        reply?(.alertSecondButtonReturn)
        #expect(owner.window == nil)
        #expect(closed == 1)
    }

    @Test func privacyCloseIgnoresPendingAndLateAnswers() throws {
        var reply: SelectedReviewWindow.Reply?
        var closed = 0
        let owner = SelectedReviewWindow(show: { _ in }, beginSheet: { _, _, completion in reply = completion })
        owner.present(content: Text("Private draft"), shouldDiscard: { true }, onClose: { closed += 1 })
        let first = try #require(owner.window)
        #expect(!owner.windowShouldClose(first))
        owner.close()
        #expect(closed == 1)
        owner.present(content: Text("Next draft"), shouldDiscard: { true }, onClose: { closed += 1 })
        let second = try #require(owner.window)
        reply?(.alertSecondButtonReturn)
        #expect(owner.window === second)
        owner.close()
        #expect(closed == 2)
    }

    @Test func repeatedPresentationKeepsOneDraftAndCloseReleasesItExactlyOnce() throws {
        // Exercise the actual window and delegate without ordering it on screen.
        var presentations: [NSWindow] = []
        let owner = SelectedReviewWindow(show: { presentations.append($0) })
        #expect(owner.window == nil)
        var closed = 0
        owner.present(content: Text("First draft"), onClose: { closed += 1 })
        let first = try #require(owner.window)
        let host = try #require(first.contentView)
        #expect(first.title == "Ask about sources")
        #expect(!first.isRestorable)
        #expect(first.styleMask.contains(.closable))
        #expect(first.styleMask.contains(.resizable))
        #expect(!first.isVisible)
        owner.present(content: Text("Should not replace the first draft"), onClose: { Issue.record("Duplicate close") })
        #expect(presentations.count == 2)
        #expect(presentations.allSatisfy { $0 === first })
        #expect(first.contentView === host)
        first.close()
        #expect(first.contentView !== host)
        #expect(owner.window == nil)
        #expect(closed == 1)
        owner.close()
        #expect(closed == 1)
        owner.present(content: Text("New draft"), onClose: { closed += 1 })
        #expect(owner.window !== first)
        owner.close()
        #expect(closed == 2)
        #expect(owner.window == nil)
    }
}
