import AppKit
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// The Notes side of the voice seams (N3 sets the hooks in
/// `VoiceModels.connect(notes:)`): Notes calls them at the right moments
/// and hosts the voice views. Spies stand in for N3's models; no dictation
/// session runs.
@MainActor
@Suite(.serialized) struct NotesVoiceWiringTests {
    /// A small store (two notes, one folder).
    static func smallModel() throws -> NotesModel {
        let speech = FakeSpeechService()
        let store = NoteStore(container: try AppModelContainer.inMemory(), attachments: .temporary(), speech: speech)
        let work = try store.createFolder(named: "Work")
        let dentist = try store.createNote(now: NotesFixtures.date(11, 16))
        try store.save(.titled("Dentist questions", body: [.paragraph(runs: [TextRun("Ask about the guard.")])]),
                       to: dentist, now: NotesFixtures.date(11, 16))
        let lisbon = try store.createNote(in: work, now: NotesFixtures.date(11, 19))
        try store.save(.titled("Lisbon trip, March"), to: lisbon, now: NotesFixtures.date(11, 19))
        let model = NotesModel(store: store, speech: speech, now: { NotesFixtures.now })
        model.select(lisbon)
        return model
    }

    @Test func theEditorPublishesItselfWhenItGainsAndLosesFocus() throws {
        let model = try Self.smallModel()
        var focused: [NoteEditorController?] = []
        model.voice.editorFocusChanged = { focused.append($0) }
        let h = NoteEditorTests.Harness()
        model.editor.attach(h.view)
        h.window.makeFirstResponder(nil)          // the harness had focused it
        focused.removeAll()
        h.window.makeFirstResponder(h.view)
        h.window.makeFirstResponder(nil)
        #expect(focused.count == 2)
        #expect(focused.first.flatMap { $0 } === model.editor)
        #expect(focused.last.flatMap { $0 } == nil)
        // The editor carries its note id for the voice side.
        #expect(model.editor.noteID == model.selectedNoteID)
    }

    @Test func escGoesToTheVoiceSideFirst() throws {
        let model = try Self.smallModel()
        let h = NoteEditorTests.Harness()
        model.editor.attach(h.view)
        var asked = 0
        model.voice.escape = { asked += 1; return true }
        h.view.cancelOperation(nil)
        #expect(asked == 1)
        model.voice.escape = { asked += 1; return false }
        #expect(model.editor.onCancel?() == false)
        #expect(asked == 2)
    }

    @Test func dictateCallsTheHookWithTheEditor() throws {
        let model = try Self.smallModel()
        var targets: [NoteEditorController] = []
        model.voice.toggleDictation = { targets.append($0) }
        model.voice.toggleDictation?(model.editor)
        #expect(targets.count == 1 && targets[0] === model.editor)
    }

    @Test func switchingNotesStopsDictationIntoTheNoteLeft() async throws {
        let model = try Self.smallModel()
        let first = try #require(model.selectedNoteID)
        var stopped = 0
        model.voice.isDictating = { $0 == first }
        model.voice.stopDictation = { stopped += 1 }
        model.selectAdjacent(1)
        #expect(model.selectedNoteID != first)
        #expect(await eventually { stopped == 1 })
        // Moving on from a note not being dictated into stops nothing.
        model.selectAdjacent(-1)
        try await Task.sleep(for: .milliseconds(20))
        #expect(stopped == 1)
    }

    /// The Transcript tab covers the note: dictation into it stops (its last
    /// phrase still lands), so speech never edits the hidden body.
    @Test func showingTheTranscriptStopsDictationIntoTheNote() async throws {
        let model = try Self.smallModel()
        let shown = try #require(model.selectedNoteID)
        var stopped = 0
        model.voice.isDictating = { $0 == shown }
        model.voice.stopDictation = { stopped += 1 }
        model.coverNoteWithTranscript()
        #expect(await eventually { stopped == 1 })
        // Dictating into another note goes on.
        model.voice.isDictating = { $0 != shown }
        model.coverNoteWithTranscript()
        try await Task.sleep(for: .milliseconds(20))
        #expect(stopped == 1)
    }

    /// Dictation started while the transcript shows brings the note back.
    @Test func dictatingIntoTheNoteShowsItAgain() {
        #expect(NoteEditorPane.tab(.transcript, dictatingIntoNote: true) == .summary)
        #expect(NoteEditorPane.tab(.transcript, dictatingIntoNote: false) == .transcript)
        #expect(NoteEditorPane.tab(.summary, dictatingIntoNote: true) == .summary)
    }

    @Test func aDictationKeepsWritingIntoTheNoteItBeganIn() throws {
        let model = try Self.smallModel()
        let h = NoteEditorTests.Harness()
        model.editor.attach(h.view)
        let lisbon = try #require(model.selectedNote)
        h.view.setSelectedRange(NSRange(location: (h.view.string as NSString).length, length: 0))
        let target: any DictationInsertionTarget = model.editor
        let first = UUID()
        target.beginPhrase(first)                               // dictation binds to Lisbon
        model.selectAdjacent(1)                                 // the person clicks the other note
        let dentist = try #require(model.selectedNote)
        #expect(dentist.id != lisbon.id)
        #expect(target.noteID == lisbon.id)
        // A phrase that starts after the switch, and both finishes, go to Lisbon.
        let second = UUID()
        target.beginPhrase(second)
        target.finishPhrase(first, text: "booked.")
        target.finishPhrase(second, text: "hotel next.")
        // One whose start was missed too.
        target.finishPhrase(UUID(), text: "And the train")
        #expect(model.store.document(of: lisbon).blocks.first
                == .heading(level: .title, runs: [TextRun("Lisbon trip, March booked. Hotel next. And the train")]))
        #expect(model.store.document(of: dentist).plainText == "Dentist questions\nAsk about the guard.")
        #expect(h.view.document == model.store.document(of: dentist))
        #expect(lisbon.hasDictation && !dentist.hasDictation)
        // The dictation ends: the next one binds to the note shown.
        target.dropAllPhrases()
        #expect(target.noteID == dentist.id)
    }

    @Test func aDictationBindsWhenItStartsNotAtItsFirstPhrase() throws {
        let model = try Self.smallModel()
        let h = NoteEditorTests.Harness()
        model.editor.attach(h.view)
        let lisbon = try #require(model.selectedNote)
        let target: any DictationInsertionTarget = model.editor
        target.dictationWillStart()                              // the controller starts into Lisbon
        model.selectAdjacent(1)                                  // before any phrase, the person switches
        let dentist = try #require(model.selectedNote)
        #expect(target.noteID == lisbon.id)
        // The stop flushes a phrase that never began: it still lands in Lisbon.
        target.finishPhrase(UUID(), text: "and the hotel")
        #expect(model.store.document(of: lisbon).blocks.first
                == .heading(level: .title, runs: [TextRun("Lisbon trip, March and the hotel")]))
        #expect(h.view.document == model.store.document(of: dentist))
        target.dropAllPhrases()
        #expect(target.noteID == dentist.id)
    }

    @Test func audioDroppedOnTheNoteIsTranscribedImagesAttach() throws {
        let model = try Self.smallModel()
        let h = NoteEditorTests.Harness()
        model.editor.attach(h.view)
        let folder = FileManager.default.temporaryDirectory.appending(path: "mference-drop-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let audio = folder.appending(path: "memo.m4a")
        let image = folder.appending(path: "photo.png")
        try Data([0]).write(to: audio)
        try Data([0]).write(to: image)
        var queued: [URL] = []
        model.voice.transcribe = { queued += $0; return true }
        let board = NSPasteboard(name: NSPasteboard.Name("mference-test-\(UUID().uuidString)"))
        board.clearContents()
        board.writeObjects([audio as NSURL, image as NSURL])
        let before = h.view.document
        #expect(h.view.readSelection(from: board, type: .fileURL))
        #expect(queued.map(\.lastPathComponent) == ["memo.m4a"])
        let added = h.view.document.blocks.filter { !before.blocks.contains($0) }
        #expect(added.count == 1)
        if case .image? = added.first {} else { Issue.record("the image did not attach") }
        // Without transcription, audio attaches like before.
        model.voice.transcribe = nil
        board.clearContents()
        board.writeObjects([audio as NSURL])
        #expect(h.view.readSelection(from: board, type: .fileURL))
        #expect(h.view.document.blocks.contains { if case .audio = $0 { true } else { false } })
        board.releaseGlobally()
    }

    @Test func leavingNotesClearsTheFocusedEditor() throws {
        let model = try Self.smallModel()
        var focused: [NoteEditorController?] = []
        model.voice.editorFocusChanged = { focused.append($0) }
        let h = NoteEditorTests.Harness()
        model.editor.attach(h.view)
        focused.removeAll()
        model.editor.detach(h.view)
        #expect(focused.count == 1 && focused[0] == nil)
    }

    @Test func theSetupCardTakesFocusFromTheHiddenNote() throws {
        let model = try Self.smallModel()
        let h = NoteEditorTests.Harness()
        model.editor.attach(h.view)
        #expect(h.window.firstResponder === h.view)
        model.editor.resignFocus()
        #expect(h.window.firstResponder !== h.view)
    }

    @Test func openNoteShowsTheNoteWhereverTheListWas() throws {
        let model = try Self.smallModel()
        let dentist = try #require(model.notes.first { model.title(of: $0) == "Dentist questions" })
        let work = try #require(model.folders.first { $0.name == "Work" })
        model.scope = .folder(work.id)
        model.query = "nothing"
        model.commitQuery()
        model.open(noteID: dentist.id)
        #expect(model.selectedNoteID == dentist.id)
        #expect(model.scope == .all)
        #expect(model.appliedQuery.isEmpty)
    }

    @Test func theShellBarHostsTheVoiceToolbar() throws {
        let model = try Self.smallModel()
        var built = 0
        model.voice.toolbar = { built += 1; return AnyView(Text("Voice toolbar")) }
        let root = RootView(model: ShellModel(selection: .notes, defaults: nil), chrome: .inline)
            .environment(ScreenModels(notes: model))
        #expect(ImageRenderer(content: root.frame(width: 1200, height: 748)).cgImage != nil)
        #expect(built > 0)
    }
}
