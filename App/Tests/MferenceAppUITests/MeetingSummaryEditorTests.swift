import AppKit
import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

/// A summary written into a meeting note while that note is open in the
/// editor (spec 4.5): it goes through the app's one `NoteStore`, so the
/// editor must take it in, never save its older copy over it. Model-free:
/// `ScriptedEngineService` plays Quick.
@MainActor
@Suite(.serialized) struct MeetingSummaryEditorTests {
    /// A "Record meeting" note, so it is summarized as a meeting.
    static let summary = #"{"whatHappened": "Notes uses three panes.", "decisions": [], "actionItems": [{"text": "Draw the empty state", "owner": "Sam", "due": null}]}"#

    struct Setup {
        let services: AppServices
        let noteID: UUID
        let controller: NoteEditorController
        let harness: NoteEditorTests.Harness
        var note: Note { (try? services.notes.note(id: noteID)).flatMap { $0 }! }
        var stored: NoteDocument { NoteDocument.decode(note.bodyJSON) }
    }

    /// A finished meeting note with a transcript, open in an editor.
    func setup() throws -> Setup {
        let engine = ScriptedEngineService(fallback: .init(content: Self.summary))
        let services = AppServices(engine: engine, settings: AppSettings(store: InMemorySettingsStore()),
                                   permissions: FakePermissionBroker(),
                                   modelContainer: try AppModelContainer.inMemory(), speech: FakeSpeechService())
        let noteID = UUID()
        let note = try services.notes.createNote(id: noteID, kind: .meeting, title: "Design review")
        let record = NoteRecording(startedAt: .now)
        record.segments = [TranscriptSegment(track: .microphone, start: 0, end: 4, speakerID: SpeakerInfo.youID,
                                             text: "Let's use three panes.", isFinal: true)]
        record.endedAt = .now
        record.transcriptionState = .done
        services.notes.context.insert(record)
        note.recording = record
        try services.notes.context.save()
        let controller = NoteEditorController(store: services.notes, autosaveDelay: .seconds(60))
        let harness = NoteEditorTests.Harness()
        controller.attach(harness.view)
        controller.open(note)
        return Setup(services: services, noteID: noteID, controller: controller, harness: harness)
    }

    func hasSummary(_ document: NoteDocument) -> Bool {
        document.blocks.contains(.heading(level: .heading, runs: [TextRun("What happened\u{2060}")]))
    }

    @Test func aSummaryWrittenWhileTheNoteIsOpenIsKept() async throws {
        let s = try setup()
        s.services.summaries.summarize(s.noteID)
        await s.services.summaries.waitUntilIdle()
        #expect(s.services.summaries.status(for: s.noteID) == .written)
        #expect(hasSummary(s.stored))
        // Nothing was typed: saving the open note keeps the summary.
        s.controller.saveNow(force: true)
        #expect(hasSummary(s.stored))
        // The open editor shows it.
        #expect(hasSummary(s.harness.view.document))
    }

    @Test func typingDuringTheSummaryKeepsBoth() async throws {
        let s = try setup()
        // The person types in the note while Quick writes the summary.
        let end = s.harness.view.string.utf16.count
        s.harness.view.setSelectedRange(NSRange(location: end, length: 0))
        s.harness.type("\nAsk Priya about the budget")
        s.services.summaries.summarize(s.noteID)
        await s.services.summaries.waitUntilIdle()
        #expect(hasSummary(s.stored))
        s.controller.saveNow(force: true)
        let saved = s.stored
        #expect(saved.plainText.contains("Ask Priya about the budget"))
        // The editor's save merged the summary in instead of dropping it.
        #expect(hasSummary(saved))
        #expect(s.services.summaries.uncheckedActionItemCount(for: s.noteID) == 1)
    }

    @Test func aFailedChecklistSaveCannotImportTheStaleStoredAction() throws {
        let s = try setup()
        let sections = MeetingSections(overview: "We discussed the design.",
                                       actionItems: [MeetingActionItem(text: "Draw the empty state", owner: "Sam")])
        try s.services.notes.replaceMeetingSections(sections, in: s.noteID)
        try #require(s.services.summaries.uncheckedActionItemCount(for: s.noteID) == 1)
        let model = NotesModel(services: s.services)
        let engine = ScriptedEngineService(fallback: .init(content: Self.summary))
        let defaults = try #require(UserDefaults(suiteName: "MeetingEditor-\(UUID())"))
        let calendar = CalendarWeekModel(service: InMemoryCalendarService(), store: PlannerStore(url: nil),
                                         defaults: defaults, syncsAutomatically: false)
        model.summaries = MeetingSummaries(engine: engine, summarizer: MeetingSummarizer(engine: engine, prompt: nil),
                                           assistant: nil, writer: s.services.notes, todos: calendar)
        let harness = NoteEditorTests.Harness()
        model.editor.attach(harness.view)
        model.editor.open(s.note)
        let range = (harness.view.string as NSString).range(of: "Draw the empty state")
        try #require(range.location != NSNotFound)
        harness.view.setSelectedRange(range)
        harness.type("Review the draft")
        #expect(model.editor.saveState == .editing)

        // A newer writer has made this copy read-only during the edit.
        let writable = s.note.bodyJSON
        var newer = s.stored
        newer.version = NoteDocument.currentVersion + 1
        s.note.bodyJSON = try JSONEncoder().encode(newer)
        model.addActionItemsToTodos(for: s.note)
        guard case .failed = model.editor.saveState else {
            Issue.record("Expected a read-only note to reject the edit")
            return
        }
        #expect(model.errorMessage != nil)
        #expect(calendar.todos.isEmpty)
        #expect(s.note.recording?.todosAddedAt == nil)

        s.note.bodyJSON = writable
        model.dismissError()
        model.addActionItemsToTodos(for: s.note)
        #expect(model.editor.saveState == .saved)
        #expect(model.errorMessage == nil)
        #expect(calendar.todos.map(\.title) == ["Review the draft"])
    }
}
