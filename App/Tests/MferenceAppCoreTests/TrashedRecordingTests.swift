import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

@Suite @MainActor struct TrashedRecordingTests {
    @Test(arguments: ["queued", "writing", "switch", "trashedAtConfirm"])
    func recentlyDeletedSummarySurvivesAQueuedOrActiveRewrite(_ stage: String) async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let note = try notes.createNote(kind: .meeting, title: "Review")
        let id = note.id
        let date = MeetingSummaryTests.start
        let record = NoteRecording(startedAt: date)
        record.endedAt = date.addingTimeInterval(60)
        record.transcriptionState = .done
        record.speakers = [.you]
        record.segments = RecordingKindTests.transcript(["I will print the poster."], speakers: ["you"],
                                                        duration: 60, track: .microphone)
        record.chosenKind = .meeting
        notes.context.insert(record)
        note.recording = record
        try notes.replaceMeetingSections(MeetingSections(overview: "Poster.", decisions: ["Print now"],
            actionItems: [MeetingActionItem(text: "Print the poster", owner: "You")]), in: id)
        let digest = try #require(MeetingSummaryDigest.current(in: id, writer: notes))
        record.summaryDigestRawValue = digest
        record.summaryState = .written
        record.todosAddedAt = date
        var document = notes.document(of: note)
        let row = try #require(document.blocks.firstIndex { $0.text.contains("Print now") })
        document.blocks[row] = .bullet(runs: [TextRun("Print tomorrow")], indent: 0)
        try notes.save(document, to: note)
        let before = note.bodyJSON
        let gate = ScanTestLatch()
        defer { Task { await gate.open() } }
        let switching = stage == "switch" || stage == "trashedAtConfirm"
        let engine = ScriptedComposeEngine(answers: [switching ? RecordingKindTests.talkAnswer : MeetingSummaryTests.good],
                                            gate: gate)
        let summaries = MeetingSummaries(engine: engine,
            summarizer: MeetingSummarizer(engine: engine, prompt: try MeetingSummaryPrompt.load()),
            assistant: nil, writer: notes, todos: nil)
        if switching {
            summaries.setKind(.talk, for: id)
            try #require(summaries.switchConfirmation?.noteID == id)
            if stage == "trashedAtConfirm" { try notes.moveToTrash(note) }
            summaries.confirmSwitch()
        } else {
            summaries.requestRedo(id)
            summaries.confirmRedo()
        }
        let active = stage == "writing" || stage == "switch"
        if active { try await ChatPipelineTests.waitUntil { !engine.prompts.isEmpty } }
        if stage != "trashedAtConfirm" { try notes.moveToTrash(note) }
        try #require(note.deletedAt != nil)
        await gate.open()
        await summaries.waitUntilIdle()
        #expect(engine.prompts.count == (active ? 1 : 0))
        #expect(note.bodyJSON == before)
        #expect(record.todosAddedAt == date)
        #expect(record.summaryDigestRawValue == digest)
        try notes.restore(note)
        #expect(summaries.kind(for: id) == .meeting)
        #expect(summaries.status(for: id) == .written)
        #expect(summaries.resumePending().isEmpty)
        #expect(notes.document(of: note).plainText.contains("Print tomorrow"))
    }
}
