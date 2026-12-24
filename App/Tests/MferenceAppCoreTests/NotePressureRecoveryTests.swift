import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

@Suite @MainActor struct NotePressureRecoveryTests {
    // A real editable summary survives a failed replacement. The app can
    // quit either before recording failure or after recording it.
    @Test(arguments: ["pressure", "reopenFailed", "reopenWriting"])
    func retryAfterInterruptedRedoProtectsLaterEdits(_ stage: String) async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let note = try notes.createNote(kind: .file, title: "Stage review")
        let id = note.id
        let date = Date(timeIntervalSince1970: 1_795_082_520)
        let record = NoteRecording(startedAt: date, sourceFileName: "staging.m4a")
        record.endedAt = date.addingTimeInterval(30)
        record.transcriptionState = .done
        record.segments = [TranscriptSegment(track: .file, start: 0, end: 4, speakerID: SpeakerInfo.othersID,
                                             text: "Check the lights.", isFinal: true)]
        record.speakers = [.others]
        record.chosenKind = .meeting
        notes.context.insert(record)
        note.recording = record
        try notes.replaceMeetingSections(MeetingSections(overview: "Lighting plan.", decisions: ["Stage left"],
            actionItems: [MeetingActionItem(text: "Check the lights", owner: "You")]), in: id)
        try notes.appendParagraph("Keep my seating plan", to: id)
        let digest = try #require(MeetingSummaryDigest.current(in: id, writer: notes))
        record.summaryDigestRawValue = digest
        record.summaryState = .written
        record.todosAddedAt = date
        try notes.context.save()
        let original = note.bodyJSON
        let transcript = record.transcriptJSON
        let replacement = #"{"whatHappened":"Revised.","decisions":["Backstage"],"actionItems":[]}"#
        let engine = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 8_192)],
            replies: [.init(content: "Partial", error: .pressureInterruption), .init(content: replacement)])
        let prompt = try MeetingSummaryPrompt.load()
        func controller() -> MeetingSummaries {
            MeetingSummaries(engine: engine, summarizer: MeetingSummarizer(engine: engine, prompt: prompt),
                             assistant: nil, writer: notes, todos: nil)
        }
        var summaries = controller()
        summaries.requestRedo(id)
        summaries.confirmRedo()
        await summaries.waitUntilIdle()
        #expect(engine.requests.count == 1)
        #expect(record.summaryState == .failed)
        #expect(note.bodyJSON == original)
        #expect(record.todosAddedAt == date)
        #expect(record.summaryDigestRawValue == digest)
        if stage == "reopenWriting" {
            record.summaryState = .writing
            try notes.context.save()
        }
        if stage != "pressure" { summaries = controller() }
        #expect(summaries.resumePending().isEmpty)
        await summaries.waitUntilIdle()
        guard case .failed = summaries.status(for: id) else {
            Issue.record("Interrupted summary did not offer Retry")
            return
        }

        var document = notes.document(of: note)
        let index = try #require(document.blocks.firstIndex { $0.text.contains("Stage left") })
        document.blocks[index] = .bullet(runs: [TextRun("Stage right")], indent: 0)
        try notes.save(document, to: note)
        let edited = note.bodyJSON
        #expect(!MeetingSummaryDigest.isUnchanged(record, noteID: id, writer: notes))
        summaries.retry(id)
        #expect(summaries.redoConfirmation == id)
        summaries.cancelRedo()
        await summaries.waitUntilIdle()
        #expect(engine.requests.count == 1)
        #expect(note.bodyJSON == edited)
        #expect(record.summaryDigestRawValue == digest)
        #expect(record.todosAddedAt == date)
        #expect(record.transcriptJSON == transcript)
        guard engine.requests.count == 1 else { return }

        summaries.retry(id)
        #expect(summaries.redoConfirmation == id)
        summaries.confirmRedo()
        await summaries.waitUntilIdle()
        #expect(engine.requests.count == 2)
        #expect(record.summaryState == .written)
        #expect(notes.document(of: note).plainText.contains("Revised."))
        #expect(notes.personalNotes(in: id).contains("Keep my seating plan"))
        #expect(record.todosAddedAt == nil)
        #expect(record.transcriptJSON == transcript)
        #expect(MeetingSummaryDigest.isUnchanged(record, noteID: id, writer: notes))
    }
}
