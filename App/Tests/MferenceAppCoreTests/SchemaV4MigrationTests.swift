import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

/// Schema V4 (V3 plus `NoteRecording.detectedKindRawValue`,
/// `summaryKindRawValue` and `summaryDigestRawValue`, all optional): a store
/// written with V3 opens with V4, and a summarized note keeps its body, its
/// summary, its transcript and its speakers, with the new fields nil.
@MainActor
@Suite struct SchemaV4MigrationTests {
    @Test func aSummarizedNoteInAVersion3StoreSurvivesVersion4() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "schema-v3-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "Mference.store")

        let noteID = UUID()
        let body = try NoteDocument(blocks: [
            .heading(level: .heading, runs: [TextRun("Summary\u{2060}")]),
            .bullet(runs: [TextRun("They picked the venue.")], indent: 0),
            .heading(level: .heading, runs: [TextRun("Action items")]),
            .check(runs: [TextRun("Book the table · Daniel")], done: true, indent: 0),
        ]).encoded()
        let segments = [
            TranscriptSegment(track: .file, start: 0, end: 4, speakerID: "a", text: "Let's go with the venue.", isFinal: true),
            TranscriptSegment(track: .file, start: 4, end: 9, speakerID: "b", text: "I'll book it.", isFinal: true),
        ]
        let speakers = [SpeakerInfo(id: "a", name: "Samantha", colorIndex: 0),
                        SpeakerInfo(id: "b", name: "Daniel", colorIndex: 1)]
        let transcript = try #require(RecordingCoding.encode(segments))
        let speakerData = try #require(RecordingCoding.encode(speakers))
        do {
            let v3 = Schema(versionedSchema: MferenceSchemaV3.self)
            let container = try ModelContainer(for: v3, configurations: ModelConfiguration(schema: v3, url: url))
            let context = container.mainContext
            let note = MferenceSchemaV2.Note(id: noteID, title: "Team dinner", kind: .file)
            note.bodyJSON = body
            let recording = MferenceSchemaV2.NoteRecording(sourceFileName: "meeting.m4a")
            recording.transcriptJSON = transcript
            recording.speakersJSON = speakerData
            recording.transcriptionStateRawValue = TranscriptionState.done.rawValue
            recording.summaryStateRawValue = RecordingSummaryState.written.rawValue
            context.insert(note)
            context.insert(recording)
            note.recording = recording
            context.insert(MferenceSchemaV3.Conversation(title: "Chat"))
            try context.save()
        }

        let container = try AppModelContainer.make(at: url)
        let context = container.mainContext
        let note = try #require(try context.fetch(FetchDescriptor<Note>()).first)
        #expect(note.id == noteID && note.title == "Team dinner" && note.kind == .file)
        #expect(note.bodyJSON == body)
        let blocks = NoteDocument.decode(note.bodyJSON).blocks
        #expect(blocks.count == 4)
        // Still read as a written summary with one ticked action item.
        #expect(MeetingBlocks.sectionRange(in: blocks) == 0..<4)
        #expect(MeetingBlocks.actionItems(in: blocks).map(\.isDone) == [true])
        let recording = try #require(note.recording)
        #expect(recording.summaryState == .written && recording.transcriptionState == .done)
        #expect(recording.transcriptJSON == transcript && recording.speakersJSON == speakerData)
        #expect(RecordingCoding.decode([TranscriptSegment].self, from: recording.transcriptJSON) == segments)
        #expect(recording.detectedKindRawValue == nil && recording.summaryKindRawValue == nil)
        #expect(recording.summaryDigestRawValue == nil)
        #expect(try context.fetch(FetchDescriptor<Conversation>()).map(\.title) == ["Chat"])

        // The new fields save and read back.
        recording.summaryKindRawValue = "talk"
        recording.summaryDigestRawValue = String(repeating: "a", count: 64)
        try context.save()
        let reread = try ModelContext(container).fetch(FetchDescriptor<NoteRecording>()).first
        #expect(reread?.summaryKindRawValue == "talk")
        #expect(reread?.summaryDigestRawValue == String(repeating: "a", count: 64))
    }
}
