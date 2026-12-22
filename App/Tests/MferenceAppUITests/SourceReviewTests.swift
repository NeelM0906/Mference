import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct SourceReviewTests {
    let notes: NoteStore
    let chats: ConversationStore
    let engine = ScriptedEngineService()
    let chat: ChatViewModel

    init() throws {
        let container = try AppModelContainer.inMemory()
        notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        chats = ConversationStore(container: container)
        chat = ChatViewModel(service: engine, store: chats)
    }

    @Test func exactPhraseFindsSeparatePassagesAndOnlyTheChosenOneReachesChat() async throws {
        let lines = ["PRIVATE preview", "harbor blue", "Blue harbor"] +
            Array(repeating: "unrelated", count: 400) + ["blue harbor moved.", "blue harbor stays."]
        try notes.createNote(title: "blue harbor", body: lines.map { .paragraph(runs: [TextRun($0)]) })
        let hits = try await notes.reviewExcerpts("“blue harbor”")
        #expect(hits.map(\.hit.snippet) == ["blue harbor", "blue harbor moved.", "blue harbor stays."])
        #expect(Set(hits.map(\.id)).count == 3)
        let chosen = try #require(hits.last)
        #expect(SourceReview.prepare(chat, goal: "Quote the decision", original: nil,
                                     selected: [chosen], store: notes))
        #expect(chat.isPrivate && !chat.webEnabled && !chat.filesEnabled && chat.permissionMode == .readOnly)
        #expect(chat.draft.contains("[1] blue harbor · line 406\nblue harbor stays."))
        #expect(engine.requests.isEmpty)
        #expect(try chats.conversations().isEmpty)
        chat.send()
        await chat.waitUntilIdle()
        let request = try #require(engine.requests.first)
        let user = try #require(request.turns.first { $0.role == .user }?.content)
        #expect(user.contains("blue harbor stays."))
        #expect(!user.contains("PRIVATE") && !user.contains("moved.") && !user.contains("unrelated"))
        #expect(try chats.conversations().first?.isPrivate == true)
    }

    @Test func untitledNoteDoesNotSupplyAnUnselectedFirstLineAsItsLabel() async throws {
        try notes.createNote(body: [.paragraph(runs: [TextRun("Confidential first line")]),
                                    .paragraph(runs: [TextRun("Quote this line")])])
        let results = try await notes.reviewExcerpts("quote")
        #expect(SourceReview.prepare(chat, goal: "What did it say?", original: nil, selected: results, store: notes))
        #expect(!chat.draft.contains("Confidential"))
        #expect(chat.draft.contains("Quote this line"))
    }

    @Test func deletingTheOriginalMeetingAlsoBlocksSend() throws {
        let note = try notes.createNote(kind: .meeting, title: "Brief")
        let recording = NoteRecording(startedAt: .now)
        notes.context.insert(recording)
        note.recording = recording
        recording.segments = [TranscriptSegment(track: .call, start: 5, end: 9, speakerID: "s1",
                                                text: "Meeting decision", isFinal: true)]
        try notes.transcriptDidChange(in: note)
        let original = "Brief\n" + SourceReview.transcriptText(TranscriptModel(recording: recording))
        #expect(SourceReview.prepare(chat, goal: "Recap", original: original, recordingNoteID: note.id,
                                     selected: [], store: notes))
        try notes.moveToTrash(note)
        chat.send()
        #expect(chat.errorMessage != nil && chat.selectedID == nil && engine.requests.isEmpty)
    }

    @Test func noScatteredTermsAndNoCancelledOrTrashedHits() async throws {
        let note = try notes.createNote(title: "Café", body: [.paragraph(runs: [TextRun("Harbor")])])
        let scattered = try await notes.reviewExcerpts("cafe harbor")
        #expect(scattered.isEmpty)
        let folded = try await notes.reviewExcerpts("CAFE")
        #expect(folded.map(\.hit.snippet) == ["Café"])
        let pending = Task { @MainActor in try await notes.reviewExcerpts("cafe") }
        pending.cancel()
        do {
            _ = try await pending.value
            Issue.record("Cancelled search returned a result")
        } catch is CancellationError {}
        try notes.moveToTrash(note)
        let after = try await notes.reviewExcerpts("cafe")
        #expect(after.isEmpty)
    }

    @Test func editBeforeReviewAndTrashBeforeSendRequireNewConsent() async throws {
        let note = try notes.createNote(title: "Key", body: [.paragraph(runs: [TextRun("Gate A")])])
        let before = try await notes.reviewExcerpts("Gate")
        try notes.save(.titled("Key", body: [.paragraph(runs: [TextRun("Gate B")])]), to: note)
        #expect(!SourceReview.prepare(chat, goal: "Which gate?", original: "Mail", selected: before, store: notes))
        #expect(chat.draft.isEmpty)
        let after = try await notes.reviewExcerpts("Gate")
        #expect(SourceReview.prepare(chat, goal: "Which gate?", original: nil, selected: after, store: notes))
        chat.setPrivate(false)
        chat.send()
        #expect(chat.selectedID == nil)
        chat.setPrivate(true)
        chat.draft += "\nPlease quote."
        try notes.moveToTrash(note)
        chat.send()
        #expect(chat.errorMessage != nil && chat.draft.contains("Please quote."))
        #expect(engine.requests.isEmpty)
        #expect(try chats.conversations().isEmpty)
        chat.newChat()
        let date = Date(timeIntervalSince1970: 1_788_000_000)
        chat.now = { date }
        chat.draft = "Ordinary message"
        chat.send()
        await chat.waitUntilIdle()
        #expect(engine.requests.count == 1)
        #expect(engine.requests.first?.turns.last?.content == "Ordinary message\n\n" + ChatSystemPrompt.dateNote(now: date))
    }

    @Test func matchingTitleDoesNotHideTranscriptAndCorrectionsInvalidateTheSelection() async throws {
        let note = try notes.createNote(kind: .meeting, title: "Harbor")
        let recording = NoteRecording(startedAt: .now)
        notes.context.insert(recording)
        note.recording = recording
        var segment = TranscriptSegment(track: .call, start: 95, end: 98, speakerID: "s2",
                                        text: "Harbor opens Friday.", isFinal: true)
        let partial = TranscriptSegment(track: .call, start: 99, end: 100, speakerID: "s2",
                                        text: "Harbor draft", isFinal: false)
        recording.transcriptJSON = try JSONEncoder().encode([segment, partial])
        try notes.transcriptDidChange(in: note)
        let hits = try await notes.reviewExcerpts(#""Harbor""#)
        #expect(hits.map(\.hit.snippet) == ["Harbor", segment.text])
        let quote = try #require(hits.last)
        #expect(SourceReview.prepare(chat, goal: "Opening?", original: "Mail", selected: [quote], store: notes))
        #expect(chat.draft.contains("[2] Harbor · 01:35\nHarbor opens Friday."))
        segment.text = "Harbor opens Monday."
        recording.transcriptJSON = try JSONEncoder().encode([segment])
        try notes.transcriptDidChange(in: note)
        chat.send()
        #expect(chat.selectedID == nil && engine.requests.isEmpty)
    }
}
