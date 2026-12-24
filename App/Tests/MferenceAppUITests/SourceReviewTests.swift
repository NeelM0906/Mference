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

    @Test func oneChangedSelectionBlocksTheWholeReviewEvenWhenTwoNotesHaveTheSameTitle() async throws {
        let first = try notes.createNote(title: "Lunch", body: [.paragraph(runs: [TextRun("Meet at Oak.")])])
        let second = try notes.createNote(title: "Lunch", body: [.paragraph(runs: [TextRun("Bring fruit.")])])
        let meeting = try await notes.reviewExcerpts("meet at")
        let food = try await notes.reviewExcerpts("bring")
        let old = try #require(meeting.first)
        let unchanged = try #require(food.first)
        #expect(old.id != unchanged.id && old.label == unchanged.label)
        let question = "Where do we meet, and what should I bring?"

        try notes.save(.titled("Lunch", body: [.paragraph(runs: [TextRun("Meet at Elm.")])]), to: first)
        #expect(!SourceReview.prepare(chat, goal: question, original: nil, selected: [old, unchanged], store: notes))
        #expect(chat.draft.isEmpty && engine.requests.isEmpty)
        let edits = try await notes.reviewExcerpts("meet at")
        let corrected = try #require(edits.first)
        #expect(corrected.id == old.id && !old.isCurrent(in: notes) && corrected.isCurrent(in: notes))
        try #require(SourceReview.prepare(chat, goal: question, original: nil,
                                          selected: [unchanged, corrected], store: notes))
        #expect(chat.draft.contains("[Source 1] Lunch · line 2\nBring fruit."))
        #expect(chat.draft.contains("[Source 2] Lunch · line 2\nMeet at Elm."))
        #expect(!chat.draft.contains("Oak"))
        let draft = chat.draft
        try notes.moveToTrash(second)
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage != nil && chat.draft == draft && chat.selectedID == nil)
        #expect(try chats.conversations().isEmpty)
        #expect(engine.requests.isEmpty)
    }

    @Test func twoSelectedNotesKeepTheirLabelsInTheSavedAndDisplayedAnswer() async throws {
        try notes.createNote(title: "Lunch", body: [.paragraph(runs: [TextRun("Meet at Iris Café.")]),
                                                  .paragraph(runs: [TextRun("Private detail")])])
        try notes.createNote(title: "Shopping", body: [.paragraph(runs: [TextRun("Bring peaches.")])])
        try notes.createNote(title: "Unused", body: [.paragraph(runs: [TextRun("Bring oranges.")])])
        let cafe = try await notes.reviewExcerpts("iris")
        let shopping = try await notes.reviewExcerpts("bring")
        let selected = [try #require(cafe.first), try #require(shopping.first { $0.hit.title == "Shopping" })]
        let review = ChatViewModel(service: engine, store: chats, plugins: [NoteChangePlugin(notes: notes)])
        let question = "Which café did we choose, and what should I bring?"
        try #require(SourceReview.prepare(review, goal: question, original: nil, selected: selected, store: notes))
        #expect(review.isPrivate && !review.filesEnabled && !review.webEnabled && review.permissionMode == .readOnly)
        #expect(engine.requests.isEmpty)
        // Echo exactly the two labels the draft asks the assistant to use.
        let lines = review.draft.split(separator: "\n").filter { $0.hasPrefix("[") }
        try #require(lines.count == 2)
        let labels = try lines.map { line in
            let end = try #require(line.firstIndex(of: "]"))
            return String(line[...end])
        }
        let answer = "Iris Café \(labels[0]). Bring peaches \(labels[1])."
        engine.enqueue(.init(content: answer + " [99]"))
        review.send()
        await review.waitUntilIdle()
        let first = try #require(engine.requests.first)
        #expect(first.options.tools.isEmpty)
        let prompt = try #require(first.turns.first { $0.role == .user }?.content)
        #expect(prompt.contains("\(labels[0]) Lunch · line 2\nMeet at Iris Café."))
        #expect(prompt.contains("\(labels[1]) Shopping · line 2\nBring peaches."))
        #expect(!prompt.contains("Private detail") && !prompt.contains("oranges"))
        let reply = try #require(review.messages.last)
        #expect(reply.role == .assistant && reply.content == answer)
        #expect(reply.citations.isEmpty)
        let displayed = InlineText(citations: reply.citations).attributed(reply.content)
        #expect(String(displayed.characters) == answer)
        let conversation = try #require(try chats.conversations().first)
        #expect(conversation.orderedMessages.last?.content == answer)

        // Pasting the identical question has no picker provenance. Keep
        // the ordinary read-only definition and its normal permission gate.
        review.newChat(isPrivate: true)
        review.setPermissionMode(.readOnly)
        review.draft = prompt
        engine.enqueue(.init(content: answer))
        review.send()
        await review.waitUntilIdle()
        try #require(engine.requests.count == 2)
        #expect(engine.requests[1].options.tools.contains { $0.name == "create_note" })
    }

    @Test func openingANoteProtectsWorkInProgressAndRejectsStaleResults() async throws {
        let note = try notes.createNote(title: "Keys", body: [.paragraph(runs: [TextRun("Blue counter")])])
        let other = try notes.createNote(title: "Patio", body: [.paragraph(runs: [TextRun("Water the herbs")])])
        let choices = try await notes.reviewExcerpts("counter")
        let old = try #require(choices.first)
        #expect(!SourceReview.needsDiscardConfirmation(goal: ""))
        #expect(!SourceReview.needsDiscardConfirmation(goal: "Draft a reply", initial: "Draft a reply"))
        #expect(SourceReview.needsDiscardConfirmation(goal: "Which key?"))
        #expect(SourceReview.needsDiscardConfirmation(goal: "", initial: "Draft a reply"))
        #expect(SourceReview.needsDiscardConfirmation(goal: "", selected: choices))
        #expect(SourceReview.needsDiscardConfirmation(goal: "", includeOriginal: false))
        let model = NotesModel(store: notes, speech: FakeSpeechService())
        model.select(other)
        try notes.save(.titled("Keys", body: [.paragraph(runs: [TextRun("Green counter")])]), to: note)
        #expect(!SourceReview.openIfCurrent(old, in: model))
        #expect(model.selectedNoteID == other.id)
        let current = try await notes.reviewExcerpts("counter")
        let new = try #require(current.first)
        #expect(SourceReview.openIfCurrent(new, in: model))
        #expect(model.selectedNoteID == note.id)
        model.select(other)
        try notes.moveToTrash(note)
        #expect(!SourceReview.openIfCurrent(new, in: model))
        #expect(model.selectedNoteID == other.id && engine.requests.isEmpty)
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
        #expect(chat.draft.contains("[Source 1] blue harbor · line 406\nblue harbor stays."))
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

    @Test func aChecklistToggleInvalidatesTheQuoteEvenWhenItsTextIsUnchanged() async throws {
        let context: [NoteDocument.Block] = [.paragraph(runs: [TextRun("Lunch\nSaturday")]), .marker(time: 4)]
        func task(_ done: Bool) -> NoteDocument.Block {
            .check(runs: [TextRun("Buy peaches")], done: done, indent: 0)
        }
        let note = try notes.createNote(title: "Picnic", body: context + [task(false)])
        let pending = try await notes.reviewExcerpts("“Buy peaches”")
        let before = try #require(pending.first)
        #expect(before.label == "Picnic · line 4 · unchecked")
        #expect(before.hit.snippet == "Buy peaches")
        let goal = "What is still on my shopping list?"
        try #require(SourceReview.prepare(chat, goal: goal, original: nil, selected: pending, store: notes))
        #expect(chat.draft.contains("Picnic · line 4 · unchecked\nBuy peaches"))
        #expect(!chat.draft.contains("Saturday"))

        try notes.save(.titled("Picnic", body: context + [task(true)]), to: note)
        #expect(!before.isCurrent(in: notes))
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.selectedID == nil && chat.errorMessage != nil && engine.requests.isEmpty)

        chat.newChat()
        let done = try await notes.reviewExcerpts("peaches")
        let after = try #require(done.first)
        #expect(after.id == before.id && after.hit.snippet == before.hit.snippet)
        try #require(SourceReview.prepare(chat, goal: goal, original: nil, selected: done, store: notes))
        #expect(chat.draft.contains("Picnic · line 4 · checked\nBuy peaches"))
        try notes.save(.titled("Picnic", body: context + [.paragraph(runs: [TextRun("Buy peaches")])]), to: note)
        #expect(!after.isCurrent(in: notes))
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
        #expect(chat.draft.contains("[Source 2] Harbor · 01:35\nHarbor opens Friday."))
        segment.text = "Harbor opens Monday."
        recording.transcriptJSON = try JSONEncoder().encode([segment])
        try notes.transcriptDidChange(in: note)
        chat.send()
        #expect(chat.selectedID == nil && engine.requests.isEmpty)
    }
}
