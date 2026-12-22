import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct NoteReviewClockTests {
    @Test func aDateQuestionKeepsTheUnchangedPickerSelection() async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let engine = ScriptedEngineService(replies: [.init(content: "Check [Source 1, Source 2].")])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                 toolSettings: ToolSettings(store: InMemorySettingsStore()))
        let sentAt = Date(timeIntervalSince1970: 1_800_000_000)
        chat.now = { sentAt }
        for line in ["Gate east is booked", "Gate south is closed"] {
            try notes.createNote(title: "Hall", body: [.paragraph(runs: [TextRun(line)])])
        }
        let hits = try await notes.reviewExcerpts("Gate")
        try #require(hits.count == 2)
        try #require(SourceReview.prepare(chat, goal: "Which gate can we use today?", original: nil,
                                          selected: hits, store: notes))
        let draft = chat.draft
        chat.send()
        await chat.waitUntilIdle()
        try #require(chat.errorMessage == nil && engine.requests.count == 1)
        let conversation = try #require(chat.selectedConversation)
        let user = try #require(conversation.orderedMessages.first)
        let record = try #require(chat.chatRecords[conversation.id])
        let clock = ChatSystemPrompt.dateNote(now: sentAt)
        try #require(user.content.utf8.elementsEqual(draft.utf8))
        try #require(ChatSystemPrompt.dateAnchor(for: user) == 0)
        try #require(record.knownDate == clock && record.notes[0] == [clock])
        let request = engine.requests[0].turns
        try #require(request.map(\.role) == [.system, .user])
        let rendered = try #require(request.last?.content)
        try #require(rendered.utf8.elementsEqual((draft + "\n\n" + clock).utf8))
        let draftMap = try #require(NoteReviewIndex.Draft(hits.compactMap(\.reviewSelection), text: draft))
        try #require(draftMap.matches(rendered, question: user, record: record))
        for changed in [draft, rendered + " ", rendered + "\n\n" + clock,
                        draft + "\n\n(Today is another day.)", " " + rendered] {
            #expect(!draftMap.matches(changed, question: user, record: record))
        }
        var pastedClock = ChatRecord()
        pastedClock.add(clock, after: 0)
        #expect(!draftMap.matches(rendered, question: user, record: pastedClock))
        var extra = record
        extra.add("Unrelated reminder.", after: 0)
        #expect(!draftMap.matches(rendered + "\n\nUnrelated reminder.", question: user, record: extra))
        let different = try #require(NoteReviewIndex.Draft(hits.compactMap(\.reviewSelection), text: " " + draft))
        #expect(!different.matches(rendered, question: user, record: record))

        let answer = try #require(chat.messages.last)
        try #require(ReviewInspection.groups(answer, in: chat) == [[1, 2]])
        var inspection = ReviewInspection()
        #expect(inspection.excerpts(answer, in: chat, notes: notes) == nil)
        inspection.confirm([1, 2], for: answer, in: chat, notes: notes)
        let excerpts = try #require(inspection.excerpts(answer, in: chat, notes: notes))
        #expect(excerpts.map(\.text) == hits.map { $0.label + "\n" + $0.hit.snippet })
        #expect(answer.citations.isEmpty && engine.requests.count == 1)
    }
}
