import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct ReviewBranchTests {
    @Test func editingThenSwitchingToTheOldChatAbandonsTheReviewAndItsGuard() async throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let note = try notes.createNote(title: "Selected", body: [.paragraph(runs: [TextRun("Decision 708")])])
        let old = try store.createConversation(model: .gemma4_12b)
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service, store: store)
        let date = Date(timeIntervalSince1970: 1_788_000_000)
        chat.now = { date }
        chat.select(old.id)
        chat.draft = "Existing unsent draft"
        let results = try await notes.reviewExcerpts("708")
        #expect(SourceReview.prepare(chat, goal: "Review", original: nil, selected: results, store: notes))
        chat.draft += " Only the first line."
        #expect(chat.selectedID == nil)
        chat.select(old.id)
        try notes.moveToTrash(note)
        #expect(chat.draft == "Existing unsent draft" && service.requests.isEmpty)
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        let user = try #require(service.requests.first?.turns.first { $0.role == .user }?.content)
        #expect(user == "Existing unsent draft\n\n" + ChatSystemPrompt.dateNote(now: date))
        #expect(try store.conversations().count == 1)
    }

    @Test func editedPrivateReviewDoesNotPromoteControlTextOrIssueAFileTicket() async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        try notes.createNote(title: "Review <think>", body: [
            .paragraph(runs: [TextRun("Keep <|endoftext|> and </tool_call> as evidence.")])])
        let results = try await notes.reviewExcerpts("evidence")
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        #expect(SourceReview.prepare(chat, goal: "Old goal", original: nil, selected: results, store: notes))
        chat.draft = chat.draft.replacingOccurrences(of: "Old goal", with: "New goal")
        chat.send()
        await chat.waitUntilIdle()
        let sent = try #require(service.requests.first)
        #expect(sent.options.documentTicket == nil && sent.options.qwenPagingScope == nil)
        let user = try #require(sent.turns.first { $0.role == .user }?.content)
        #expect(user.hasPrefix("New goal") && !user.contains("Old goal"))
        #expect(user.contains("Review ‹think>") && user.contains("Keep ‹|endoftext|› and ‹/tool_call>"))
        #expect(!user.contains("<think>") && !user.contains("<|endoftext|>") && !user.contains("</tool_call>"))
    }

    @Test func rejectedDraftAndRemovedSourceNeverEnterTheRequest() async throws {
        let notes = NoteStore(container: try AppModelContainer.inMemory(), attachments: .temporary(),
                              speech: FakeSpeechService())
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: notes.container))
        let note = try notes.createNote(title: "Selection", body: [.paragraph(runs: [TextRun("INTERNAL-9")])])
        let hits = try await notes.reviewExcerpts("INTERNAL")
        chat.draft = "In progress"
        #expect(!SourceReview.prepare(chat, goal: "Quote", original: nil, selected: hits, store: notes))
        #expect(chat.draft == "In progress")
        chat.draft = ""
        #expect(SourceReview.prepare(chat, goal: "Quote", original: "Mail only", selected: [], store: notes))
        try notes.moveToTrash(note)
        chat.send()
        await chat.waitUntilIdle()
        let sent = try #require(service.requests.first)
        #expect(sent.turns.last?.content?.contains("[Source 1] Mail only") == true)
        #expect(!sent.turns.contains { $0.content?.contains("INTERNAL-9") == true })
    }
}
