import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct ExcerptCitationTests {
    @Test func scopedRetryKeepsLiteralDataAndPastedTextStaysOrdinary() async throws {
        try await exercise()
    }

    @Test func scopedRetryWithEvidenceEnabled() async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await exercise()
        }
    }

    private func exercise() async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        try notes.createNote(title: "Boxes", body: [.paragraph(runs: [TextRun("Use bins [1, 2].")])])
        try notes.createNote(title: "Shelf", body: [.paragraph(runs: [TextRun("Place them at rack[1].")])])
        let boxes = try await notes.reviewExcerpts("bins")
        let shelf = try await notes.reviewExcerpts("rack")
        let selected = [try #require(boxes.first), try #require(shelf.first)]
        let clean = "Bins [1, 2] go to rack[1] [Source 1, Source 2]."
        let raw = clean + " [98]"
        let engine = ScriptedEngineService(fallback: .init(content: raw))
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                 toolSettings: ToolSettings(store: InMemorySettingsStore()))
        try #require(SourceReview.prepare(chat, goal: "Which bins and where?", original: nil,
                                          selected: selected, store: notes))
        let draft = chat.draft
        let revision = notes.revision
        // All four requests have zero tools. Only the prepared question
        // and its retry have a saved picker origin. A retry has no answer map.
        for attempt in 0..<4 {
            if attempt == 2 {
                chat.newChat(isPrivate: true)
                chat.setPermissionMode(.readOnly)
                chat.draft = draft
            }
            if attempt.isMultiple(of: 2) { chat.send() } else { chat.regenerate() }
            await chat.waitUntilIdle()
            try #require(chat.errorMessage == nil && engine.requests.count == attempt + 1)
            try #require(chat.isPrivate && chat.permissionMode == .readOnly && !chat.filesEnabled && !chat.webEnabled)
            let request = engine.requests[attempt]
            #expect(request.options.tools.isEmpty)
            #expect(request.turns.last?.content == draft)
            let reply = try #require(chat.messages.last)
            let expected = attempt < 2 ? clean : raw
            try #require(reply.role == .assistant && reply.finish == .stop)
            #expect(reply.content == expected)
            #expect(reply.citations.isEmpty && reply.steps.isEmpty)
            let displayed = InlineText(citations: reply.citations).attributed(reply.content)
            #expect(String(displayed.characters) == expected)
            #expect(displayed.runs.allSatisfy { $0.link == nil })
            let groups: [[Int]] = attempt == 0 ? [[1, 2]] : []
            #expect(ReviewInspection.groups(reply, in: chat) == groups)
            let id = try #require(chat.selectedID)
            let reader = ConversationStore(context: ModelContext(container))
            let stored = try #require(try reader.conversations().first { $0.id == id })
            #expect(stored.orderedMessages.map(\.role) == [.user, .assistant])
            #expect(stored.orderedMessages.first?.content == draft)
            #expect(stored.orderedMessages.last?.content == expected)
        }
        #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
        #expect(notes.revision == revision)
    }
}
