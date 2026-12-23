import Foundation
import Testing
@testable import MferenceAppCore

@MainActor
@Suite struct ReviewedItemTitleTests {
    @Test func twoApprovedLocalRecordsAreIdentifiableInReceiptOrder() async throws {
        let answer = try await run()
        #expect(answer.contains("Note title — “Port inventory”\nReminder title — “Collect keys”"))
    }

    @Test func neitherGrantNorPartialOutcomeReleasesTitles() async throws {
        for answer in [try await run(automatic: true), try await run(decline: true)] {
            #expect(!answer.contains("Port inventory") && !answer.contains("Collect keys"))
        }
    }

    @Test func markupIsNotAPlainItemTitle() async throws {
        let answer = try await run(title: "Shelf [2] **sent**")
        #expect(!answer.contains("[2]") && !answer.contains("**sent**"))
    }

    private func run(automatic: Bool = false, decline: Bool = false,
                     title: String = "Collect keys") async throws -> String {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let note = toolCall("create_note", ["title": "Port inventory", "text": "Private manifest"], id: "n")
        let item = toolCall("add_reminder", ["title": title], id: "r")
        let (chat, service) = ChatChangeToolsTests.chat(services, mode: automatic ? .allowChanges : .askFirst,
                                                      calls: [note, item])
        chat.draft = "Create a note and add a reminder."
        chat.send()
        if !automatic {
            for call in [note, item] {
                try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
                let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
                try #require(card.toolName == call.name)
                try #require(card.presentation.summary.contains(call.name == note.name ? "Port inventory" : title))
                let deny = decline && call.name == item.name
                try #require(chat.toolApprovals.answer(card.id, with: deny ? .decline : .approveOnce))
            }
        }
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        try #require(chat.toolApprovals.pending.isEmpty)
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2)
        try #require(try services.notes.notes(in: .all).map(\.title) == ["Port inventory"])
        try #require(apple.calendar.todos.count == (decline ? 0 : 1))
        let answer = try #require(chat.messages.last?.content)
        #expect(answer.contains("I created a note in Notes."))
        #expect(answer.contains(decline ? "You declined the change." : "I added a reminder to To-dos."))
        #expect(!answer.contains("Private manifest"))
        return answer
    }
}
