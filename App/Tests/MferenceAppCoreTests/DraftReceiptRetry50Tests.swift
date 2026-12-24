import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct DraftReceiptRetry50Tests {
    enum Scenario: CaseIterable, Sendable { case approved, declined, denied, mixed, failedRetry }

    @Test(arguments: Scenario.allCases)
    func aRewriteMustReportTheReviewedDraftOutcome(_ scenario: Scenario) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let call = toolCall("draft_mail", ["to": "original@example.invalid", "subject": "Labels",
                                           "body": "Are the labels ready?"], id: "draft50")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [call]), .init(content: "Done.")
        ])
        let (initial, container) = try ChatPipelineTests.viewModel(service, plugins: fixture.plugins)
        let approved = scenario == .approved || scenario == .mixed
        let request = scenario == .mixed
            ? "Draft an email to Jules about labels and calculate six times seven."
            : "Draft an email to Jules about labels."
        initial.setPermissionMode(scenario == .denied ? .readOnly : .allowChanges)
        initial.draft = request
        initial.send()
        try await ChatPipelineTests.waitUntil { !initial.isGenerating || !initial.toolApprovals.pending.isEmpty }
        let id = try #require(initial.selectedID)
        if scenario != .denied {
            let card = try #require(initial.toolApprovals.current(for: id))
            try #require(!card.mayAllowForChat && card.presentation.summary.contains("original@example.invalid"))
            try #require(card.presentation.preview == "Are the labels ready?" && !fixture.composer.isOpen)
            try #require(initial.toolApprovals.answer(card.id, with: approved ? .approveOnce : .decline))
            #expect(!initial.toolApprovals.answer(card.id, with: .approveOnce))
        } else {
            try #require(initial.toolApprovals.pending.isEmpty)
        }
        await initial.waitUntilIdle()
        let receipt = approved ? "I prepared a draft. I didn’t send it." : scenario == .denied
            ? "The change wasn’t confirmed. Check the action details before retrying."
            : "You declined the change. It didn’t run."
        try #require(initial.messages.last?.content == receipt)
        try #require(fixture.composer.isOpen == approved)
        let original = try #require(initial.selectedConversation?.orderedMessages.last { $0.role == .tool })
        try #require(original.finishRawValue == ChatAction.settled.rawValue)
        let resultID = original.id
        let originalText = original.content
        let answerID = try #require(initial.messages.last?.id)

        // Mail may now contain edits or an entirely unrelated new draft.
        fixture.composer.open()
        fixture.composer.to = "changed@example.invalid"
        fixture.composer.subject = "My revised subject"
        fixture.composer.body = "My edits"
        let replacement = scenario == .mixed ? "Six times seven is 42."
            : approved ? receipt : "A draft for changed@example.invalid is waiting in Mail."
        let retry = ScriptedEngineService(replies: [
            scenario == .failedRetry ? .init(content: "", error: .busy) : .init(content: replacement)
        ])
        let chat = ChatViewModel(service: retry, store: ConversationStore(container: container), plugins: fixture.plugins)
        chat.select(id)
        let unsent = "Draft an email to later@example.invalid about deliveries."
        chat.draft = unsent
        chat.regenerate()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        if !chat.toolApprovals.pending.isEmpty {
            Issue.record("A rewrite must never reopen approval.")
            chat.stop()
        }
        await chat.waitUntilIdle()
        #expect(retry.requests.count == 1)
        #expect(chat.draft == unsent)
        #expect(retry.requests.first?.turns.contains { $0.content?.contains(unsent) == true } == false)
        let expected = scenario == .mixed ? replacement + "\n\n" + receipt : receipt
        #expect(chat.messages.last?.content == expected)
        if scenario == .failedRetry { #expect(chat.messages.last?.id == answerID) }
        let again = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                  plugins: fixture.plugins)
        again.select(id)
        #expect(again.messages.last?.content == expected)
        let results = try #require(again.selectedConversation?.orderedMessages.filter { $0.role == .tool })
        #expect(results.map(\.id) == [resultID])
        #expect(results.first?.content == originalText)
        #expect(fixture.composer.to == "changed@example.invalid")
        #expect(fixture.composer.subject == "My revised subject")
        #expect(fixture.composer.body == "My edits")
        #expect(await fixture.sender.sent.isEmpty)
    }
}
