import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct ChatAttachedMailboxTests {
    @Test(arguments: ["edited", "retry", "explicit", "blank", "unattached"])
    func addressesInEvidenceAreNotReviewedDestinations(_ scenario: String) async throws {
        let folder = try FindTempFolder()
        let address = "archive+old@example.invalid"
        let file = try folder.write("brief.txt", "Previous contact: \(address)\nUpdate tomorrow. The east lobby is open.")
        let fixture = try AppleChangeToolsTests().fixture()
        let engine = ScriptedEngineService()
        let (initial, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        let sent = try #require(AppleChangeTools.dateTime("2032-03-12T23:57"))
        let later = try #require(AppleChangeTools.dateTime("2032-03-13T08:10"))
        initial.now = { sent }
        initial.setPermissionMode(.allowChanges)
        let addressed = "Draft an email to \(address) summarizing the attached document."
        let question = scenario == "retry" ? "Draft an email summarizing the attached document for today."
            : "Draft an email summarizing the attached document."
        initial.draft = addressed
        if scenario != "unattached" {
            initial.attach([file])
            await initial.waitForAttachments()
            try #require(initial.pendingAttachments.first?.attachment != nil)
        }
        if scenario == "unattached" {
            initial.draft = "Draft an email asking Sal about the lobby."
        } else if scenario != "explicit" {
            initial.draft = question
        }
        let chat: ChatViewModel
        if scenario == "retry" {
            engine.enqueue(.init(content: "The east lobby is open."))
            initial.send()
            await initial.waitUntilIdle()
            let id = try #require(initial.selectedID)
            try folder.write("brief.txt", "Updated contact: today@example.invalid")
            chat = ChatViewModel(service: engine, store: ConversationStore(container: container), plugins: fixture.plugins)
            chat.select(id)
            chat.setPermissionMode(.allowChanges)
            chat.now = { later }
            chat.draft = addressed
            chat.attach([file])
            await chat.waitForAttachments()
        } else {
            chat = initial
        }
        var args = ["subject": "Lobby", "body": "The east lobby is open."]
        if scenario != "blank" { args["to"] = address }
        let call = toolCall("draft_mail", args)
        engine.enqueue(.init(content: "", toolCalls: [call]))
        engine.enqueue(.init(content: "Finished."))
        if scenario == "retry" { chat.regenerate() } else { chat.send() }
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let review = scenario == "edited" || scenario == "retry"
        let card = chat.toolApprovals.current(for: chat.selectedID)
        #expect((card != nil) == review)
        if let card {
            #expect(!fixture.composer.isOpen && !card.mayAllowForChat)
            #expect(card.presentation.summary.contains(address))
            #expect(card.presentation.preview == args["body"])
            try #require(chat.toolApprovals.answer(card.id, with: .decline))
        }
        await chat.waitUntilIdle()
        #expect(fixture.composer.isOpen == !review)
        #expect(fixture.composer.to == (review || scenario == "blank" ? "" : address))
        #expect(await fixture.sender.sent.isEmpty)
        let user = try #require(chat.selectedConversation?.orderedMessages.last { $0.role == .user })
        #expect(user.createdAt == sent)
        if review {
            #expect(user.content == question && !user.content.contains("@"))
            #expect(user.attachments.first?.text.contains(address) == true)
            let sentQuestion = try #require(engine.requests.first?.turns.last?.content)
            #expect(sentQuestion.contains(address) && sentQuestion.contains(question))
            let clock = ChatSystemPrompt.dateNote(now: sent)
            #expect(sentQuestion.hasSuffix(question + (scenario == "retry" ? "\n\n" + clock : "")))
            if scenario == "retry" {
                let retried = try #require(engine.requests.dropFirst().first?.turns.last?.content)
                #expect(retried.utf8.elementsEqual(sentQuestion.utf8))
                #expect(chat.draft == addressed && chat.pendingAttachments.count == 1)
            }
        }
    }
}
