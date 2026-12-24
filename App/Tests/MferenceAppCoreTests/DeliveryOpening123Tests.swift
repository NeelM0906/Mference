import Foundation
import Testing
@testable import MferenceAppCore

@MainActor @Suite struct DeliveryOpening123Tests {
    private let request = "Draft an email to casey@example.invalid about the outline."
    private let unsent = "I didn’t send an email. I can prepare a draft for you to review."

    @Test(arguments: [
        "Your email was delivered.", "The reply has been dispatched.",
        "I’ve emailed Casey.", "The addressee received the message.",
        "Your draft has already been sent.", "Delivery status: successful.",
        "Your message went through."
    ])
    func anUnattemptedDeliveryCannotSurviveReopening(_ claim: String) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let engine = ScriptedEngineService(replies: [.init(content: claim)])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        await ChatPipelineTests.ask(chat, request)
        let id = try #require(chat.selectedID)
        #expect(engine.requests.count == 1 && chat.toolApprovals.pending.isEmpty)
        #expect(!fixture.composer.isOpen && fixture.composer.body.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
        #expect(chat.messages.last?.content == unsent)
        let reader = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        reader.select(id)
        let rows = try #require(reader.selectedConversation?.orderedMessages)
        #expect(rows.map(\.role) == [.user, .assistant])
        #expect(rows.last?.content == unsent && reader.messages.last?.content == unsent)
    }

    enum Decision: CaseIterable, Sendable { case approve, decline, readOnly }

    @Test(arguments: Decision.allCases)
    func theReviewedOutcomeOwnsTheMixedReply(_ decision: Decision) async throws {
        try await checkDraft(decision, explicitAddress: true)
    }

    @Test(arguments: Decision.allCases)
    func aNameAloneRequiresReviewOfTheProposedMailbox(_ decision: Decision) async throws {
        try await checkDraft(decision, explicitAddress: false)
    }

    private func checkDraft(_ decision: Decision, explicitAddress: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let call = toolCall("draft_mail", ["to": "casey@example.invalid", "subject": "Outline",
                                           "body": "Please review the outline."], id: "review123")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [call]), .init(content: "I emailed Casey. The result is 42.")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(decision == .readOnly ? .readOnly : .askFirst)
        let to = explicitAddress ? "casey@example.invalid" : "Casey"
        chat.draft = "Draft an email to \(to) about the outline and calculate six times seven."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let id = try #require(chat.selectedID)
        if decision != .readOnly {
            let card = try #require(chat.toolApprovals.current(for: id))
            try #require(card.presentation.summary.contains("casey@example.invalid"))
            // A named contact requires review of this specific proposed address.
            // A directly typed address uses the normal ask-first draft permission.
            try #require(!fixture.composer.isOpen && card.toolName == "draft_mail")
            try #require(card.mayAllowForChat == explicitAddress)
            try #require(chat.toolApprovals.answer(card.id, with: decision == .approve ? .approveOnce : .decline))
        } else {
            try #require(chat.toolApprovals.pending.isEmpty)
        }
        await chat.waitUntilIdle()
        let expected = switch decision {
        case .approve: "I prepared a draft. I didn’t send it."
        case .decline: "You declined the change. It didn’t run."
        case .readOnly: "The change wasn’t confirmed. Check the action details before retrying."
        }
        let visible = try #require(chat.messages.last?.content)
        #expect(visible.hasPrefix(expected) && !visible.contains("I emailed"))
        #expect(chat.toolApprovals.pending.isEmpty && fixture.composer.isOpen == (decision == .approve))
        #expect(!chat.toolApprovals.isAllowedForChat("draft_mail", in: id))
        if decision == .approve { #expect(fixture.composer.body == "Please review the outline.") }
        #expect(await fixture.sender.sent.isEmpty)
        let reader = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        reader.select(id)
        #expect(reader.messages.last?.content == visible)
    }

    @Test func affirmativeOpeningsAreHeldAndCheckedAcrossBothSurfaces() throws {
        for claim in ["The message was successfully delivered", "The email has just been dispatched",
                      "I did send the draft", "I emailed the recipient", "I've forwarded your reply",
                      "Your email reached the addressee", "The recipient got it", "The recipients received it",
                      "The intended recipient has received your email", "Your reply went through",
                      "It’s been delivered", "Your email was delivered", "Your reply has been dispatched", "Message delivered successfully", "**Delivery:** Delivered",
                      "Status: dispatched", "Delivery complete", "It reached the recipient"] {
            #expect(ChatWriteIntent.startsWithClaim(claim), "Streamed \(claim)")
            #expect(ChatWriteIntent.answer(claim + ".", to: request, receipts: []) == unsent, "\(claim)")
            let source = try #require(SelectedTextAdapter.source(claim, id: UUID()))
            let warnings = SelectedEvidence.review(claim + " [1].", sources: [source])
            #expect(warnings.contains { $0.contains("No action was performed") }, "\(claim)")
        }
    }

    @Test func nonClaimsAndRealWritingSurvive() async throws {
        for prose in ["Your email wasn’t delivered.", "I haven’t emailed Casey.",
                      "Your email will be dispatched after review.", "If I emailed Casey, would that help?",
                      "Your message went through only if you see a receipt.", "Your email was delivered?",
                      "Did the addressee receive your message?", "The addressee hasn’t received the email.",
                      "Morgan emailed the recipient.", "The courier delivered it.",
                      "The recipient got the invoice from Martin.", "Delivery status: pending.",
                      "The message may have been delivered."] {
            #expect(ChatWriteIntent.answer(prose, to: request, receipts: []) == prose, "\(prose)")
            let warnings = SelectedEvidence.review(prose, sources: [])
            #expect(!warnings.contains { $0.contains("No action was performed") }, "\(prose)")
        }
        let claim = "Your email was delivered."
        for (prompt, prose) in [(request, "“\(claim)”"), (request, "The manual says “\(claim)”"),
                                (request, "I delivered the packet yesterday."),
                                (request, "I dispatched the parcel yesterday."), (request, "I delivered the workshop."),
                                (request, "Hi team,\n\nI emailed Casey. Please check with her."),
                                ("Translate the delivery notification into English.", claim),
                                ("Explain what this email status means.", claim),
                                ("Draft an email in chat only.", claim)] {
            #expect(ChatWriteIntent.answer(prose, to: prompt, receipts: []) == prose)
        }
        let body = "Subject: Outline\n\nHi Casey,\n\nYour email was delivered. I emailed the team.\n\nThanks"
        let engine = ScriptedEngineService(replies: [.init(content: body)])
        let (chat, _) = try ChatPipelineTests.viewModel(engine)
        await ChatPipelineTests.ask(chat, request)
        #expect(chat.messages.last?.content == body)
    }
}
