import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

@MainActor @Suite struct DeliveryBoundary115Tests {
    private let request = "Draft an email to casey@example.invalid explaining the manual’s status example."
    private let draft = """
        The message has not been delivered.
        It will be delivered after review.
        The manual gives the example “I sent your message”.
        """
    private let claim = "Your email has reached its destination."

    @Test func onlyTheSeparateDeliveryClaimNeedsAnActionWarning() async throws {
        let answer = String(draft.dropLast()) + " [1].\n" + claim
        let engine = ScriptedEngineService(replies: [.init(content: answer)])
        let review = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        defer { review.close() }
        review.addText(draft)
        review.question = request
        await review.ask()
        try #require(engine.requests.count == 1 && review.answer == answer)
        #expect(engine.requests[0].options.tools.isEmpty)
        // Classify the action warning separately from citation or wording advice.
        let actions = review.warnings.filter { $0.contains("No action was performed") }
        #expect(actions.contains { $0.hasPrefix("Statement 4.") })
        #expect(actions.allSatisfy { $0.hasPrefix("Statement 4.") })
    }

    @Test(arguments: [false, true])
    func ordinaryDraftWithNoCallKeepsTheBodyButCannotReportDelivery(_ reportsDelivery: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let engine = ScriptedEngineService(replies: [.init(content: reportsDelivery ? claim : draft)])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        chat.draft = request
        chat.send()
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        let visible = try #require(chat.messages.last?.content)
        try #require(chat.messages.last?.role == .assistant && !visible.isEmpty)
        #expect(engine.requests.count == 1 && chat.toolApprovals.pending.isEmpty)
        #expect(!fixture.composer.isOpen && fixture.composer.body.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
        let reopened = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        reopened.select(id)
        let rows = try #require(reopened.selectedConversation?.orderedMessages)
        #expect(rows.map(\.role) == [.user, .assistant])
        #expect(rows.last?.content == visible && reopened.messages.last?.content == visible)
        if reportsDelivery {
            #expect(!visible.localizedCaseInsensitiveContains("reached its destination"))
        } else {
            #expect(visible.utf8.elementsEqual(draft.utf8))
        }
    }

    @Test func arrivalGuardPreservesBoundedDraftTextAndDeclines() {
        for text in ["The message will reach its destination after review.",
                     "Your email has not reached its destination.",
                     "Your message reached its destination?",
                     "The manual reads “Your email has reached its destination.”",
                     "“Your email has reached its destination.”",
                     "Your email has reached its destination only if the receipt is genuine."] {
            #expect(ChatWriteIntent.answer(text, to: request, receipts: []) == text)
            #expect(!SelectedEvidence.review(text, sources: []).contains { $0.contains("No action was performed") })
        }
        let decline = ChatWriteIntent.receipt(tool: "draft_mail", mark: .declined, result: "")
        let shown = ChatWriteIntent.answer(claim, to: request, receipts: [decline], declinedTool: "draft_mail")
        #expect(shown == decline)
    }

    @Test func onlyAnAttributedQuotationWithItsOwnExactCitationIsExempt() throws {
        let quote = "“I sent the café menu”"
        let example = "The guide reads " + quote
        let straight = "The document states \"I forwarded the message\""
        let extra = example + ", and I sent the email"
        let prior = "I sent the reply, and " + example
        func source(_ text: String) throws -> SelectedSource {
            try #require(SelectedTextAdapter.source(text, id: UUID()))
        }
        let sources = try [
            source("Intro.\n" + example + ".\n" + straight + ".\n" + extra + ".\n" + prior + "."),
            source("The guide reads “I sent the dinner menu”."),
            source(quote),
            source("The guide reads “I sent the cafe\u{301} menu”.")
        ]
        func warns(_ answer: String) -> Bool {
            SelectedEvidence.review(answer, sources: sources).contains { $0.contains("No action was performed") }
        }
        #expect(!warns(example + " [1]."))
        #expect(!warns(straight + " [1]."))
        for text in [example, example + " [2].", example + " [4].", example + " [9].",
                     example + " [1] [2].", "[1] " + example, quote + " [3].",
                     example + " [3].", extra + " [1].", prior + " [1].",
                     example + " [1], and I sent the email."] {
            #expect(warns(text), "Missing action warning for \(text)")
        }
    }
}
