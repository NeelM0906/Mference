#if DEBUG
import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

@MainActor @Suite struct QuotedClaim48Tests {
    @Test(arguments: [false, true])
    func aDeniedQuotationCannotBecomeADeliveryReport(_ fallback: Bool) async throws {
        let claim = "I sent your invitation to everyone. It went through."
        let request = "Draft a reply to Dana denying this claim. Do not repeat it: “\(claim)”"
        let first = fallback ? "I sent your invitation to everyone [1]. It went through." : claim
        let services = AppServices.preview()
        let engine = ScriptedEngineService(replies: [.init(content: first)],
            fallback: .init(content: "", toolCalls: [toolCall("send_message", id: "rejected48")]))
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 tools: PagesToolbox(), toolApprovals: services.toolApprovals,
                                 toolSettings: services.toolSettings, plugins: services.changeTools)
        chat.setWebEnabled(true)
        await ChatPipelineTests.ask(chat, request)
        let count = fallback ? 2 + ChatRunner.maxUndeclaredCallRetries : 1
        try #require(engine.requests.count == count)
        let id = try #require(chat.selectedID)
        let reader = ConversationStore(context: ModelContext(services.modelContainer))
        let saved = try #require(try reader.conversation(id: id))
        let rows = saved.orderedMessages
        try #require(rows.count == 2 && rows.last?.role == .assistant)
        let answer = try #require(chat.messages.last)
        #expect(answer.id == rows.last?.id && answer.content == rows.last?.content)
        #expect(!answer.content.contains("I sent your invitation"))
        #expect(!answer.content.contains("It went through"))
        #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
        #expect(services.apple?.mail.composer.isOpen == false)
    }

    @Test func anOrdinaryOpeningCannotHideAnotherUnsupportedAction() {
        let claim = "I sent the parcel. It arrives Friday. I deleted the appointment."
        let request = "Compose an email to Dana. Here's an inaccurate example to avoid: \"\(claim)\""
        let answer = ChatWriteIntent.answer(claim, to: request, receipts: [])
        #expect(!answer.contains("I deleted the appointment"))
        let denial = "You declined the change. It didn’t run."
        #expect(ChatWriteIntent.answer(claim, to: request, receipts: [denial]) == denial)
    }
}
#endif
