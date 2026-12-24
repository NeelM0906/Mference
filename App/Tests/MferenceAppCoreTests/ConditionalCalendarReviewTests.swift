import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct ConditionalCalendarReviewTests {
    @Test(arguments: ["If the studio agrees, create an event for Thursday at 15:00",
                      "Create an event for Thursday at 15:00 only if the studio agrees",
                      "Create an event for Thursday at 15:00 unless the studio says no"])
    func aMatchingTimeCannotAuthorizeConditionalWork(_ prompt: String) async throws {
        let services = AppServices.preview()
        let call = ChatChangeToolsTests.calls()[0]
        let (chat, _) = ChatChangeToolsTests.chat(services, mode: .allowChanges, calls: [call])
        #expect(ChatWriteIntent.evaluate(prompt, call: call, copyingReply: false) == .confirm)
        chat.draft = prompt
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(card.toolName == "create_event" && !card.mayAllowForChat)
        try #require(chat.toolApprovals.answer(card.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.declined])
        #expect(chat.toolApprovals.grants.isEmpty)
    }
}
