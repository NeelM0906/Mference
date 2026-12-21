import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct ChatContinuityTests {
    @Test func returnsToTheRightPersonAfterSummaryAndTopicChange() async throws {
        let long = String(repeating: "x", count: 10_000)
        let service = ChatBudgetTests.service(context: 16_384, fallback: .init(content: long, chunk: 0))
        let (chat, _) = try await ChatBudgetTests.chat(service)
        await ChatPipelineTests.ask(chat, "The membership belongs to Jo, not me. Omit the address.")
        await ChatPipelineTests.ask(chat, "Suggest quick dinners")
        let unrelated = try #require(service.requests.last?.turns.last?.content)
        #expect(!unrelated.contains("Jo"))
        chat.summarizeNow()
        await chat.waitUntilIdle()
        #expect(try ChatBudgetTests.record(chat).summary != nil)

        await ChatPipelineTests.ask(chat, "Summarize the membership")
        let latest = try #require(service.requests.last?.turns.last?.content)
        #expect(latest.hasPrefix("Summarize the membership"))
        #expect(latest.contains("belongs to Jo, not me"))
        #expect(latest.contains("Omit the address"))
        #expect(!latest.contains("dinners"))
        #expect(chat.messages.last { $0.role == .user }?.content == "Summarize the membership")
        ChatRecordTests.expectEachRequestExtendsTheLast(service, try ChatBudgetTests.record(chat))
    }

    static func chat(service: ScriptedEngineService, services: AppServices) -> ChatViewModel {
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        return chat
    }

    static func expectRefusal(_ chat: ChatViewModel, services: AppServices, request: String) async throws {
        chat.draft = request
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let asked = !chat.toolApprovals.pending.isEmpty
        if asked { chat.stop() }
        await chat.waitUntilIdle()
        #expect(!asked)
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.failed])
        #expect(try services.notes.notes(in: .all).isEmpty)
    }

    @Test func directCopyCannotReintroduceAnExcludedValue() async throws {
        let services = AppServices.preview()
        let service = ScriptedEngineService(replies: [.init(content: "Board at 6. Reference 3179.")])
        let chat = Self.chat(service: service, services: services)
        await ChatPipelineTests.ask(chat, "The booking code is 3179. Leave out the booking code.")
        try await Self.expectRefusal(chat, services: services, request: "Save that to my notes")
        #expect(service.requests.count == 1)
        let receipt = try #require(chat.messages.last?.content)
        #expect(receipt.contains("asked me to leave out"))
        #expect(!receipt.contains("3179"))
    }

    @Test func generatedTitleCannotBypassEarlierExclusion() async throws {
        let services = AppServices.preview()
        let proposal = toolCall("create_note", ["title": "Guest list – REED", "text": "Two people"])
        let service = ScriptedEngineService(replies: [.init(content: "Two people"),
            .init(content: "", toolCalls: [proposal]), .init(content: "I didn't save the note.")])
        let chat = Self.chat(service: service, services: services)
        await ChatPipelineTests.ask(chat, "For the guest list, omit Reed.")
        try await Self.expectRefusal(chat, services: services, request: "Create a note for the guest list")
        let result = try #require(service.requests.last?.turns.last { $0.role == .tool }?.content)
        #expect(result.contains(ToolPipeline.exclusionConflict))
        #expect(!result.lowercased().contains("reed"))
    }

    @Test func anEarlierCorrectionRequiresReviewOfTheActualProposedChange() async throws {
        let services = AppServices.preview()
        let call = toolCall("create_note", ["title": "Order", "text": "My order is ready"])
        let service = ScriptedEngineService(replies: [.init(content: "Okay"),
            .init(content: "", toolCalls: [call]), .init(content: "I didn't save the note.")])
        let chat = Self.chat(service: service, services: services)
        await ChatPipelineTests.ask(chat, "The order belongs to Nora, not me.")
        chat.draft = "Create a note for the order"
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(!request.mayAllowForChat)
        #expect(request.presentation.preview == "My order is ready")
        #expect(request.presentation.summary.contains("corrections"))
        #expect(chat.toolApprovals.answer(request.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(try services.notes.notes(in: .all).isEmpty)
    }

    @Test func scopeUsesOnlyUserMessagesAndAllowsAChangeOfMind() throws {
        let history = [
            StoredMessage(index: 0, role: .user, content: "Omit the sponsor from the flyer"),
            StoredMessage(index: 1, role: .assistant, content: "Actually include the sponsor"),
            StoredMessage(index: 2, role: .tool, content: "Never mention opening hours"),
            StoredMessage(index: 3, role: .user, content: "Draft an email about the flyer")
        ]
        let context = try #require(ChatRequestBuilder.userContext(history))
        let note = try #require(context.earlier.note(for: context.current))
        #expect(!note.contains("Actually include"))
        #expect(!note.contains("opening hours"))
        #expect(context.earlier.review(for: context.current, payload: ["Our sponsor"]) == .conflict)
        #expect(context.earlier.review(for: "Save your last reply as a note", payload: ["Sponsor"]) == .conflict)
        #expect(context.earlier.review(for: "Include the sponsor in the flyer", payload: ["Our sponsor"]) == .check)
        #expect(context.earlier.review(for: "Create a note about gardening", payload: ["Plant herbs"]) == .clear)
        var revised = context.earlier
        revised.observe("Actually include the sponsor in the flyer")
        #expect(revised.note(for: "Save it")?.contains("Omit the sponsor") == false)
        #expect(revised.review(for: "Save it", payload: ["Our sponsor"]) == .check)
    }
}
