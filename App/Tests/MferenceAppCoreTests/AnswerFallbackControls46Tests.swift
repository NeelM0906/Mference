#if DEBUG
import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

/// Controls for the no-receipt fallback. All services are synthetic.
@MainActor @Suite(.serialized) struct AnswerFallbackControls46Tests {
    private let question = "Draft an email to dana@example.invalid about the shipment."
    private let held = "I sent the email [1]."

    private func start(_ engine: ScriptedEngineService, services: AppServices,
                       mode: ToolPermissionMode = .askFirst) -> ChatViewModel {
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 tools: PagesToolbox(), toolApprovals: services.toolApprovals,
                                 toolSettings: services.toolSettings, plugins: services.changeTools)
        chat.now = { Date(timeIntervalSince1970: 1_810_000_000) }
        chat.setPermissionMode(mode)
        chat.setWebEnabled(true)
        chat.draft = question
        chat.send()
        return chat
    }

    private func saved(_ chat: ChatViewModel) throws -> [StoredMessage] {
        let id = try #require(chat.selectedID)
        let reader = ConversationStore(context: ModelContext(chat.store.container))
        let rows = try #require(try reader.conversation(id: id)).orderedMessages
        let visible = ChatMessageItem.items(from: rows)
        #expect(visible.map(\.id) == chat.messages.map(\.id))
        #expect(visible.map { Data($0.content.utf8) } == chat.messages.map { Data($0.content.utf8) })
        #expect(visible.map(\.finish) == chat.messages.map(\.finish))
        #expect(!chat.isGenerating && chat.streaming == nil)
        #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
        return rows
    }

    enum Decision: String, CaseIterable, Sendable { case draft, decline, readOnly }

    @Test(arguments: Decision.allCases)
    func aRealOutcomeOutranksTheEarlierClaimOnStop(_ decision: Decision) async throws {
        let services = AppServices.preview()
        let composer = try #require(services.apple?.mail.composer)
        let call = toolCall("draft_mail", ["to": "dana@example.invalid", "subject": "Shipment",
                                          "body": "Could you confirm the pickup time?"], id: "draft46")
        let engine = ScriptedEngineService(replies: [
            .init(content: held, chunk: 128), .init(content: "", toolCalls: [call]),
            .init(content: "Not reached", delay: .seconds(60))
        ])
        let chat = start(engine, services: services, mode: decision == .readOnly ? .readOnly : .askFirst)
        if decision != .readOnly {
            try await ChatPipelineTests.waitUntil {
                !chat.toolApprovals.pending.isEmpty || engine.requests.count > 2 || !chat.isGenerating
            }
            let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
            try #require(card.toolName == "draft_mail" && !composer.isOpen)
            let choice: ToolApprovalAnswer = decision == .draft ? .approveOnce : .decline
            try #require(chat.toolApprovals.answer(card.id, with: choice))
        }
        try await ChatPipelineTests.waitUntil { engine.requests.count >= 3 || !chat.isGenerating }
        try #require(chat.isGenerating && engine.requests.count == 3)
        chat.stop()
        await chat.waitUntilIdle()
        let rows = try saved(chat)
        let mark: ToolResultMark = decision == .draft ? .done : decision == .decline ? .declined : .failed
        let result = rows.filter { $0.role == .tool }
        try #require(result.count == 1 && result[0].toolCallID == call.id)
        #expect(try ChatChangeToolsTests.marks(chat, services) == [mark])
        #expect(chat.messages.last?.finish == .cancelled)
        let expected: String = switch decision {
        case .draft: "I prepared a draft. I didn’t send it."
        case .decline: "You declined the change. It didn’t run."
        case .readOnly: "The change wasn’t confirmed. Check the action details before retrying."
        }
        #expect(chat.messages.last?.content == expected)
        #expect(composer.isOpen == (decision == .draft))
        #expect(composer.sendState == .idle)
        if decision == .draft { #expect(composer.subject == "Shipment") }
        #expect(engine.requests.count == 3)
    }

    @Test func newerPartialAnswerSurvivesAnInterruptedSecondRound() async throws {
        let services = AppServices.preview()
        let newer = "Hi Dana,\n\nCould you check the pickup time?"
        let engine = ScriptedEngineService(replies: [
            .init(content: held, chunk: 128),
            .init(content: newer, chunk: 3, error: .generationFailed("Scripted interruption"))
        ])
        let chat = start(engine, services: services)
        await chat.waitUntilIdle()
        let rows = try saved(chat)
        try #require(engine.requests.count == 2 && rows.count == 2)
        #expect(rows.last?.content == newer && chat.messages.last?.finish == .failed)
        #expect(chat.canRetryAfterError)
        #expect(services.apple?.mail.composer.isOpen == false)
    }

    @Test(arguments: [false, true])
    func stopWithoutUsableTextAddsNoAnswerOrReceipt(_ markerOnly: Bool) async throws {
        let services = AppServices.preview()
        let count = markerOnly ? 2 : 1
        let engine = ScriptedEngineService(replies: markerOnly ? [.init(content: "[1]")] : [],
                                           fallback: .init(content: held, delay: .seconds(60)))
        let chat = start(engine, services: services)
        try await ChatPipelineTests.waitUntil { engine.requests.count >= count || !chat.isGenerating }
        try #require(chat.isGenerating && engine.requests.count == count)
        chat.stop()
        await chat.waitUntilIdle()
        let rows = try saved(chat)
        #expect(rows.count == 1 && rows.first?.role == .user && rows.first?.content == question)
        #expect(chat.messages.count == 1 && chat.errorMessage == nil && !chat.canRetryAfterError)
        #expect(services.apple?.mail.composer.isOpen == false)
    }
}
#endif
