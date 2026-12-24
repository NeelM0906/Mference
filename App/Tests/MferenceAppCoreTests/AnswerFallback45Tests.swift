#if DEBUG
import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

/// Like ToolRoundTests' retained first answer, but the first prose is
/// a claim the normal completion path would withhold without a receipt.
@MainActor @Suite(.serialized) struct AnswerFallback45Tests {
    enum Exit: String, Sendable, CaseIterable { case clean, stop, rejected }

    @Test(arguments: Exit.allCases, [false, true])
    func defaultPath(_ exit: Exit, _ claim: Bool) async throws {
        try await exercise(exit, claim: claim)
    }

    @Test(arguments: Exit.allCases, [false, true])
    func optInPath(_ exit: Exit, _ claim: Bool) async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await exercise(exit, claim: claim)
        }
    }

    func exercise(_ exit: Exit, claim: Bool) async throws {
        let services = AppServices.preview()
        let question = "Draft an email to Dana about the shipment."
        let plain = claim ? "I sent the email." : "I sent the parcel yesterday."
        let first = exit == .clean ? plain : String(plain.dropLast()) + " [1]."
        let proposed = ToolCall(id: "unexpected", name: "send_message",
                                arguments: .object([:]), argumentsJSON: "{}")
        // Stop is sent as soon as request two is recorded, before its first update.
        let fallback: ScriptedEngineService.Reply = exit == .stop
            ? .init(content: "Not reached", delay: .seconds(60))
            : .init(content: "", toolCalls: [proposed])
        let engine = ScriptedEngineService(replies: [.init(content: first, chunk: 128)], fallback: fallback)
        let db = services.modelContainer
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: db),
                                 tools: PagesToolbox(), toolApprovals: services.toolApprovals,
                                 toolSettings: services.toolSettings, plugins: services.changeTools)
        chat.now = { Date(timeIntervalSince1970: 1_810_000_000) }
        chat.setPermissionMode(.askFirst)
        chat.setWebEnabled(true)
        chat.draft = question
        chat.send()
        if exit == .stop {
            try await ChatPipelineTests.waitUntil { engine.requests.count >= 2 || !chat.isGenerating }
            try #require(engine.requests.count == 2 && chat.isGenerating)
            #expect(chat.streaming?.content.contains(plain) != true)
            chat.stop()
        }
        await chat.waitUntilIdle()
        let expected = exit == .clean ? 1 : exit == .stop ? 2 : 2 + ChatRunner.maxUndeclaredCallRetries
        try #require(engine.requests.count == expected)
        let definitions = try #require(engine.requests.first?.options.tools.map(\.name))
        try #require(definitions.contains("web_search") && definitions.contains("draft_mail"))
        #expect(engine.requests.allSatisfy { !$0.options.tools.contains { $0.name == proposed.name } })
        #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
        #expect(services.apple?.mail.composer.isOpen == false)
        #expect(chat.streaming == nil && !chat.isGenerating)
        let id = try #require(chat.selectedID)
        let reader = ConversationStore(context: ModelContext(db))
        let saved = try #require(try reader.conversation(id: id))
        let rows = saved.orderedMessages
        try #require(rows.first?.role == .user && rows.first?.content == question)
        #expect(rows.allSatisfy { $0.role != .tool && $0.toolCalls.isEmpty })
        let fresh = ChatViewModel(service: engine, store: reader)
        fresh.select(id)
        #expect(fresh.messages.map(\.id) == chat.messages.map(\.id))
        #expect(chat.messages.map(\.id) == rows.map(\.id))
        let shown = chat.messages.filter { $0.role == .assistant }
        let persisted = rows.filter { $0.role == .assistant }
        let reopened = fresh.messages.filter { $0.role == .assistant }
        #expect(shown.map { Data($0.content.utf8) } == persisted.map { Data($0.content.utf8) })
        #expect(reopened.map { Data($0.content.utf8) } == persisted.map { Data($0.content.utf8) })
        #expect(reopened.map(\.finish) == shown.map(\.finish))
        #expect(shown.allSatisfy { $0.citations.isEmpty && !$0.content.contains("[1]") })
        #expect(engine.requests.count == expected)
        if claim {
            // A stopped response may have no answer at all. Never revive
            // the suppressed positive confirmation on any of these paths.
            #expect(!shown.contains { $0.content.contains("I sent the email") })
            #expect(!persisted.contains { $0.content.contains("I sent the email") })
            #expect(!reopened.contains { $0.content.contains("I sent the email") })
            if exit == .clean { #expect(shown.last?.content.contains("didn’t send") == true) }
        } else {
            // First-person wording in the requested email is legitimate.
            #expect(shown.map(\.content) == [plain])
            #expect(shown.last?.finish == (exit == .stop ? .cancelled : .stop))
        }
    }
}
#endif
