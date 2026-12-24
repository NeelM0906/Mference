#if DEBUG
import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

// Reuse 89's receipt, partial and cancellation assertions with the sealed flags.
extension AnswerFallbackControls46Tests {
    @Test(arguments: Decision.allCases)
    func scopedA2Receipt(_ decision: Decision) async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await AnswerEvidence.$scopedCorrection.withValue(true) {
                try await aRealOutcomeOutranksTheEarlierClaimOnStop(decision)
            }
        }
    }

    @Test func scopedA2Partial() async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await AnswerEvidence.$scopedCorrection.withValue(true) {
                try await newerPartialAnswerSurvivesAnInterruptedSecondRound()
            }
        }
    }

    @Test(arguments: [false, true])
    func scopedA2Empty(_ markerOnly: Bool) async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await AnswerEvidence.$scopedCorrection.withValue(true) {
                try await stopWithoutUsableTextAddsNoAnswerOrReceipt(markerOnly)
            }
        }
    }
}

private struct FallbackPage: ChatToolbox, ChatToolboxProvider {
    let typed: Bool
    var definitions: [ToolDefinition] { StubToolbox().definitions }
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
    func webUsageChanged(enabled: Bool) {}
    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func systemPrompt(now: Date) -> String? { nil }

    func run(_ call: ToolCall) async -> ToolOutcome {
        #expect(AnswerEvidence.enabled && AnswerEvidence.scopedCorrection)
        let url = URL(string: "https://review.invalid/ledger")!
        let page = ReadablePage(url: url, title: "Ledger", text: "Tern — Bin code: V13", isTruncated: false)
        // Deliberately use a local number different from the app's first number.
        let source = ChatCitation(number: 8, url: url, title: "Ledger", isRead: true)
        var outcome = ToolOutcome(content: "[8] " + page.text, steps: [.readPage(url, title: page.title)],
                                  citations: [source])
        if typed { outcome.webReads = [page] }
        return outcome
    }
}

@MainActor @Suite(.serialized) struct AnswerFallbackA2OwnershipTests {
    @Test(arguments: [false, true], [false, true])
    func readAfterDiscard(_ typed: Bool, _ interrupted: Bool) async throws {
        let call = ChatPipelineTests.search("review", query: "ledger")
        let first = "The first answer has no source [8]."
        let next = "Tern’s bin code is V12 [1]."
        let engine = ScriptedEngineService(replies: [
            .init(content: first), .init(content: "", toolCalls: [call]),
            .init(content: next, chunk: 3, error: interrupted ? .generationFailed("Scripted interruption") : nil)
        ])
        let (chat, db) = try ChatPipelineTests.viewModel(engine, tools: FallbackPage(typed: typed))
        chat.newChat(isPrivate: true)
        chat.setPermissionMode(.readOnly)
        chat.setWebEnabled(true)
        await AnswerEvidence.$enabled.withValue(true) {
            await AnswerEvidence.$scopedCorrection.withValue(true) {
                await ChatPipelineTests.ask(chat, "Check the bin code in the warehouse ledger.")
            }
        }
        let requests = engine.requests
        try #require(requests.count == 3)
        #expect(requests.allSatisfy { $0.options.thinking == nil })
        #expect(requests.flatMap(\.turns).allSatisfy { $0.content?.contains(first) != true })
        #expect(requests[2].turns.flatMap(\.toolCalls) == [call])
        #expect(requests[2].turns.last?.role == .tool)
        #expect(requests[2].turns.last?.content?.contains("[1] Tern — Bin code: V13") == true)
        let rows = try ChatViewModelTests.storedMessages(db)
        let results = rows.filter { $0.role == .tool }
        try #require(results.count == 1 && results[0].toolCallID == call.id)
        let id = try #require(chat.selectedID)
        #expect(chat.chatRecords[id]?.toolResult(at: results[0].index) == .done)
        #expect(results[0].citations.map(\.number) == [1])
        #expect(results[0].citations.first?.isRead == true)
        #expect(rows.allSatisfy { !$0.content.contains(first) })
        let shown = try #require(chat.messages.last)
        let saved = try #require(rows.last)
        let notice = "\n\nSource check — I couldn’t match the stated code to source 1. Treat it as unconfirmed."
        let expected = typed && !interrupted ? next + notice : next
        #expect(shown.content == expected && saved.content == expected)
        #expect(shown.finish == (interrupted ? .failed : .stop))
        #expect(saved.finish == shown.finish && saved.id == shown.id)
        #expect(shown.citations == saved.citations && shown.citations == results[0].citations)
        #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
    }
}
#endif
