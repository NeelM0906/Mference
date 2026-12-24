import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

/// A trap for unexpected execution. This test has no network or device tools.
private struct RefusalReplayToolbox: ChatToolbox, ChatToolboxProvider {
    func systemPrompt(now: Date) -> String? { "Use only supplied evidence." }
    var definitions: [ToolDefinition] { ArgumentToolbox().definitions }
    func run(_ call: ToolCall) async -> ToolOutcome {
        Issue.record("Unexpected invocation of \(call.id)")
        return ToolOutcome(content: "Unexpected execution")
    }
    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

@MainActor
@Suite struct ProposalRefusalReplayTests {
    private static let answer = "The supplied page says blue. I could not verify the date."

    private func replay(_ calls: [ToolCall], _ slot: AppModel) async throws -> [ChatTurn] {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: calls), .init(content: Self.answer),
        ])
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 tools: RefusalReplayToolbox(), defaultModel: { slot })
        ToolRoundTests.start(chat, "The supplied page says blue. Which color and what date?")
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == nil)
        try #require(service.requests.count == 2)
        #expect(service.requests.allSatisfy { $0.model == slot })
        #expect(service.requests[0].options.tools.map(\.name) == ["web_search"])
        #expect(service.requests[0].options.tools == service.requests[1].options.tools)
        #expect(chat.messages.last?.content == Self.answer)
        #expect(chat.chatStats?.last?.toolCalls == 0)
        let turns = service.requests[1].turns
        #expect(turns.contains { $0.role == .user && $0.content?.contains("page says blue") == true })
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.flatMap(\.toolCalls).map(\.id) == turns.flatMap(\.toolCalls).map(\.id))
        #expect(stored.filter { $0.role == .tool }.map(\.toolCallID)
                == turns.filter { $0.role == .tool }.map(\.toolCallID))
        return turns
    }

    @Test(arguments: [AppModel.minicpm5_15b, AppModel.swiftQwen4])
    func refusedArgumentsHaveOrderedFailureResults(_ slot: AppModel) async throws {
        let empty = ToolCall(id: "call-z", name: "web_search",
                             arguments: .object([:]), argumentsJSON: "{}")
        let wrong = ToolCall(id: "call-a", name: "web_search",
                             arguments: .object(["query": .integer(5)]), argumentsJSON: #"{"query":5}"#)
        let turns = try await replay([empty, wrong], slot)
        let proposed = turns.flatMap(\.toolCalls)
        #expect(proposed.map(\.id) == ["call-z", "call-a"])
        #expect(proposed.map(\.arguments) == [empty.arguments, wrong.arguments])
        let results = ToolRoundTests.answerToolTurns(turns)
        try #require(results.count == 2)
        #expect(results.map(\.toolCallID) == ["call-z", "call-a"])
        #expect(results.map(\.toolName) == ["web_search", "web_search"])
        #expect(results[0].content?.hasPrefix("web_search was not run: \"query\" is required.") == true)
        #expect(results[1].content?.hasPrefix("web_search was not run: \"query\" must be a string.") == true)
    }

    @Test(arguments: [AppModel.minicpm5_15b, AppModel.swiftQwen4])
    func rejectedBatchDoesNotExecuteItsFirstStreamedCall(_ slot: AppModel) async throws {
        let first = ToolRoundTests.search("zulu")
        let missing = ToolCall(id: "call-a", name: "unlisted",
                               arguments: .object([:]), argumentsJSON: "{}")
        let turns = try await replay([first, missing], slot)
        #expect(turns.flatMap(\.toolCalls).isEmpty)
        #expect(turns.allSatisfy { $0.role != .tool })
        let note = ChatRunner.toolUnavailableNote(named: "unlisted")
        #expect(turns.contains { $0.content?.contains(note) == true })
    }
}
