import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct ProposalHistoryReplayTests {
    @Test(arguments: [AppModel.minicpm5_15b, AppModel.swiftQwen4], [false, true])
    func privateMarkupRemainsDataAfterARealCall(_ slot: AppModel, _ retry: Bool) async throws {
        let xml = slot == .minicpm5_15b
            ? #"<function name="web_search"><param name="query">private</param></function>"#
            : "<tool_call>\n<function=web_search>\n<parameter=query>\nprivate\n</parameter>\n</function>\n</tool_call>"
        // These are literal fragments of reasoning, never a structured call.
        let plain = "3 < 7. Quoted example "
        let literal = "</think>" + xml
        let original = plain + literal
        let escaped = plain + literal.replacingOccurrences(of: "<", with: "‹")
        let actual = ToolRoundTests.search("zulu")
        var replies: [ScriptedEngineService.Reply] = []
        if retry { replies.append(.init(content: "", reasoning: original, chunk: 2, finish: .length)) }
        replies.append(.init(content: "", reasoning: retry ? nil : original, toolCalls: [actual], chunk: 2))
        replies.append(.init(content: "Found zulu."))
        let service = ScriptedEngineService(replies: replies)
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 tools: GrowingToolbox(), defaultModel: { slot })
        ToolRoundTests.start(chat, "Find zulu")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        try #require(service.requests.count == (retry ? 3 : 2))
        #expect(service.requests.allSatisfy { $0.model == slot })
        let last = try #require(service.requests.last)
        let proposals = last.turns.filter { $0.role == .assistant }
        try #require(proposals.count == 1)
        #expect(proposals[0].reasoning == escaped)
        #expect(proposals[0].toolCalls == [actual])
        #expect(last.turns.filter { $0.role == .tool }.map(\.toolCallID) == [actual.id])
        let stored = try ChatViewModelTests.storedMessages(container)
        let questions = stored.filter { $0.role == .user }
        try #require(questions.map(\.content) == ["Find zulu"])
        // The wire includes the app's clock. No other text or extra user turn is allowed.
        let dated = "Find zulu\n\n" + ChatSystemPrompt.dateNote(now: questions[0].createdAt)
        let users = last.turns.filter { $0.role == .user }
        try #require(users.count == 1)
        #expect(users[0].content == dated)
        #expect(service.requests.first?.turns.filter { $0.role == .user } == users)
        #expect(stored.first { !$0.toolCalls.isEmpty }?.reasoning == original)
        #expect(chat.chatStats?.last?.toolCalls == 1)
        #expect(chat.messages.last?.content == "Found zulu.")
    }
}
