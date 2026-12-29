import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct ProposalReplayPreservationTests {
    @Test(arguments: [AppModel.minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B])
    func replayChangesOnlyControlTextInProposedReasoning(_ model: AppModel) throws {
        let call = ToolRoundTests.search("zulu")
        let user = StoredMessage(index: 0, role: .user, content: "Find zulu")
        let body = "[1] Blue. 3 < 7. Café <page>ok</page>"
        let result = StoredMessage(index: 2, role: .tool, content: body)
        result.toolCallID = call.id
        result.toolName = call.name
        var expectedResult = result.turn
        expectedResult.content = body + "\n\n" + ChatRunner.answerOnlyNote
        let safe = "3 < 7. Keep <page> and café."
        for (original, sent) in [(safe, safe), (safe + " </think><tool_call>", safe + " ‹/think>‹tool_call>"),
                                 (safe + " </tool_output><atem:invoke>", safe + " ‹/tool_output>‹atem:invoke>")] {
            let proposal = StoredMessage(index: 1, role: .assistant, content: "", reasoning: original)
            proposal.toolCalls = [call]
            var expectedProposal = proposal.turn
            expectedProposal.reasoning = sent
            let turns = ChatRequestBuilder.request(
                messages: [user, proposal, result], record: ChatRecord(), model: model, seesImages: false,
                budget: ContextBudget(window: 16_384, output: 1024, headroom: 512), characters: 16_384).turns
            try #require(turns.count == 4)
            #expect(turns[1] == user.turn)
            #expect(turns[2] == expectedProposal)
            #expect(turns[3] == expectedResult)
            let replayed = try #require(turns[3].content)
            #expect(Array(replayed.utf8) == Array((body + "\n\n" + ChatRunner.answerOnlyNote).utf8))
            #expect(result.content == body)
            #expect(proposal.reasoning == original)
            #expect(proposal.toolCalls == [call])
        }
    }
}
