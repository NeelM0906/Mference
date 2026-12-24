import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct DraftReceiptInterrupt51Tests {
    enum Exit: CaseIterable, Sendable {
        case stop, pressure, stopAfterCall, pressureAfterCall, exhausted, malformed, retryAgain, steer
    }

    @Test(arguments: Exit.allCases)
    func aRejectedProposalCannotDisplaceTheReviewedOutcome(_ exit: Exit) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let original = toolCall("draft_mail", ["to": "team@example.invalid", "subject": "Cases",
                                               "body": "How many arrived?"], id: "same")
        let changed = toolCall("draft_mail", ["to": "other@example.invalid", "subject": "Address change",
                                              "body": "Use this address."], id: original.id)
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [original]), .init(content: "Done.")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Draft an email to Pat about the cases."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let id = try #require(chat.selectedID)
        let card = try #require(chat.toolApprovals.current(for: id))
        try #require(!card.mayAllowForChat && card.presentation.summary.contains("team@example.invalid"))
        let approve = exit == .pressureAfterCall || exit == .stop || exit == .exhausted
        try #require(chat.toolApprovals.answer(card.id, with: approve ? .approveOnce : .decline))
        await chat.waitUntilIdle()
        let receipt = approve ? "I prepared a draft. I didn’t send it." : "You declined the change. It didn’t run."
        let first = try #require(chat.messages.last)
        try #require(first.content == receipt && engine.requests.count == 2)
        let settled = try #require(chat.selectedConversation?.orderedMessages.last { $0.role == .tool })
        let resultID = settled.id
        fixture.composer.open()
        fixture.composer.to = "edited@example.invalid"
        fixture.composer.body = "Keep this text"

        let blocked = ScriptedEngineService.Reply(content: "", toolCalls: [changed])
        let hasCall = exit != .stop && exit != .pressure && exit != .malformed
        if hasCall { engine.enqueue(blocked) }
        switch exit {
        case .stop, .stopAfterCall: engine.enqueue(.init(content: "unreached", delay: .seconds(60)))
        case .pressure, .pressureAfterCall: engine.enqueue(.init(content: "A draft is open.", error: .pressureInterruption))
        case .exhausted:
            for _ in 0..<ChatRunner.maxClosedToolRounds { engine.enqueue(blocked) }
        case .malformed: engine.enqueue(.init(content: "", error: .generationFailed("malformed")))
        case .retryAgain: engine.enqueue(.init(content: "Done."))
        case .steer: engine.enqueue(.init(content: "9"))
        }
        let correction = "What is four plus five?"
        chat.regenerate()
        if exit == .steer || exit == .pressureAfterCall {
            chat.draft = correction
            chat.send()
            if exit == .steer { chat.steer(try #require(chat.queuedMessages.first?.id)) }
        }
        chat.draft = "Keep this separate draft"
        if exit == .stop || exit == .stopAfterCall {
            let expectedCount = hasCall ? 4 : 3
            try await ChatPipelineTests.waitUntil {
                engine.requests.count >= expectedCount || !chat.isGenerating || !chat.toolApprovals.pending.isEmpty
            }
            try #require(chat.isGenerating && engine.requests.count == expectedCount)
            if exit == .stopAfterCall {
                chat.draft = correction
                chat.send()
                chat.steer(try #require(chat.queuedMessages.first?.id))
                chat.draft = "Keep this separate draft"
            }
            chat.stop()
        }
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        if !chat.toolApprovals.pending.isEmpty {
            Issue.record("A withdrawn proposal requested fresh approval.")
            chat.stop()
        }
        await chat.waitUntilIdle()
        if exit == .retryAgain {
            // Replay with the same tool-call ID after reopening. Only the first
            // result was reviewed. The later result explicitly says Not run.
            let next = ScriptedEngineService(replies: [
                .init(content: "A draft for other@example.invalid is now open.")
            ])
            let reopened = ChatViewModel(service: next, store: ConversationStore(container: container),
                                         plugins: fixture.plugins)
            reopened.select(id)
            reopened.regenerate()
            await reopened.waitUntilIdle()
            #expect(next.requests.count == 1)
            #expect(reopened.messages.last?.content == receipt)
        }
        if exit == .stop || exit == .pressure { #expect(chat.messages.last?.id == first.id) }
        if exit == .pressure || exit == .pressureAfterCall {
            #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
            #expect(chat.canRetryAfterError)
        }
        if exit == .stopAfterCall || exit == .pressureAfterCall {
            #expect(chat.queuedMessages.map(\.text) == [correction])
        }
        let fresh = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                  plugins: fixture.plugins)
        fresh.select(id)
        let rows = try #require(fresh.selectedConversation?.orderedMessages)
        let results = rows.filter { $0.role == .tool }
        #expect(results.first?.id == resultID)
        #expect(results.first?.finishRawValue == ChatAction.settled.rawValue)
        #expect(results.count == (exit == .exhausted ? 2 + ChatRunner.maxClosedToolRounds : hasCall ? 2 : 1))
        #expect(results.dropFirst().allSatisfy { $0.content == ChatViewModel.notRunNote && $0.finishRawValue == nil })
        let expected = exit == .steer ? [receipt, "9"] : [receipt]
        for controller in [chat, fresh] {
            let answers = controller.messages.filter { $0.role == .assistant }.map(\.content)
            if exit == .malformed {
                #expect(answers.count == 1 && answers.first?.hasPrefix(receipt + "\n") == true)
                #expect(answers.first?.contains("wasn’t run") == true)
            } else {
                #expect(answers == expected)
            }
            #expect(!controller.canAnswerNow && !controller.canAnswerFromGathered)
        }
        #expect(chat.draft == "Keep this separate draft")
        #expect(fixture.composer.to == "edited@example.invalid" && fixture.composer.body == "Keep this text")
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func aNewTurnWithAReusedIDStillRequiresItsOwnDecision() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let messages = ["one@example.invalid", "two@example.invalid"]
        let engine = ScriptedEngineService()
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        var seen = Set<UUID>()
        for (index, address) in messages.enumerated() {
            let proposal = toolCall("draft_mail", ["to": address, "subject": "Boxes", "body": "Count?"], id: "same")
            engine.enqueue(.init(content: "", toolCalls: [proposal]))
            engine.enqueue(.init(content: "Done."))
            chat.draft = "Draft an email to \(address) about the boxes."
            chat.send()
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
            try #require(!seen.contains(card.id) && card.presentation.summary.contains(address))
            for old in seen { #expect(!chat.toolApprovals.answer(old, with: .approveOnce)) }
            try #require(!fixture.composer.isOpen)
            seen.insert(card.id)
            try #require(chat.toolApprovals.answer(card.id, with: index == 0 ? .decline : .approveOnce))
            await chat.waitUntilIdle()
        }
        engine.enqueue(.init(content: "The first request was declined."))
        chat.regenerate()
        await chat.waitUntilIdle()
        let answers = chat.messages.filter { $0.role == .assistant }.map(\.content)
        #expect(answers == ["You declined the change. It didn’t run.", "I prepared a draft. I didn’t send it."])
        #expect(fixture.composer.to == messages[1])
        #expect(engine.requests.count == 5)
        #expect(await fixture.sender.sent.isEmpty)
    }
}
