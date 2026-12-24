import Foundation
import Testing
@testable import MferenceAppCore

// Apply only after local-proof.patch. No model, sender or live calendar.
@MainActor
@Suite struct ServiceProofTests {
    @Test func ranNeedsPositiveServiceEvidenceForThisReceipt() async throws {
        let helpers = AppleChangeToolsTests()
        let fixture = try helpers.fixture()
        let tools = try helpers.answer(fixture, mode: .askFirst)
        let approvals = ScriptedApprover([.approveOnce, .approveOnce, .approveOnce, .decline])
        var pipeline = ToolPipeline(approvals: approvals)
        let draft = toolCall("draft_mail", ["to": "dara@example.invalid", "subject": "Desk",
                                           "body": "Check the desk."], id: "shared")
        let reminder = toolCall("add_reminder", ["title": "Bring a lamp"], id: "shared")
        let mailID = UUID()
        pipeline.writeReceiptID = mailID
        let mail = await pipeline.run(draft, in: tools)
        try #require(mail.confirmsWrite(mailID, tool: draft.name))
        #expect(mail.outcome.localCommit == .draftPlaced)
        #expect(!mail.confirmsWrite(UUID(), tool: draft.name))
        #expect(!mail.confirmsWrite(mailID, tool: reminder.name))
        #expect(fixture.composer.to == "dara@example.invalid" && fixture.composer.body == "Check the desk.")
        let reminderID = UUID()
        pipeline.writeReceiptID = reminderID
        let stored = await pipeline.run(reminder, in: tools)
        try #require(stored.confirmsWrite(reminderID, tool: reminder.name))
        #expect(stored.outcome.localCommit == .reminderStored)
        #expect(!stored.confirmsWrite(mailID, tool: reminder.name))
        #expect(fixture.calendar.todos.count == 1)
        for item in [mail, stored] {
            let receipt = try #require(item.writeReceiptID)
            var changed = item
            changed.outcome.content = "完了"
            changed.fullContent = "完了"
            #expect(changed.confirmsWrite(receipt, tool: item.call.name))
            changed.outcome.localCommit = nil
            #expect(ToolResultMark(changed) == .failed)
            #expect(!changed.confirmsWrite(receipt, tool: item.call.name))
            changed.outcome.localCommit = item.call.name == draft.name ? .reminderStored : .draftPlaced
            #expect(!changed.confirmsWrite(receipt, tool: item.call.name))
            changed = item
            changed.outcome.steps.append(ChatStep(kind: .failed, detail: "Storage was unavailable."))
            #expect(!changed.confirmsWrite(receipt, tool: item.call.name))
            changed = item
            changed.status = .cancelled
            #expect(!changed.confirmsWrite(receipt, tool: item.call.name))
        }
        let second = toolCall("draft_mail", ["to": "other@example.invalid", "subject": "Lamp",
                                             "body": "Do not replace the first draft."], id: "other")
        let blockedID = UUID()
        pipeline.writeReceiptID = blockedID
        let blocked = await pipeline.run(second, in: tools)
        try #require(blocked.status == .ran && ToolResultMark(blocked) == .failed)
        #expect(blocked.outcome.localCommit == nil && !blocked.confirmsWrite(blockedID, tool: second.name))
        let declinedID = UUID()
        pipeline.writeReceiptID = declinedID
        let declined = await pipeline.run(reminder, in: tools)
        #expect(ToolResultMark(declined) == .declined && !declined.confirmsWrite(declinedID, tool: reminder.name))
        #expect(approvals.asked.map(\.toolName) == [draft.name, reminder.name, draft.name, reminder.name])
        #expect(fixture.calendar.todos.count == 1)
        #expect(fixture.composer.to == "dara@example.invalid" && fixture.composer.body == "Check the desk.")
        #expect(await fixture.sender.sent.isEmpty)
    }
}
