import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct EverydayToolSafetyTests {
    @Test func unknownConversationModelFallsBackToGemmaAndLegacyRowsRemainReadable() {
        let chat = Conversation(title: "Trip")
        chat.modelRawValue = "unknown-model-id"
        #expect(chat.model == .gemma4_12b)
        chat.modelRawValue = AppModel.quick.rawValue
        #expect(chat.model == .quick)
    }

    @Test func undeclaredFieldsMustNotDisappearDuringAWrite() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let answer = try AppleChangeToolsTests().answer(fixture, mode: .askFirst)
        let approvals = ScriptedApprover([.approveOnce, .approveOnce, .approveOnce, .approveOnce])
        let pipeline = ToolPipeline(approvals: approvals)
        for (name, arguments, key) in [
            ("create_event", AppleChangeToolsTests.event, "location"),
            ("create_event", AppleChangeToolsTests.event, "notes"),
            ("draft_mail", AppleChangeToolsTests.mail, "cc"),
            ("create_note", AppleChangeToolsTests.note, "folder"),
        ] {
            let payload = arguments.merging([key: "private detail"]) { _, value in value }
            let result = await pipeline.run(toolCall(name, payload), in: answer)
            #expect(result.status == .badArguments)
            #expect(result.outcome.content.contains(key))
            #expect(!result.outcome.content.contains("private detail"))
        }
        #expect(approvals.asked.isEmpty)
        #expect(await fixture.service.storedEvents.isEmpty)
        #expect(!fixture.composer.isOpen)
        #expect(try fixture.notes.notes(in: .all).isEmpty)
    }

    @Test func nonemptyTextIsPreservedInApprovalAndStorage() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let answer = try AppleChangeToolsTests().answer(fixture, mode: .askFirst)
        let approvals = ScriptedApprover([.approveOnce, .approveOnce])
        let pipeline = ToolPipeline(approvals: approvals)
        let original = "    First line\n\n  Next line\n"
        let note = toolCall("create_note", ["title": "List", "text": original])
        let draft = toolCall("draft_mail", ["subject": "List", "body": original])
        #expect(await pipeline.run(note, in: answer).status == .ran)
        #expect(await pipeline.run(draft, in: answer).status == .ran)
        #expect(approvals.asked.map(\.presentation.preview) == [original, original])
        #expect(fixture.composer.body == original)
        let saved = try #require(try fixture.notes.notes(in: .all).first)
        #expect(fixture.notes.document(of: saved).plainText == saved.title + "\n" + original)
    }

    @Test func malformedChangesNeverReachTheReviewSheet() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let answer = try AppleChangeToolsTests().answer(fixture, mode: .askFirst)
        let approvals = ScriptedApprover()
        for call in [
            toolCall("create_note", ["title": "Map", "text": "\t\n  "]),
            toolCall("create_note", ["title": "\n", "text": "Here"]),
            toolCall("draft_mail", ["subject": "Map", "body": "\r\n "]),
            toolCall("add_reminder", ["title": "Review\nDue tomorrow"]),
            toolCall("create_event", ["title": "Planning", "start": "2027-07-05T13:00", "end": "2027-07-05T12:30"]),
            toolCall("create_event", ["title": "Planning\nat noon", "start": "2027-07-05T13:00"]),
        ] {
            let result = await ToolPipeline(approvals: approvals).run(call, in: answer)
            #expect(result.status == .badArguments)
        }
        #expect(approvals.asked.isEmpty)
        #expect(try fixture.notes.notes(in: .all).isEmpty && !fixture.composer.isOpen)
        #expect(await fixture.service.storedEvents.isEmpty)
        #expect(fixture.calendar.todos.isEmpty)
    }

    @Test func draftTargetsMustBeSupportedByTheComposer() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let answer = try AppleChangeToolsTests().answer(fixture, mode: .askFirst)
        let approvals = ScriptedApprover()
        for (field, value) in [
            ("to", "one@example.invalid, two@example.invalid"),
            ("to", "one@@example.invalid"), ("to", "someone"),
            ("to", "one@example.invalid\nCC: secret@example.invalid"),
            ("subject", "Party\nBCC: secret@example.invalid"),
        ] {
            var payload = AppleChangeToolsTests.mail
            payload[field] = value
            let result = await ToolPipeline(approvals: approvals).run(toolCall("draft_mail", payload), in: answer)
            #expect(result.status == .badArguments)
            #expect(result.outcome.content.contains(field))
        }
        #expect(approvals.asked.isEmpty)
        #expect(!fixture.composer.isOpen)
    }

    @Test func draftPreservesAPromptInAMinimizedComposeWindow() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        fixture.composer.open()
        fixture.composer.prompt = "Personal message to a friend"
        fixture.composer.minimize()
        let answer = try AppleChangeToolsTests().answer(fixture, mode: .allowChanges)
        let result = await ToolPipeline().run(toolCall("draft_mail", AppleChangeToolsTests.mail), in: answer)
        #expect(result.outcome.steps.contains { $0.kind == .failed })
        #expect(fixture.composer.isMinimized)
        #expect(fixture.composer.prompt == "Personal message to a friend")
        #expect(fixture.composer.to.isEmpty && fixture.composer.subject.isEmpty && fixture.composer.body.isEmpty)
    }

    @Test func malformedDatesAndMissingWallTimesAreRejectedBeforeReview() async throws {
        let zone = try #require(TimeZone(identifier: "America/New_York"))
        #expect(AppleChangeTools.dateTime("2027-03-14T02:30", timeZone: zone) == nil)
        #expect(AppleChangeTools.dateTime("2027-03-14T02:30-05:00", timeZone: zone) != nil)
        let fixture = try AppleChangeToolsTests().fixture()
        let approvals = ScriptedApprover()
        let answer = try AppleChangeToolsTests().answer(fixture, mode: .askFirst)
        for stamp in ["2027-03-15T09:30-19:05", "2027-03-15T09:30+04:80", "2027-03-15T09:30:60Z"] {
            let call = toolCall("create_event", ["title": "Checkup", "start": stamp])
            #expect(await ToolPipeline(approvals: approvals).run(call, in: answer).status == .badArguments)
        }
        #expect(approvals.asked.isEmpty)
        #expect(await fixture.service.storedEvents.isEmpty)
    }

    private struct MoveDuringReview: ToolApprovalAsking {
        let service: InMemoryCalendarService
        let event: CalendarEvent
        func approvalGranted(_ grant: ToolGrant, conversation: UUID?) async -> Bool { false }
        func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
            let update = EventChange(start: event.start.addingTimeInterval(3_600),
                                     end: event.end.addingTimeInterval(3_600))
            _ = try? await service.update(event.reference, update, span: .thisOccurrence)
            return .approveOnce
        }
    }

    @Test func changingTheCalendarWhileThePreviewIsOpenInvalidatesApproval() async throws {
        let start = try #require(AppleChangeTools.dateTime("2027-03-15T09:30"))
        let event = CalendarEvent(id: "visit", title: "Checkup", start: start, end: start.addingTimeInterval(1800))
        let fixture = try AppleCalendarAccessTests.fixture([event])
        let answer = try AppleCalendarAccessTests.answer(fixture, mode: .askFirst)
        let approver = MoveDuringReview(service: fixture.service, event: event)
        let result = await ToolPipeline(approvals: approver).run(
            toolCall("delete_event", ["id": event.id, "current_title": event.title]), in: answer)
        #expect(result.status == .refused)
        #expect(result.outcome.content.contains("changed"))
        #expect(await fixture.service.storedEvents.first?.start == start.addingTimeInterval(3600))
    }
}
