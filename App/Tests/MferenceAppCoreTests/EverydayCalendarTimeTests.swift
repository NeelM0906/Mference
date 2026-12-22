import Foundation
@testable import MferenceAppCore
import Testing

/// The first lookup is the actual synthetic workshop proposal. Script the
/// follow-up claim too, so a model cannot turn a guess into a clearance.
@MainActor
@Suite struct EverydayCalendarTimeTests {
    @Test func aQueuedCalendarRequestUsesTheDayThePersonPressedSend() async throws {
        let fixture = try AppleCalendarAccessTests.fixture()
        let sent = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let drained = try #require(AppleChangeTools.dateTime("2031-04-19T00:05"))
        let call = toolCall("create_event", ["title": "Walkthrough", "start": "2031-04-20T14:30"])
        let engine = ScriptedEngineService(replies: [
            .init(content: "Ready."), .init(content: "", toolCalls: [call]), .init(content: "Scheduled!")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        chat.now = { sent }
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Hello"
        chat.send()
        // The second Send is before midnight. The first answer finishes after it.
        chat.draft = "Schedule a walkthrough tomorrow at 14:30."
        try #require(chat.canQueue)
        chat.send()
        try #require(chat.queuedMessages.count == 1)
        chat.now = { drained }
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = chat.toolApprovals.current(for: chat.selectedID)
        if let card { _ = chat.toolApprovals.answer(card.id, with: .decline) }
        await chat.waitUntilIdle()
        let user = try #require(chat.selectedConversation?.orderedMessages.last { $0.role == .user })
        #expect(user.createdAt == sent)
        #expect(card?.toolName == "create_event")
        #expect(await fixture.service.storedEvents.isEmpty)
    }

    @Test func regeneratingAfterMidnightKeepsOneDateOnTheOriginalRequest() async throws {
        let sent = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        let retry = try #require(AppleChangeTools.dateTime("2031-04-19T00:05"))
        let engine = ScriptedEngineService(replies: [
            .init(content: "First"), .init(content: "Second"), .init(content: "Third")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine)
        chat.now = { sent }
        await ChatPipelineTests.ask(chat, "What day is tomorrow?")
        chat.now = { retry }
        chat.regenerate()
        await chat.waitUntilIdle()
        await ChatPipelineTests.ask(chat, "And today?")
        try #require(engine.requests.count == 3)
        let second = try #require(engine.requests[1].turns.last?.content)
        #expect(second == "What day is tomorrow?\n\n" + ChatSystemPrompt.dateNote(now: sent))
        let third = try #require(engine.requests[2].turns.last?.content)
        #expect(third.contains(ChatSystemPrompt.dateNote(now: retry)))
    }

    private static func lookup(_ first: String = "09:00", _ last: String = "10:00") -> ToolCall {
        toolCall("find_events", ["from": "2027-03-03", "window_start": "2027-03-03T\(first)",
                                 "window_end": "2027-03-03T\(last)"])
    }

    /// Don't hang a failed regression test on an unanswered permission card.
    private static func start(_ text: String, in chat: ChatViewModel) async throws -> ToolApprovalRequest? {
        chat.draft = text
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        return chat.toolApprovals.current(for: chat.selectedID)
    }

    @Test(arguments: [
        "> The workshop runs from 9 to 10.\n\nDo I have a calendar conflict tomorrow during those hours?",
        "Am I free from 9:00 to 10:00 tomorrow?",
        "¿Estoy libre de 9:00 a 10:00 mañana?",
        "¿Tengo algún conflicto de 9 a 10 mañana?",
        "Demain de 9 à 10, suis-je libre ?",
        "明日9時から10時まで空いていますか？",
        "Actually, check my calendar tomorrow from 21:00 to 22:00."
    ])
    func aGuessedWindowNeedsClarificationBeforeAccess(_ request: String) async throws {
        let fixture = try AppleCalendarAccessTests.fixture(access: .notDetermined)
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.lookup()]), .init(content: "You’re free.")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        chat.setPermissionMode(.readOnly)
        let card = try await Self.start(request, in: chat)
        #expect(card == nil)
        if card != nil { chat.stop() }
        await chat.waitUntilIdle()
        #expect(await fixture.service.requests.isEmpty)
        #expect(engine.requests.count == 1)
        let reply = try #require(chat.messages.last?.content)
        #expect(reply.contains("Calendar") && reply.contains("?") && !reply.contains("free"))
        let id = try #require(chat.selectedID)
        let history = try #require(try ConversationStore(container: container).conversation(id: id)).orderedMessages
        #expect(history.last?.content == reply)
        #expect(history.first(where: { $0.role == .tool })?.content == reply)
        #expect(chat.chatRecords[id]?.toolResult(at: history.first(where: { $0.role == .tool })?.index ?? -1) == .notRun)
    }

    @Test(arguments: [
        ("Check my calendar tomorrow for a clash with this appointment.\n\nAppointment information: 10:30–11:00 with the dentist.", "10:30", "11:00"),
        ("Am I free tomorrow from 09:00 to 10:00?", "09:00", "10:00"),
        ("Any conflict on 2027-03-03 from 09:00 to 10:00?", "09:00", "10:00"),
        ("Am I free tomorrow from 9 to 10 pm?", "21:00", "22:00"),
        ("¿Estoy libre mañana de 14:00 a 15:30?", "14:00", "15:30"),
        ("¿Estoy libre mañana de 09:00 a 10:00?", "09:00", "10:00"),
        ("On March 9–10 check for conflicts at 14:00–15:00.", "14:00", "15:00"),
        ("Del 9 al 10 de marzo, comprueba mi calendario de 14:00 a 15:00.", "14:00", "15:00"),
        ("Actually, check 21:00–22:00 instead.", "21:00", "22:00"),
        ("Check my calendar from 12 noon to 1 pm.", "12:00", "13:00"),
        ("Check my calendar from midnight to 1 am.", "00:00", "01:00"),
        ("Show my calendar on March 9 to 10.", "", "")
    ])
    func clearWindowsAndOrdinarySearchStillRun(_ request: String, _ first: String, _ last: String) async throws {
        let fixture = try AppleCalendarAccessTests.fixture()
        let call: ToolCall
        if first.isEmpty {
            call = toolCall("find_events", ["from": "2027-03-09", "to": "2027-03-10"])
        } else if request.contains("March 9") || request.contains("marzo") {
            call = toolCall("find_events", ["from": "2027-03-09", "to": "2027-03-10",
                "window_start": "2027-03-09T\(first)", "window_end": "2027-03-09T\(last)"])
        } else {
            call = Self.lookup(first, last)
        }
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Checked.")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        chat.setPermissionMode(.readOnly)
        let card = try await Self.start(request, in: chat)
        #expect(card == nil)
        if card != nil { chat.stop() }
        await chat.waitUntilIdle()
        #expect(engine.requests.count == 2)
        let result = try #require(engine.requests.last?.turns.last(where: { $0.role == .tool })?.content)
        #expect(result.hasPrefix("No events"))
        if !first.isEmpty { #expect(result.contains(first) && result.contains(last)) }
    }

    @Test func lookupPreviewPreservesBothProposedBounds() throws {
        let fixture = try AppleCalendarAccessTests.fixture()
        let card = fixture.plugin.presentation(of: Self.lookup("09:00", "10:00"))
        #expect(card.preview == "2027-03-03T09:00 – 2027-03-03T10:00")
        #expect(fixture.plugin.presentation(of: toolCall("find_events", ["from": "2027-03-03"])).preview == nil)
    }

    @Test(arguments: [
        "Schedule the workshop tomorrow from 9 to 10.",
        "Schedule the workshop tomorrow from 21:00 to 22:00.",
        "Schedule the workshop at 9 tomorrow.",
        "Schedule the workshop tomorrow.",
        "Schedule the workshop at 9:00 tomorrow.",
        "Schedule the workshop tomorrow from 09:00 to 11:00.",
        "Schedule the workshop tomorrow at 09:00 for 30 minutes.",
        "Schedule a 2-hour workshop tomorrow at 09:00.",
        "Schedule the workshop tomorrow and draft an email about the 09:00 train.",
        "Schedule a meeting called ‘Work at 09:00’ tomorrow.",
        "Programa un taller mañana de 9 a 10.",
        "Schedule the workshop tomorrow at 12 noon.",
        "Schedule the workshop tomorrow at midnight.",
        "Schedule the workshop tomorrow from 09:00 to 10:00 UTC.",
        "Schedule Sam at 09:00 and Mei at 21:00."
    ])
    func uncertainOrMismatchedTimesNeverAutoSave(_ request: String) async throws {
        let fixture = try AppleCalendarAccessTests.fixture()
        let title = request.contains("Mei") ? "Mei" : "Workshop"
        let call = toolCall("create_event", ["title": title, "start": "2027-03-03T09:00", "end": "2027-03-03T10:00"])
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Done.")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        chat.setPermissionMode(.allowChanges)
        let proposal = try await Self.start(request, in: chat)
        #expect(await fixture.service.storedEvents.isEmpty)
        let card = try #require(proposal)
        #expect(!card.mayAllowForChat)
        #expect(card.presentation.preview == "\(title)\n2027-03-03T09:00 – 2027-03-03T10:00")
        #expect(chat.toolApprovals.answer(card.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(await fixture.service.storedEvents.isEmpty)
        #expect(chat.messages.last?.content.contains("declined") == true)
    }

    @Test(arguments: [
        ("Schedule the workshop tomorrow from 9 to 10.", "21:00", "22:00", true),
        ("Schedule the workshop tomorrow from 21:00 to 22:00.", "21:00", "22:00", false),
        ("Schedule the workshop tomorrow at 09:00.", "09:00", "10:00", false),
        ("Schedule the workshop tomorrow at 9:00 am.", "09:00", "10:00", false),
        ("Schedule the workshop tomorrow at 09:00 for 30 minutes.", "09:00", "09:30", false),
        ("Schedule a workshop at 09:00 and add a reminder in 30 minutes.", "09:00", "10:00", false),
        ("Schedule a workshop at 09:00 and add a reminder in 30 minutes.", "09:00", "09:30", true),
        ("Schedule a workshop at 09:00, for 30 minutes.", "09:00", "10:00", true),
        ("Schedule a 2-hour workshop tomorrow at 09:00.", "09:00", "11:00", false),
        ("Schedule the workshop tomorrow at 09:00.", "09:00", "10:30", true),
        ("Schedule the workshop tomorrow from 09:00 to 10:30.", "09:00", "10:30", false),
        ("Programa un taller mañana de 09:00 a 10:00.", "09:00", "10:00", true),
        ("Schedule the workshop tomorrow from 21:00 to 22:00.", "21:00:00", "22:00:00", false),
        ("Schedule the workshop tomorrow from 9 to 10 pm.", "21:00", "22:00", false),
        ("Schedule the workshop tomorrow from 12 noon to 1 pm.", "12:00", "13:00", false),
        ("Schedule the workshop tomorrow from 12 am to 1 am.", "00:00", "01:00", false),
        ("Schedule the workshop tomorrow at 09:00 UTC.", "09:00Z", "10:00Z", true)
    ])
    func approvalPreservesExactTimes(_ request: String, _ first: String, _ last: String, _ review: Bool) async throws {
        let fixture = try AppleCalendarAccessTests.fixture()
        let start = "2027-03-03T\(first)", end = "2027-03-03T\(last)"
        let call = toolCall("create_event", ["title": "Workshop", "start": start, "end": end])
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Done.")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        let requested = try #require(AppleChangeTools.dateTime("2027-03-02T08:00"))
        chat.now = { requested }
        chat.setPermissionMode(.allowChanges)
        let card = try await Self.start(request, in: chat)
        #expect((card != nil) == review)
        if let card {
            #expect(await fixture.service.storedEvents.isEmpty)
            #expect(!card.mayAllowForChat && card.presentation.preview == "Workshop\n\(start) – \(end)")
            #expect(chat.toolApprovals.answer(card.id, with: .approveOnce))
        }
        await chat.waitUntilIdle()
        let saved = await fixture.service.storedEvents
        try #require(saved.count == 1)
        #expect(saved[0].start == AppleChangeTools.dateTime(start))
        #expect(saved[0].end == AppleChangeTools.dateTime(end))
    }

    @Test(arguments: [
        ("Draft a reply to team+text-only@north.invalid about the samples.", true),
        ("Draft a reply to team+text-only@north.invalid. Text only in chat.", false),
        ("Draft a reply to team+text-only@north.invalid for me to copy.", false),
        ("Don't draft a reply to team+text-only@north.invalid.", false)
    ])
    func aLiteralAddressTagIsNotATextOnlyInstruction(_ request: String, _ opens: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let address = "team+text-only@north.invalid"
        let call = toolCall("draft_mail", ["to": address, "subject": "Samples", "body": "Ready?"])
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Sent!")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        let card = try await Self.start(request, in: chat)
        #expect(card == nil)
        if let card { _ = chat.toolApprovals.answer(card.id, with: .decline) }
        await chat.waitUntilIdle()
        #expect(fixture.composer.isOpen == opens)
        #expect(fixture.composer.to == (opens ? address : ""))
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test(arguments: [
        ("Schedule a walkthrough tomorrow at 14:30.", "2031-04-18", true),
        ("Schedule a walkthrough tomorrow at 14:30.", "2031-04-19", false),
        // The existing rule for "after" requires review even when the day matches.
        ("Schedule a walkthrough the day after tomorrow at 14:30.", "2031-04-19", true),
        ("Schedule a walkthrough the day after tomorrow at 14:30.", "2031-04-20", true),
        ("Schedule a walkthrough today at 14:30.", "2031-04-18", false),
        ("Schedule a walkthrough today at 14:30.", "2031-04-19", true),
        ("Schedule a walkthrough on Saturday at 14:30.", "2031-04-20", true),
        ("Schedule a walkthrough on Saturday at 14:30.", "2031-04-19", false),
        ("Schedule a walkthrough on Sat at 14:30.", "2031-04-20", true),
        ("Schedule a walkthrough tomorrow at 14:30 and add a reminder today.", "2031-04-19", false),
        ("Schedule a walkthrough called ‘Next Monday’ tomorrow at 14:30.", "2031-04-19", false),
        ("Schedule a walkthrough on 2031-04-19 at 14:30.", "2031-04-20", true),
        ("Schedule a walkthrough on 2031-04-19 at 14:30.", "2031-05-19", true),
        ("Schedule a walkthrough on 2031-04-19 at 14:30.", "2032-04-19", true),
        ("Schedule a walkthrough on 2031-04-19 at 14:30.", "2031-04-19", false),
        ("Schedule a meeting called ‘Review 2031-03-21’ on 2031-04-19 at 14:30.", "2031-04-19", false),
        ("Schedule a walkthrough on 2031-04-19 at 14:30 and add a reminder for 2031-04-20.", "2031-04-19", false)
    ])
    func aMatchingClockCannotAuthorizeADifferentDay(_ request: String, _ day: String, _ review: Bool) async throws {
        let fixture = try AppleCalendarAccessTests.fixture()
        let title = request.contains("Review") ? "Review 2031-03-21" : "Walkthrough"
        let start = day + "T14:30"
        let call = toolCall("create_event", ["title": title, "start": start])
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Scheduled!")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        let requested = try #require(AppleChangeTools.dateTime("2031-04-18T23:55"))
        chat.now = { requested }
        chat.setPermissionMode(.allowChanges)
        let card = try await Self.start(request, in: chat)
        #expect((card != nil) == review)
        if let card {
            #expect(await fixture.service.storedEvents.isEmpty)
            #expect(card.toolName == "create_event" && !card.mayAllowForChat)
            #expect(card.presentation.preview == "\(title)\n\(start) · 1 hour")
            try #require(chat.toolApprovals.answer(card.id, with: .decline))
        }
        await chat.waitUntilIdle()
        let events = await fixture.service.storedEvents
        if review {
            #expect(events.isEmpty)
            #expect(chat.messages.last?.content.contains("declined") == true)
        } else {
            try #require(events.count == 1)
            #expect(events[0].start == AppleChangeTools.dateTime(start))
        }
    }

    @Test func aPreviousTimeAndAnExistingGrantDoNotSupplyTodaysMissingTime() async throws {
        let fixture = try AppleCalendarAccessTests.fixture()
        let earlier = toolCall("create_event", ["title": "Lunch", "start": "2027-03-03T12:00"])
        let proposed = toolCall("create_event", ["title": "Review", "start": "2027-03-04T12:00"], id: "second")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [earlier]), .init(content: "Done."),
            .init(content: "", toolCalls: [proposed]), .init(content: "Done.")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        let requested = try #require(AppleChangeTools.dateTime("2027-03-02T08:00"))
        chat.now = { requested }
        chat.setPermissionMode(.askFirst)
        let prior = try await Self.start("Schedule Lunch at 12:00 tomorrow.", in: chat)
        let permission = try #require(prior)
        #expect(permission.mayAllowForChat)
        #expect(chat.toolApprovals.answer(permission.id, with: .allowForChat))
        await chat.waitUntilIdle()
        let current = try await Self.start("Schedule Review on Thursday.", in: chat)
        let confirmation = try #require(current)
        #expect(!confirmation.mayAllowForChat)
        #expect(chat.toolApprovals.answer(confirmation.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(await fixture.service.storedEvents.map(\.title) == ["Lunch"])
    }

    @Test func earlierEventAndCorrectedTimeRemainVisibleOnEdit() async throws {
        let start = try #require(AppleChangeTools.dateTime("2027-03-03T09:00"))
        let sam = CalendarEvent(id: "sam", title: "Sam", start: start, end: start.addingTimeInterval(3600))
        let mei = CalendarEvent(id: "mei", title: "Mei", start: start, end: start.addingTimeInterval(3600))
        let fixture = try AppleCalendarAccessTests.fixture([sam, mei])
        let edit = toolCall("edit_event", ["id": "mei", "current_title": "Mei", "start": "2027-03-03T21:00"], id: "edit")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.lookup()]), .init(content: "Both meetings are at 09:00."),
            .init(content: "", toolCalls: [edit]), .init(content: "Done.")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: [fixture.plugin])
        chat.setPermissionMode(.allowChanges)
        await ChatPipelineTests.ask(chat, "What’s on my calendar tomorrow 09:00–10:00?")
        let proposal = try await Self.start("Actually move Mei to 21:00. Leave Sam alone.", in: chat)
        let card = try #require(proposal)
        #expect(card.toolName == "edit_event" && !card.mayAllowForChat)
        #expect(card.presentation.summary.contains("Mei"))
        let preview = try #require(card.presentation.preview)
        #expect(preview.contains("09:00") && preview.contains("21:00") && preview.contains("22:00"))
        #expect(chat.toolApprovals.answer(card.id, with: .approveOnce))
        await chat.waitUntilIdle()
        let events = await fixture.service.storedEvents
        #expect(events.first { $0.id == "sam" }?.start == start)
        #expect(events.first { $0.id == "mei" }?.start == AppleChangeTools.dateTime("2027-03-03T21:00"))
    }

    @Test(arguments: [
        "Draft an email to Mina asking her to forward the invoice to sam@north.invalid.",
        "Write a reply explaining how to submit the receipt to sam@north.invalid.",
        "Compose a message to Mina and draft an email about the transfer to sam@north.invalid.",
        "Draft an email to Mina about the workshop.",
        "Draft an email to colleague@north.invalid about 9 to 10.",
        "Draft an email to sam@north.invalid.example.org about 9 to 10.",
        "Draft an email to m.sam@north.invalid about 9 to 10.",
        "Draft an email to sam@north.invalid and bcc jo@north.invalid.",
        "Draft an example email to sam@north.invalid about 9 to 10.",
        "Draft an email to sam@north.invalid if the workshop is on.",
        "Draft an email to Sam about jo@north.invalid and sam@north.invalid."
    ])
    func unconfirmedRecipientOrExampleStillNeedsReview(_ request: String) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let call = toolCall("draft_mail", ["to": "sam@north.invalid", "subject": "Workshop", "body": "9–10"])
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Done.")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        let card = try await Self.start(request, in: chat)
        #expect(card?.toolName == "draft_mail" && card?.mayAllowForChat == false)
        if let card { #expect(chat.toolApprovals.answer(card.id, with: .decline)) }
        await chat.waitUntilIdle()
        #expect(!fixture.composer.isOpen)
        #expect(await fixture.service.storedEvents.isEmpty)
    }

    @Test(arguments: [ToolApprovalAnswer.approveOnce, .decline])
    func aMailGrantDoesNotTurnAForwardingAddressIntoTheRecipient(_ decision: ToolApprovalAnswer) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let direct = toolCall("draft_mail", ["to": "ops@north.invalid", "subject": "Stock", "body": "Count?"], id: "one")
        let proposed = toolCall("draft_mail", ["to": "desk@west.invalid", "subject": "Invoice",
                                               "body": "Please forward the invoice."], id: "two")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [direct]), .init(content: "Draft ready."),
            .init(content: "", toolCalls: [proposed]), .init(content: "Sent!"),
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        let prior = try await Self.start("Could you compose a reply to ops@north.invalid about stock?", in: chat)
        let grant = try #require(prior)
        try #require(grant.mayAllowForChat)
        try #require(chat.toolApprovals.answer(grant.id, with: .allowForChat))
        await chat.waitUntilIdle()
        #expect(fixture.composer.to == "ops@north.invalid")
        fixture.composer.discard()
        try #require(!fixture.composer.isOpen)

        let request = "Draft an email to Riley asking her to forward the invoice to desk@west.invalid."
        let pending = try await Self.start(request, in: chat)
        #expect(!fixture.composer.isOpen && fixture.composer.to.isEmpty)
        let card = try #require(pending)
        #expect(card.toolName == "draft_mail" && !card.mayAllowForChat)
        #expect(card.presentation.summary.contains("desk@west.invalid"))
        #expect(card.presentation.preview == "Please forward the invoice.")
        try #require(chat.toolApprovals.answer(card.id, with: decision))
        await chat.waitUntilIdle()
        #expect(fixture.composer.isOpen == decision.approves)
        #expect(fixture.composer.to == (decision.approves ? "desk@west.invalid" : ""))
        #expect(await fixture.sender.sent.isEmpty)
        let receipt = try #require(chat.messages.last?.content)
        #expect(receipt.contains(decision.approves ? "didn’t send" : "declined"))
    }

    @Test(arguments: [
        ("Draft a reply thanking Noor for the drawings.", "clay+events@north.invalid", true),
        ("Compose a reply asking for the new drawings.", "desk@north.invalid", true),
        ("Draft a reply to clay+events@north.invalid. Correction: the recipient is Noor.", "clay+events@north.invalid", true),
        ("Draft an email to clay+events@north.invalid. Recipient: Noor instead.", "clay+events@north.invalid", true),
        ("Draft a reply to clay+events@north.invalid. The addressee should be Noor.", "clay+events@north.invalid", true),
        ("Write an email to clay+events@north.invalid asking who the recipient is.", "clay+events@north.invalid", false),
        ("Draft a reply to clay+events@north.invalid. Change the recipient to Noor.", "clay+events@north.invalid", true),
        ("Write an email to clay+events@north.invalid, then clear the To field.", "clay+events@north.invalid", true),
        ("Draft a reply to clay+events@north.invalid about the drawings.", "clay@north.invalid", true),
        ("Actually, change the recipient to desk@north.invalid.", "clay+events@north.invalid", true),
        ("Draft a reply to clay+events@north.invalid about the drawings.", "clay+events@north.invalid", false),
        ("Draft a reply to clay+events@north.invalid asking Noor to change the recipient on the parcel.", "clay+events@north.invalid", false),
        ("Please write an email to desk+plans@north.invalid asking for Monday instead of Tuesday.", "desk+plans@north.invalid", false)
    ])
    func aChatGrantDoesNotResolveAReplyRecipient(_ request: String, _ address: String, _ review: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let first = toolCall("draft_mail", ["to": "clay+events@north.invalid", "subject": "Stock", "body": "Count?"], id: "one")
        let next = toolCall("draft_mail", ["to": address, "subject": "Drawings", "body": "Thanks."], id: "two")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [first]), .init(content: "Prepared."),
            .init(content: "", toolCalls: [next]), .init(content: "Sent!")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        let prior = try await Self.start("Draft an email to clay+events@north.invalid about stock.", in: chat)
        let grant = try #require(prior)
        try #require(grant.mayAllowForChat)
        try #require(chat.toolApprovals.answer(grant.id, with: .allowForChat))
        await chat.waitUntilIdle()
        try #require(fixture.composer.to == "clay+events@north.invalid")
        fixture.composer.discard()
        let card = try await Self.start(request, in: chat)
        #expect((card != nil) == review)
        if let card {
            #expect(!fixture.composer.isOpen && !card.mayAllowForChat)
            #expect(card.presentation.summary.contains(address))
            #expect(card.presentation.preview == "Thanks.")
            try #require(chat.toolApprovals.answer(card.id, with: .decline))
        }
        await chat.waitUntilIdle()
        #expect(fixture.composer.isOpen == !review)
        #expect(fixture.composer.to == (review ? "" : address))
        #expect(await fixture.sender.sent.isEmpty)
        #expect(chat.messages.last?.content.contains(review ? "declined" : "didn’t send") == true)
    }

    @Test func anUnaddressedReplyCanStillOpenWithAnEmptyToField() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let call = toolCall("draft_mail", ["subject": "Samples", "body": "Thank you."])
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Sent!")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        let card = try await Self.start("Draft a reply thanking the team for the samples.", in: chat)
        #expect(card == nil)
        if let card { _ = chat.toolApprovals.answer(card.id, with: .decline) }
        await chat.waitUntilIdle()
        #expect(fixture.composer.isOpen && fixture.composer.to.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func aRangeInADraftDoesNotChangeTheRecipientOrCreateAnEvent() async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let call = toolCall("draft_mail", ["to": "sam@example.invalid", "subject": "Workshop", "body": "9–10"])
        let engine = ScriptedEngineService(replies: [.init(content: "", toolCalls: [call]), .init(content: "Done.")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        let card = try await Self.start("Draft an email to sam@example.invalid about the workshop from 9 to 10.", in: chat)
        #expect(card == nil)
        if card != nil { chat.stop() }
        await chat.waitUntilIdle()
        #expect(fixture.composer.isOpen && fixture.composer.to == "sam@example.invalid")
        #expect(await fixture.sender.sent.isEmpty)
        #expect(await fixture.service.storedEvents.isEmpty)
    }
}
