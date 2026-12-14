import Foundation
@testable import MferenceAppCore
import Testing

/// The chat's change tools (harness D1) on in-memory Calendar, Notes and
/// Mail fixtures: each asks first in Ask first, runs in Allow changes, is
/// refused in Read only, and nothing is ever sent.
@MainActor
@Suite struct AppleChangeToolsTests {
    struct Fixture {
        let service: InMemoryCalendarService
        let calendar: CalendarWeekModel
        let notes: NoteStore
        let sender: RecordingMailSender
        let composer: MailComposer
        let plugins: [any ToolPlugin]
    }

    func fixture(calendarAccess: PermissionState = .granted, grantOnRequest: Bool = true) throws -> Fixture {
        let service = InMemoryCalendarService(calendarAccess: calendarAccess, grantOnRequest: grantOnRequest)
        let defaults = try #require(UserDefaults(suiteName: "AppleChangeToolsTests-\(UUID().uuidString)"))
        let calendar = CalendarWeekModel(service: service, store: PlannerStore(url: nil), defaults: defaults)
        let notes = NoteStore(container: try AppModelContainer.inMemory(), attachments: .temporary(),
                              speech: UnavailableSpeechService())
        let sender = RecordingMailSender()
        let composer = MailComposer(writer: nil, sender: sender)
        return Fixture(service: service, calendar: calendar, notes: notes, sender: sender, composer: composer,
                       plugins: AppleChangeTools.plugins(calendar: calendar, notes: notes, mail: composer))
    }

    func answer(_ fixture: Fixture, mode: ToolPermissionMode) throws -> ToolAnswer {
        let registry = ToolRegistry()
        for plugin in fixture.plugins { _ = try registry.register(plugin) }
        return try #require(registry.makeAnswer(for: ToolRequest(conversation: UUID(), mode: mode)))
    }

    func call(_ name: String, _ arguments: [String: String]) -> ToolCall {
        toolCall(name, arguments)
    }

    static let event = ["title": "Dentist", "start": "2026-12-10T15:00", "end": "2026-12-10T15:45"]
    static let reminder = ["title": "Buy stamps", "due": "2026-12-11"]
    static let note = ["title": "Groceries", "text": "Eggs\nMilk"]
    static let mail = ["to": "sam@example.com", "subject": "Friday", "body": "Still on for lunch?"]

    @Test func everyToolChangesAndIsOffered() throws {
        let fixture = try fixture()
        let tools = try answer(fixture, mode: .askFirst).tools
        #expect(tools.map(\.name) == ["find_events", "create_event", "edit_event", "delete_event", "add_reminder",
                                       "create_note", "draft_mail"])
        #expect(tools.map(\.effect) == [.reads, .changes, .changes, .deletes, .changes, .changes, .changes])
        #expect(!tools.contains { $0.name.contains("send") })
    }

    @Test func askFirstAsksBeforeEachChange() async throws {
        let fixture = try fixture()
        let approver = ScriptedApprover([.approveOnce, .approveOnce, .approveOnce, .approveOnce])
        let answer = try answer(fixture, mode: .askFirst)
        let pipeline = ToolPipeline(approvals: approver)
        for (name, arguments) in [("create_event", Self.event), ("add_reminder", Self.reminder),
                                  ("create_note", Self.note), ("draft_mail", Self.mail)] {
            let result = await pipeline.run(call(name, arguments), in: answer)
            #expect(result.status == .ran, "\(name): \(result.outcome.content)")
        }
        #expect(approver.asked.map(\.toolName) == ["create_event", "add_reminder", "create_note", "draft_mail"])
        #expect(approver.asked.map(\.presentation.kind) == [.event, .reminder, .note, .mailDraft])
        #expect(approver.asked[3].presentation.preview == "Still on for lunch?", "the person sees the draft first")
    }

    @Test func declinedChangesTouchNothing() async throws {
        let fixture = try fixture()
        let answer = try answer(fixture, mode: .askFirst)
        let pipeline = ToolPipeline(approvals: ScriptedApprover([.decline, .decline, .decline, .decline]))
        for (name, arguments) in [("create_event", Self.event), ("add_reminder", Self.reminder),
                                  ("create_note", Self.note), ("draft_mail", Self.mail)] {
            #expect(await pipeline.run(call(name, arguments), in: answer).status == .declined)
        }
        #expect(await fixture.service.storedEvents.isEmpty)
        #expect(fixture.calendar.todos.isEmpty)
        #expect(try fixture.notes.notes(in: .all).isEmpty)
        #expect(!fixture.composer.isOpen)
    }

    @Test func readOnlyRefusesEveryChange() async throws {
        let fixture = try fixture()
        let approver = ScriptedApprover([.approveOnce])
        let answer = try answer(fixture, mode: .readOnly)
        for (name, arguments) in [("create_event", Self.event), ("draft_mail", Self.mail)] {
            #expect(await ToolPipeline(approvals: approver).run(call(name, arguments), in: answer).status == .refused)
        }
        #expect(approver.asked.isEmpty)
        #expect(await fixture.service.storedEvents.isEmpty)
    }

    @Test func createEventAddsItToCalendar() async throws {
        let fixture = try fixture()
        let result = await ToolPipeline().run(call("create_event", Self.event),
                                              in: try answer(fixture, mode: .allowChanges))
        #expect(result.status == .ran)
        let events = await fixture.service.storedEvents
        #expect(events.map(\.title) == ["Dentist"])
        let start = try #require(AppleChangeTools.dateTime("2026-12-10T15:00"))
        #expect(events.first?.start == start)
        #expect(events.first?.end == start.addingTimeInterval(45 * 60))
        #expect(result.outcome.content.hasPrefix("Added \u{201C}Dentist\u{201D} to Calendar"))
        #expect(result.outcome.content.contains("Thursday 10 December 2026, 15:00"))
    }

    @Test func anEventWithoutAnEndTakesAnHour() async throws {
        let fixture = try fixture()
        _ = await ToolPipeline().run(call("create_event", ["title": "Call", "start": "2026-12-10T09:00"]),
                                     in: try answer(fixture, mode: .allowChanges))
        let event = try #require(await fixture.service.storedEvents.first)
        #expect(event.end.timeIntervalSince(event.start) == 3600)
    }

    @Test func calendarWithoutAccessSaysWhyAndAddsNothing() async throws {
        let fixture = try fixture(calendarAccess: .notDetermined, grantOnRequest: false)
        let result = await ToolPipeline().run(call("create_event", Self.event),
                                              in: try answer(fixture, mode: .allowChanges))
        #expect(result.outcome.content == AppleCalendarAccessTests.noAccess)
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(await fixture.service.storedEvents.isEmpty)
        #expect(fixture.calendar.errorMessage == nil, "the Calendar screen is not left showing the chat's error")
    }

    @Test func anEndBeforeTheStartIsRefused() async throws {
        let fixture = try fixture()
        let result = await ToolPipeline().run(
            call("create_event", ["title": "x", "start": "2026-12-10T15:00", "end": "2026-12-10T14:00"]),
            in: try answer(fixture, mode: .allowChanges))
        #expect(result.outcome.content.contains("end must be a time after the start"))
        #expect(await fixture.service.storedEvents.isEmpty)
    }

    @Test func addReminderAddsAToDo() async throws {
        let fixture = try fixture()
        let result = await ToolPipeline().run(call("add_reminder", Self.reminder),
                                              in: try answer(fixture, mode: .allowChanges))
        #expect(result.status == .ran)
        let todo = try #require(fixture.calendar.todos.first)
        #expect(todo.title == "Buy stamps")
        #expect(todo.due == AppleChangeTools.day("2026-12-11"))
        #expect(todo.source.kind == .manual)
        #expect(result.outcome.content.contains("due Friday 11 December 2026"))
    }

    @Test func createNoteWritesTheNote() async throws {
        let fixture = try fixture()
        let revision = fixture.notes.revision
        let result = await ToolPipeline().run(call("create_note", Self.note),
                                              in: try answer(fixture, mode: .allowChanges))
        #expect(result.status == .ran)
        let note = try #require(try fixture.notes.notes(in: .all).first)
        #expect(fixture.notes.revision == revision + 1)
        #expect(note.title == "Groceries")
        #expect(NoteSearch.matches(note.searchText, terms: [NoteSearch.fold("Eggs"), NoteSearch.fold("Milk")]))
    }

    @Test func draftMailOpensADraftAndNeverSends() async throws {
        let fixture = try fixture()
        let result = await ToolPipeline().run(call("draft_mail", Self.mail),
                                              in: try answer(fixture, mode: .allowChanges))
        #expect(result.status == .ran)
        #expect(fixture.composer.isOpen)
        #expect(fixture.composer.to == "sam@example.com")
        #expect(fixture.composer.subject == "Friday")
        #expect(fixture.composer.body == "Still on for lunch?")
        #expect(result.outcome.content.contains("not sent"))
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func draftMailNeverWritesOverAStartedDraft() async throws {
        let fixture = try fixture()
        fixture.composer.open()
        fixture.composer.body = "Half written"
        let result = await ToolPipeline().run(call("draft_mail", Self.mail),
                                              in: try answer(fixture, mode: .allowChanges))
        #expect(result.outcome.content.contains("already open in Mail"))
        #expect(fixture.composer.body == "Half written")
        #expect(fixture.composer.subject.isEmpty)
    }

    @Test func datesAreReadExactly() throws {
        let utc = try #require(TimeZone(secondsFromGMT: 0))
        let base = try #require(AppleChangeTools.dateTime("2026-12-10T15:00", timeZone: utc))
        #expect(AppleChangeTools.dateTime("2026-12-10T15:00Z", timeZone: .current) == base)
        #expect(AppleChangeTools.dateTime("2026-12-10T16:00+01:00", timeZone: .current) == base)
        #expect(AppleChangeTools.dateTime("2026-12-10T10:00-0500", timeZone: .current) == base)
        #expect(AppleChangeTools.dateTime("2026-12-10T15:00:30", timeZone: utc) == base.addingTimeInterval(30))
        #expect(AppleChangeTools.dateTime("2026-02-30T10:00") == nil, "no rolling over into March")
        #expect(AppleChangeTools.dateTime("2026-12-10T24:00") == nil)
        #expect(AppleChangeTools.dateTime("2026-12-10") == nil)
        #expect(AppleChangeTools.day("2026-02-29") == nil)
        #expect(AppleChangeTools.day("2028-02-29") != nil)
        #expect(AppleChangeTools.day("2026-12-1") == nil)
    }

    @Test func presentationIsPure() throws {
        let fixture = try fixture()
        let event = call("create_event", Self.event)
        let calendar = try #require(fixture.plugins.first)
        #expect(calendar.presentation(of: event) == calendar.presentation(of: event))
        #expect(calendar.presentation(of: event).summary == "Dentist · 2026-12-10T15:00")
        #expect(calendar.presentation(of: event).preview == "Dentist\n2026-12-10T15:00 – 2026-12-10T15:45")
    }
}
