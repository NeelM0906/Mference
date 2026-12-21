import Foundation
@testable import MferenceAppCore
import Testing

/// The chat's Calendar tools on the in-memory Calendar: access read fresh
/// for every change (the Calendar screen's own state may be stale), and a
/// clear tool error when Mference has no Calendar access.
@MainActor
@Suite struct AppleCalendarAccessTests {
    struct Fixture {
        let service: InMemoryCalendarService
        let calendar: CalendarWeekModel
        let plugin: CalendarChangePlugin
    }

    static func fixture(_ events: [CalendarEvent] = [], access: PermissionState = .granted,
                        grantOnRequest: Bool = true, promptShown: Bool = true) throws -> Fixture {
        let service = InMemoryCalendarService(events: events, calendarAccess: access, grantOnRequest: grantOnRequest,
                                              promptShown: promptShown)
        let defaults = try #require(UserDefaults(suiteName: "AppleCalendarToolsTests-\(UUID().uuidString)"))
        let calendar = CalendarWeekModel(service: service, store: PlannerStore(url: nil), defaults: defaults)
        return Fixture(service: service, calendar: calendar, plugin: CalendarChangePlugin(calendar: calendar))
    }

    static func answer(_ fixture: Fixture, mode: ToolPermissionMode = .allowChanges) throws -> ToolAnswer {
        let registry = ToolRegistry()
        _ = try registry.register(fixture.plugin)
        return try #require(registry.makeAnswer(for: ToolRequest(conversation: UUID(), mode: mode)))
    }

    static let event = ["title": "Dentist", "start": "2026-12-10T15:00", "end": "2026-12-10T15:45"]
    static let noAccess = "Mference doesn't have Calendar access, so nothing was changed. The person can allow it in "
        + "System Settings › Privacy & Security › Calendars."

    func add(_ fixture: Fixture) async throws -> ToolCallResult {
        await ToolPipeline().run(toolCall("create_event", Self.event), in: try Self.answer(fixture))
    }

    @Test(arguments: [PermissionState.denied, .needsSystemSettings])
    func withoutAccessTheToolSaysHowToAllowIt(state: PermissionState) async throws {
        let fixture = try Self.fixture(access: state)
        let result = try await add(fixture)
        #expect(result.outcome.content == Self.noAccess)
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(await fixture.service.storedEvents.isEmpty)
        #expect(await fixture.service.requests.isEmpty, "a decided state is not asked again")
        #expect(fixture.calendar.errorMessage == nil, "the Calendar screen is not left showing the chat's error")
    }

    @Test func undecidedAccessIsAskedOnceThenTheEventIsAdded() async throws {
        let fixture = try Self.fixture(access: .notDetermined)
        let result = try await add(fixture)
        #expect(result.status == .ran)
        #expect(result.outcome.content.hasPrefix("Added \u{201C}Dentist\u{201D} to Calendar"))
        #expect(await fixture.service.requests == [.calendar])
        #expect(await fixture.service.storedEvents.map(\.title) == ["Dentist"])
        #expect(fixture.calendar.access == .granted, "the Calendar screen sees the grant")
    }

    @Test func undecidedAccessTheMacRefusesSaysSo() async throws {
        let fixture = try Self.fixture(access: .notDetermined, grantOnRequest: false)
        #expect(try await add(fixture).outcome.content == Self.noAccess)
        #expect(await fixture.service.storedEvents.isEmpty)
    }

    @Test func aPromptMacOSNeverShowedSaysSo() async throws {
        let fixture = try Self.fixture(access: .notDetermined, promptShown: false)
        #expect(try await add(fixture).outcome.content == Self.noAccess)
    }

    /// The Calendar screen loaded while access was off; the person then
    /// allowed it in System Settings. The chat reads access afresh.
    @Test func aStaleBlockedScreenDoesNotBlockTheChat() async throws {
        let fixture = try Self.fixture(access: .denied)
        await fixture.calendar.load()
        #expect(fixture.calendar.access == .blocked)
        await fixture.service.setCalendarAccess(.granted)
        let result = try await add(fixture)
        #expect(result.status == .ran, "\(result.outcome.content)")
        #expect(await fixture.service.storedEvents.map(\.title) == ["Dentist"])
    }

    /// macOS once left the prompt unshown; access was given later. Adds
    /// from the chat work from then on.
    @Test func aPromptThatNeverShowedDoesNotBlockLaterAdds() async throws {
        let fixture = try Self.fixture(access: .notDetermined, promptShown: false)
        await fixture.calendar.requestAccess()
        #expect(fixture.calendar.access == .promptNotShown)
        await fixture.service.setCalendarAccess(.granted)
        let result = try await add(fixture)
        #expect(result.status == .ran, "\(result.outcome.content)")
        #expect(await fixture.service.storedEvents.map(\.title) == ["Dentist"])
    }
}

/// find_events, edit_event and delete_event: ids from find_events, one
/// occurrence of a repeating event unless the whole series is asked for, and
/// a delete that asks in every mode that allows it.
@MainActor
@Suite struct AppleCalendarEditToolsTests {
    typealias Access = AppleCalendarAccessTests

    static func at(_ text: String) -> Date { AppleChangeTools.dateTime(text)! }

    static let dentist = CalendarEvent(id: "dentist", title: "Dentist", start: at("2026-12-10T15:00"),
                                       end: at("2026-12-10T15:45"), location: "High St")
    static let standup10 = CalendarEvent(id: "standup", occurrenceDate: at("2026-12-10T09:00"), title: "Standup",
                                         start: at("2026-12-10T09:00"), end: at("2026-12-10T09:15"))
    static let standup11 = CalendarEvent(id: "standup", occurrenceDate: at("2026-12-11T09:00"), title: "Standup",
                                         start: at("2026-12-11T09:00"), end: at("2026-12-11T09:15"))
    static let lunch = CalendarEvent(id: "lunch", title: "Lunch with Sam", start: at("2026-12-12T12:00"),
                                     end: at("2026-12-12T13:00"))
    static let all = [dentist, standup10, standup11, lunch]

    func call(_ name: String, _ arguments: [String: ToolJSON]) -> ToolCall {
        ToolCall(id: "c1", name: name, arguments: .object(arguments), argumentsJSON: "{}")
    }

    func run(_ fixture: Access.Fixture, _ call: ToolCall, mode: ToolPermissionMode = .allowChanges,
             approver: ScriptedApprover? = nil) async throws -> ToolCallResult {
        let pipeline = approver.map { ToolPipeline(approvals: $0) } ?? ToolPipeline()
        return await pipeline.run(call, in: try Access.answer(fixture, mode: mode))
    }

    func stored(_ fixture: Access.Fixture, _ id: String) async -> CalendarEvent? {
        await fixture.service.storedEvents.first { $0.id == id }
    }

    // MARK: find_events

    @Test func theConflictToolAsksForACompleteTimeComparison() {
        let tool = CalendarChangePlugin.findEvents.definition
        #expect(tool.description.contains("window_start"))
        #expect(tool.description.contains("window_end"))
        #expect(tool.description.contains("both time ranges"))
        #expect(tool.description.contains("overlap in minutes"))
    }

    @Test func findListsEventsWithTheirIDs() async throws {
        let fixture = try Access.fixture(Self.all)
        let approver = ScriptedApprover()
        let result = try await run(fixture, call("find_events", ["from": .string("2026-12-10"),
                                                                 "to": .string("2026-12-11")]),
                                   mode: .readOnly, approver: approver)
        #expect(result.status == .ran)
        #expect(approver.asked.isEmpty, "a read never asks")
        let text = result.outcome.content
        #expect(text.contains("id: dentist"))
        #expect(text.contains("id: \(Self.standup10.id)"))
        #expect(text.contains("id: \(Self.standup11.id)"))
        #expect(text.contains("High St"))
        #expect(text.contains("repeats"))
        #expect(!text.contains("Lunch"))
    }

    @Test func findMatchesTextInTitleOrLocation() async throws {
        let fixture = try Access.fixture(Self.all)
        let result = try await run(fixture, call("find_events", ["from": .string("2026-12-01"),
                                                                 "to": .string("2026-12-31"),
                                                                 "text": .string("high st")]))
        #expect(result.outcome.content.contains("id: dentist"))
        #expect(!result.outcome.content.contains("Standup"))
    }

    @Test func findSaysWhenNothingMatches() async throws {
        let fixture = try Access.fixture(Self.all)
        let result = try await run(fixture, call("find_events", ["from": .string("2026-12-20")]))
        #expect(result.status == .ran)
        #expect(result.outcome.content.hasPrefix("No events"))
    }

    @Test func findWithoutAccessSaysHowToAllowIt() async throws {
        let fixture = try Access.fixture(Self.all, access: .denied)
        let result = try await run(fixture, call("find_events", ["from": .string("2026-12-10")]))
        #expect(result.outcome.content.hasPrefix("Mference doesn't have Calendar access"))
        #expect(result.outcome.content.contains("System Settings › Privacy & Security › Calendars"))
    }

    // MARK: edit_event

    @Test func editChangesTimeAndLocationAndKeepsTheLength() async throws {
        let fixture = try Access.fixture(Self.all)
        let result = try await run(fixture, call("edit_event", [
            "id": .string("dentist"), "current_title": .string("Dentist"),
            "start": .string("2026-12-10T16:00"), "location": .string("Room 2"),
        ]))
        #expect(result.status == .ran, "\(result.outcome.content)")
        let event = try #require(await stored(fixture, "dentist"))
        #expect(event.title == "Dentist")
        #expect(event.start == Self.at("2026-12-10T16:00"))
        #expect(event.end == Self.at("2026-12-10T16:45"))
        #expect(event.location == "Room 2")
        #expect(result.outcome.content.contains("Thursday 10 December 2026, 16:00"))
    }

    @Test func editRenames() async throws {
        let fixture = try Access.fixture(Self.all)
        _ = try await run(fixture, call("edit_event", ["id": .string("dentist"), "current_title": .string("dentist"),
                                                       "title": .string("Dentist check-up")]))
        #expect(await stored(fixture, "dentist")?.title == "Dentist check-up")
        #expect(await stored(fixture, "dentist")?.start == Self.dentist.start)
    }

    @Test func editAsksFirstInAskFirstAndIsRefusedInReadOnly() async throws {
        let fixture = try Access.fixture(Self.all)
        let edit = call("edit_event", ["id": .string("dentist"), "current_title": .string("Dentist"),
                                       "title": .string("Moved")])
        let approver = ScriptedApprover([.decline])
        #expect(try await run(fixture, edit, mode: .askFirst, approver: approver).status == .declined)
        #expect(approver.asked.count == 1)
        #expect(try await run(fixture, edit, mode: .readOnly).status == .refused)
        #expect(await stored(fixture, "dentist")?.title == "Dentist")
    }

    @Test func editChangesOnlyThatOccurrenceByDefault() async throws {
        let fixture = try Access.fixture(Self.all)
        let approver = ScriptedApprover([.approveOnce])
        let result = try await run(fixture, call("edit_event", [
            "id": .string(Self.standup10.id), "current_title": .string("Standup"),
            "start": .string("2026-12-10T10:00"),
        ]), mode: .askFirst, approver: approver)
        #expect(result.status == .ran, "\(result.outcome.content)")
        #expect(approver.asked.first?.presentation.summary.contains("this occurrence only") == true)
        #expect(await stored(fixture, Self.standup10.id)?.start == Self.at("2026-12-10T10:00"))
        #expect(await stored(fixture, Self.standup11.id)?.start == Self.standup11.start)
    }

    @Test func editTheWholeSeriesWhenAsked() async throws {
        let fixture = try Access.fixture(Self.all)
        let approver = ScriptedApprover([.approveOnce])
        let result = try await run(fixture, call("edit_event", [
            "id": .string(Self.standup10.id), "current_title": .string("Standup"),
            "start": .string("2026-12-10T10:00"), "whole_series": .bool(true),
        ]), mode: .askFirst, approver: approver)
        #expect(result.status == .ran, "\(result.outcome.content)")
        #expect(approver.asked.first?.presentation.summary.contains("every occurrence") == true)
        let standups = await fixture.service.storedEvents.filter { $0.eventID == "standup" }
        #expect(standups.map(\.start) == [Self.at("2026-12-10T10:00"), Self.at("2026-12-11T10:00")])
        #expect(standups.map(\.end) == [Self.at("2026-12-10T10:15"), Self.at("2026-12-11T10:15")])
    }

    @Test func editWithAnEndBeforeTheStartChangesNothing() async throws {
        let fixture = try Access.fixture(Self.all)
        let result = try await run(fixture, call("edit_event", [
            "id": .string("dentist"), "current_title": .string("Dentist"), "end": .string("2026-12-10T14:00"),
        ]))
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(await stored(fixture, "dentist") == Self.dentist)
    }

    // MARK: delete_event

    @Test func deleteAsksEvenInAllowChanges() async throws {
        let fixture = try Access.fixture(Self.all)
        let delete = call("delete_event", ["id": .string("dentist"), "current_title": .string("Dentist")])
        let declining = ScriptedApprover([.decline])
        #expect(try await run(fixture, delete, approver: declining).status == .declined)
        #expect(declining.asked.count == 1)
        #expect(await stored(fixture, "dentist") != nil)
        let approving = ScriptedApprover([.approveOnce])
        let result = try await run(fixture, delete, approver: approving)
        #expect(result.status == .ran, "\(result.outcome.content)")
        #expect(approving.asked.first?.presentation.title == "Delete an event")
        #expect(await stored(fixture, "dentist") == nil)
    }

    @Test func deleteIsRefusedInReadOnly() async throws {
        let fixture = try Access.fixture(Self.all)
        let result = try await run(fixture, call("delete_event", ["id": .string("dentist"),
                                                                  "current_title": .string("Dentist")]),
                                   mode: .readOnly, approver: ScriptedApprover([.approveOnce]))
        #expect(result.status == .refused)
        #expect(await stored(fixture, "dentist") != nil)
    }

    @Test func deleteRemovesOnlyThatOccurrenceByDefault() async throws {
        let fixture = try Access.fixture(Self.all)
        let approver = ScriptedApprover([.approveOnce])
        _ = try await run(fixture, call("delete_event", ["id": .string(Self.standup11.id),
                                                         "current_title": .string("Standup")]),
                          approver: approver)
        #expect(approver.asked.first?.presentation.summary.contains("this occurrence only") == true)
        #expect(await stored(fixture, Self.standup11.id) == nil)
        #expect(await stored(fixture, Self.standup10.id) != nil)
    }

    @Test func deleteTheWholeSeriesWhenAsked() async throws {
        let fixture = try Access.fixture(Self.all)
        let approver = ScriptedApprover([.approveOnce])
        _ = try await run(fixture, call("delete_event", ["id": .string(Self.standup11.id),
                                                         "current_title": .string("Standup"),
                                                         "whole_series": .bool(true)]),
                          approver: approver)
        #expect(approver.asked.first?.presentation.summary.contains("every occurrence") == true)
        #expect(await fixture.service.storedEvents.map(\.eventID) == ["dentist", "lunch"])
    }

    // MARK: Safety

    @Test func aTitleThatDoesNotMatchTheIDChangesNothing() async throws {
        let fixture = try Access.fixture(Self.all)
        let result = try await run(fixture, call("delete_event", ["id": .string("dentist"),
                                                                  "current_title": .string("Lunch with Sam")]),
                                   approver: ScriptedApprover([.approveOnce]))
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(result.outcome.content.contains("\u{201C}Dentist\u{201D}"))
        #expect(await fixture.service.storedEvents.count == 4)
    }

    /// A repeating event's id without its occurrence ("standup", not
    /// "standup@…") would reach the series' first occurrence in EventKit:
    /// it is refused, and nothing changes.
    @Test func aSeriesIDWithoutItsOccurrenceIsRefused() async throws {
        let fixture = try Access.fixture(Self.all)
        let edit = try await run(fixture, call("edit_event", [
            "id": .string("standup"), "current_title": .string("Standup"), "start": .string("2026-12-11T10:00"),
        ]))
        let delete = try await run(fixture, call("delete_event", [
            "id": .string("standup"), "current_title": .string("Standup"), "whole_series": .bool(true),
        ]), approver: ScriptedApprover([.approveOnce]))
        for result in [edit, delete] {
            #expect(result.outcome.steps.first?.kind == .failed)
            #expect(result.outcome.content.contains("find_events"))
        }
        #expect(await fixture.service.storedEvents == Self.all)
    }

    @Test func anUnknownIDSaysToFindTheEventAgain() async throws {
        let fixture = try Access.fixture(Self.all)
        let result = try await run(fixture, call("edit_event", ["id": .string("gone"),
                                                                "current_title": .string("Gone"),
                                                                "title": .string("x")]))
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(result.outcome.content.contains("find_events"))
    }

    @Test func editAndDeleteWithoutAccessSayHowToAllowIt() async throws {
        let fixture = try Access.fixture(Self.all, access: .needsSystemSettings)
        let edit = try await run(fixture, call("edit_event", ["id": .string("dentist"),
                                                              "current_title": .string("Dentist"),
                                                              "title": .string("x")]))
        let delete = try await run(fixture, call("delete_event", ["id": .string("dentist"),
                                                                  "current_title": .string("Dentist")]),
                                   approver: ScriptedApprover([.approveOnce]))
        #expect(edit.outcome.content == Access.noAccess)
        #expect(delete.outcome.content == Access.noAccess)
        #expect(await fixture.service.storedEvents.count == 4)
    }

    // MARK: Approval cards and series (U's review)

    /// Two events share a title: the card says which by its day and time,
    /// read from Calendar.
    @Test func theDeleteCardShowsTheEventsDayAndTime() async throws {
        let other = CalendarEvent(id: "dentist-2", title: "Dentist", start: Self.at("2026-12-11T10:00"),
                                  end: Self.at("2026-12-11T10:30"))
        let fixture = try Access.fixture(Self.all + [other])
        let approver = ScriptedApprover([.approveOnce])
        _ = try await run(fixture, call("delete_event", ["id": .string("dentist-2"),
                                                         "current_title": .string("Dentist")]),
                          approver: approver)
        let card = try #require(approver.asked.first?.presentation)
        #expect(card.summary == "\u{201C}Dentist\u{201D} · Friday 11 December 2026, 10:00 to 10:30")
        #expect(await stored(fixture, "dentist") != nil, "the other Dentist stays")
    }

    @Test func theEditCardShowsOldAndNew() async throws {
        let fixture = try Access.fixture(Self.all)
        let approver = ScriptedApprover([.approveOnce])
        _ = try await run(fixture, call("edit_event", [
            "id": .string(Self.standup10.id), "current_title": .string("Standup"),
            "title": .string("Team standup"), "start": .string("2026-12-10T10:00"),
        ]), mode: .askFirst, approver: approver)
        let card = try #require(approver.asked.first?.presentation)
        #expect(card.summary
            == "\u{201C}Standup\u{201D} · Thursday 10 December 2026, 09:00 to 09:15 · this occurrence only")
        #expect(card.preview == "Title: Standup → Team standup\n"
            + "When: Thursday 10 December 2026, 09:00 to 09:15 → Thursday 10 December 2026, 10:00 to 10:15")
    }

    /// The 11th's standup was moved to 11:00 on its own. Moving the whole
    /// series to 14:00 puts every occurrence at 14:00, measured from the
    /// series' own 09:00, not the moved occurrence's 11:00.
    @Test func aSeriesMovesFromItsOwnTimeNotAMovedOccurrence() async throws {
        var moved = Self.standup11
        moved.start = Self.at("2026-12-11T11:00")
        moved.end = Self.at("2026-12-11T11:15")
        let fixture = try Access.fixture([Self.dentist, Self.standup10, moved, Self.lunch])
        let result = try await run(fixture, call("edit_event", [
            "id": .string(moved.id), "current_title": .string("Standup"),
            "start": .string("2026-12-11T14:00"), "whole_series": .bool(true),
        ]))
        #expect(result.status == .ran, "\(result.outcome.content)")
        let standups = await fixture.service.storedEvents.filter { $0.eventID == "standup" }
        #expect(standups.map(\.start) == [Self.at("2026-12-10T14:00"), Self.at("2026-12-11T14:00")])
        #expect(standups.map(\.end) == [Self.at("2026-12-10T14:15"), Self.at("2026-12-11T14:15")])
    }

    /// Calendar cannot load the series: nothing changes, and the tool says
    /// so, never "every occurrence".
    @Test func aSeriesCalendarCannotReachIsNeverReportedAsChanged() async throws {
        let fixture = try Access.fixture(Self.all)
        await fixture.service.makeSeriesUnreachable("standup")
        let edit = try await run(fixture, call("edit_event", [
            "id": .string(Self.standup10.id), "current_title": .string("Standup"),
            "title": .string("Sync"), "whole_series": .bool(true),
        ]))
        let delete = try await run(fixture, call("delete_event", [
            "id": .string(Self.standup10.id), "current_title": .string("Standup"), "whole_series": .bool(true),
        ]), approver: ScriptedApprover([.approveOnce]))
        for result in [edit, delete] {
            #expect(result.outcome.steps.first?.kind == .failed)
            #expect(!result.outcome.content.contains("every occurrence"), "\(result.outcome.content)")
            #expect(result.outcome.content.contains("nothing was changed"))
        }
        #expect(await fixture.service.storedEvents == Self.all)
    }

    @Test func cardsArePureAndNameTheEvent() throws {
        let fixture = try Access.fixture()
        let delete = call("delete_event", ["id": .string("dentist"), "current_title": .string("Dentist")])
        #expect(fixture.plugin.presentation(of: delete) == fixture.plugin.presentation(of: delete))
        #expect(fixture.plugin.presentation(of: delete).summary == "\u{201C}Dentist\u{201D}")
        #expect(fixture.plugin.presentation(of: delete).kind == .event)
        let edit = call("edit_event", ["id": .string(Self.standup10.id), "current_title": .string("Standup"),
                                       "start": .string("2026-12-10T10:00")])
        let summary = fixture.plugin.presentation(of: edit).summary
        #expect(summary.hasPrefix("\u{201C}Standup\u{201D}"))
        #expect(summary.contains("this occurrence only"))
        #expect(fixture.plugin.presentation(of: edit).preview?.contains("Start: 2026-12-10T10:00") == true)
    }


    // MARK: Ids in results

    @Test func theAddedEventsIDIsInTheResultAndDeletesIt() async throws {
        let fixture = try Access.fixture(Self.all)
        let added = try await run(fixture, call("create_event", [
            "title": .string("Test event"), "start": .string("2026-12-09T23:00"), "end": .string("2026-12-09T23:30"),
        ]))
        #expect(added.status == .ran, "\(added.outcome.content)")
        let event = try #require(await fixture.service.storedEvents.first { $0.title == "Test event" })
        #expect(added.outcome.content.contains("(id: \(event.id))"), "\(added.outcome.content)")
        #expect(added.outcome.content.contains("Wednesday 9 December 2026, 23:00"), "\(added.outcome.content)")
        let approver = ScriptedApprover([.approveOnce])
        let deleted = try await run(fixture, call("delete_event", ["id": .string(event.id),
                                                                   "current_title": .string("Test event")]),
                                    approver: approver)
        #expect(deleted.status == .ran, "\(deleted.outcome.content)")
        #expect(await stored(fixture, event.id) == nil)
    }

    @Test func anEditSaysTheIDThatStillNamesTheEvent() async throws {
        let fixture = try Access.fixture(Self.all)
        let renamed = try await run(fixture, call("edit_event", ["id": .string("dentist"),
                                                                 "current_title": .string("Dentist"),
                                                                 "title": .string("Dentist check-up")]))
        #expect(renamed.outcome.content.contains("(id: dentist)"), "\(renamed.outcome.content)")
        let moved = try await run(fixture, call("edit_event", ["id": .string(Self.standup10.id),
                                                               "current_title": .string("Standup"),
                                                               "start": .string("2026-12-10T10:00")]))
        #expect(moved.outcome.content.contains("(id: \(Self.standup10.id))"), "\(moved.outcome.content)")
        let approver = ScriptedApprover([.approveOnce])
        let deleted = try await run(fixture, call("delete_event", ["id": .string(Self.standup10.id),
                                                                   "current_title": .string("Standup")]),
                                    approver: approver)
        #expect(deleted.status == .ran, "\(deleted.outcome.content)")
        #expect(await stored(fixture, Self.standup10.id) == nil)
    }

    @Test func aSeriesMovedInTimeSaysToFindItAgain() async throws {
        let fixture = try Access.fixture(Self.all)
        let moved = try await run(fixture, call("edit_event", ["id": .string(Self.standup10.id),
                                                               "current_title": .string("Standup"),
                                                               "start": .string("2026-12-10T10:00"),
                                                               "whole_series": .bool(true)]))
        #expect(moved.status == .ran, "\(moved.outcome.content)")
        #expect(!moved.outcome.content.contains("(id:"), "\(moved.outcome.content)")
        #expect(moved.outcome.content.contains("find_events"), "\(moved.outcome.content)")
    }

    @Test func editAndDeleteSayTheIDMustComeFromThisChat() {
        for spec in [CalendarChangePlugin.editEvent, CalendarChangePlugin.deleteEvent] {
            let definition = spec.definition
            #expect(definition.description.contains("create_event, edit_event or find_events"), "\(definition.name)")
            #expect(definition.description.contains("never guess"), "\(definition.name)")
            #expect(String(describing: definition.parameters).contains("create_event, edit_event or find_events"),
                    "\(definition.name)")
        }
    }
}
