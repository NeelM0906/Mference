import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct SelectedContextPickerTests {
    @Test(arguments: [1, 2])
    func aLaterValidationCannotPublishAnEarlierEditedNote(_ editOnPass: Int) async throws {
        let notes = AppServices.preview().notes
        let note = try notes.createNote(title: "Cedar", body: [.paragraph(runs: [TextRun("Old price")])])
        let hits = try await notes.reviewExcerpts("Old price")
        let hit = try #require(hits.first)
        let earlier = try #require(SelectedContextPicker.noteInput(hit, in: notes))
        let engine = ScriptedEngineService(fallback: .init(content: "Old price [1]."))
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        flow.add(earlier)
        let later = try #require(SelectedTextAdapter.source("Second selection", id: UUID()))
        var pass = 0
        flow.add(.init(source: later) {
            pass += 1
            if pass == editOnPass {
                await Task.yield()
                do {
                    try notes.save(.titled("Cedar", body: [.paragraph(runs: [TextRun("New price")])]), to: note)
                } catch { Issue.record(error) }
            }
            return true
        })
        flow.question = "Which price?"
        await flow.ask()
        #expect(engine.requests.count == editOnPass - 1)
        #expect(flow.answer.isEmpty)
        #expect(flow.sources == [later])
    }

    @Test func revocationDuringAnotherSelectionCheckPreventsGeneration() async throws {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let event = CalendarEvent(id: "day", title: "Cedar", start: now, end: now.addingTimeInterval(60))
        let service = InMemoryCalendarService(events: [event])
        let calendar = CalendarWeekModel(service: service, store: PlannerStore(url: nil), now: { now })
        let broker = FakePermissionBroker(states: [.calendar: .granted])
        await calendar.load()
        let events = await SelectedContextPicker.eventInputs(calendar, permissions: broker)
        let engine = ScriptedEngineService(fallback: .init(content: "Cedar [1]."))
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        flow.add(try #require(events.first))
        let later = try #require(SelectedTextAdapter.source("Second selection", id: UUID()))
        flow.add(.init(source: later) {
            await Task.yield()
            broker.setState(.denied, for: .calendar)
            return true
        })
        flow.question = "Which event?"
        await flow.ask()
        #expect(engine.requests.isEmpty)
        #expect(flow.sources == [later])
        #expect(broker.calls.allSatisfy { $0 == .state(.calendar) })
    }

    @Test func findingANoteDoesNotIncludeOtherLinesOrSurviveAnEdit() async throws {
        let services = AppServices.preview()
        let note = try services.notes.createNote(body: [.paragraph(runs: [TextRun("Unselected\nCafé")])])
        let hits = try await services.notes.reviewExcerpts("Café")
        let item = try #require(hits.first)
        let input = try #require(SelectedContextPicker.noteInput(item, in: services.notes))
        #expect(input.source.title == "Untitled note")
        #expect(input.source.locator == "Line 3")
        #expect(input.source.text == "Café")
        #expect(await input.validate())
        try services.notes.save(.titled("", body: [.paragraph(runs: [TextRun("Unselected\nCafe\u{301}")])]), to: note)
        #expect(!(await input.validate()))
        #expect(SelectedContextPicker.noteInput(item, in: services.notes) == nil)
    }

    @Test func aFinalTranscriptNeedsOneCurrentSegmentInALiveNote() async throws {
        let services = AppServices.preview()
        let notes = services.notes
        let meeting = try notes.createNote(kind: .meeting, title: "Cedar")
        let recording = NoteRecording(startedAt: .now)
        notes.context.insert(recording)
        meeting.recording = recording
        let segment = TranscriptSegment(track: .call, start: 62, end: 65, speakerID: "s",
                                        text: "Confirm $120", isFinal: true)
        recording.segments = [segment]
        try notes.transcriptDidChange(in: meeting)
        let hits = try await notes.reviewExcerpts("confirm")
        let hit = try #require(hits.first)
        let input = try #require(SelectedContextPicker.noteInput(hit, in: notes))
        #expect(input.source.locator == "1:02")
        #expect(await input.validate())
        recording.segments = [segment, segment]
        #expect(!(await input.validate()))
        recording.segments = [segment]
        try notes.moveToTrash(meeting)
        #expect(!(await input.validate()))
    }

    @Test func openingTheSheetNeverRequestsAccessOrAddsAResult() throws {
        let broker = FakePermissionBroker()
        let services = AppServices.preview(permissions: broker)
        let picker = SelectedContextPicker(services: services) { _ in Issue.record("Unexpected selection") }
        try Snapshot.render(picker, name: "Selected-context", framing: .fill, canvas: FindMetrics.panelSize)
        #expect(broker.calls.isEmpty)
    }

    @Test func mailNeedsTheSameOpenMessageAndPermission() async throws {
        let services = AppServices.preview()
        let broker = FakePermissionBroker(states: [.fullDiskAccess: .granted])
        let message = MailMessageSummary(rowID: 1, messageID: "one", senderName: "Alex",
                                         senderAddress: "a@fiction.invalid", subject: "Decision",
                                         snippet: "Preview", date: .now, isRead: true,
                                         mailbox: .init(url: "imap://example/INBOX"))
        var other = message
        other.rowID = 2
        other.messageID = "two"
        let mail = InMemoryMailSource(messages: [message, other], bodies: [
            "one": MailBody(text: "Check Cedar"), "two": MailBody(text: "Private")
        ])
        let apple = AppleServices.preview(engine: services.engine, container: services.modelContainer, mail: mail)
        await apple.mail.load()
        await apple.mail.open(message)
        let selected = await SelectedContextPicker.mailInput(apple.mail, permissions: broker)
        let input = try #require(selected)
        #expect(input.source.text == "Check Cedar")
        #expect(await input.validate())
        broker.setState(.denied, for: .fullDiskAccess)
        #expect(!(await input.validate()))
        broker.setState(.granted, for: .fullDiskAccess)
        await apple.mail.open(other)
        #expect(!(await input.validate()))
        await apple.mail.open(message)
        await mail.setMessages([other])
        // No refresh. The view still holds a copy of a deleted message.
        #expect(!(await input.validate()))
        await apple.mail.load()
        #expect(!(await input.validate()))
        #expect(broker.calls.allSatisfy { $0 == .state(.fullDiskAccess) })
    }

    @Test func calendarOnlyUsesTheLoadedDayAndChecksPermissionOnReuse() async throws {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let service = InMemoryCalendarService(events: [
            CalendarEvent(id: "day", title: "Cedar", start: now, end: now.addingTimeInterval(60)),
            CalendarEvent(id: "later", title: "Other", start: now.addingTimeInterval(172_800),
                          end: now.addingTimeInterval(172_900))
        ])
        let model = CalendarWeekModel(service: service, store: PlannerStore(url: nil), now: { now })
        let broker = FakePermissionBroker(states: [.calendar: .granted])
        await model.load()
        let inputs = await SelectedContextPicker.eventInputs(model, permissions: broker)
        #expect(inputs.map(\.source.title) == ["Cedar"])
        let input = try #require(inputs.first)
        #expect(await input.validate())
        broker.setState(.denied, for: .calendar)
        #expect(!(await input.validate()))
        broker.setState(.granted, for: .calendar)
        await service.setCalendarAccess(.denied)
        #expect(!(await input.validate()))
        await service.setCalendarAccess(.granted)
        let ref = EventReference(eventID: "day")
        _ = try await service.update(ref, EventChange(title: "Moved"), span: .thisOccurrence)
        #expect(model.events.first?.title == "Cedar")
        #expect(!(await input.validate()))
        try await service.remove(ref)
        #expect(!(await input.validate()))
        #expect(broker.calls.allSatisfy { $0 == .state(.calendar) })
        #expect(await service.requests.isEmpty)
    }

    @Test func changingPermissionDuringAnOccurrenceReadRejectsTheSelection() async throws {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let event = CalendarEvent(id: "day", title: "Cedar", start: now, end: now.addingTimeInterval(60))
        let service = InMemoryCalendarService(events: [event])
        let model = CalendarWeekModel(service: service, store: PlannerStore(url: nil), now: { now })
        await model.load()
        let broker = RevokingBroker()
        let inputs = await SelectedContextPicker.eventInputs(model, permissions: broker)
        let input = try #require(inputs.first)
        #expect(!(await input.validate()))
        #expect(await broker.checks == 3)
    }
}

/// Allow selection and the first check. Revoke before the result is accepted.
private actor RevokingBroker: PermissionBroker {
    private(set) var checks = 0
    func state(of permission: AppPermission) async -> PermissionState {
        checks += 1
        return checks < 3 ? .granted : .denied
    }
    func request(_ permission: AppPermission) async -> PermissionState {
        Issue.record("Unexpected request")
        return .denied
    }
    func openSystemSettings(for permission: AppPermission) async {
        Issue.record("Unexpected permission settings")
    }
}
