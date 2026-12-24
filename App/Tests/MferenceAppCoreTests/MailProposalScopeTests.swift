import Foundation
@testable import MferenceAppCore
import Testing

@MainActor @Suite struct MailProposalScopeTests {
    private func item(_ row: Int64, _ account: String, _ folder: String = "INBOX") -> MailMessageSummary {
        MailMessageSummary(rowID: row, messageID: "<shared@example.invalid>", senderName: "Office",
                           senderAddress: "staff@example.invalid", subject: "Walkthrough",
                           snippet: "Please check \(account) room \(row).", date: CalendarFixtures.now,
                           isRead: true, mailbox: MailboxRef(url: "imap://\(account)/\(folder)"))
    }

    private func inbox(_ calendar: CalendarWeekModel) -> MailInboxModel {
        let first = #"{"title":"Studio visit","start":"2026-09-16T09:00","end":"2026-09-16T09:30"}"#
        let second = #"{"title":"Loading bay visit","start":"2026-09-17T12:00","end":"2026-09-17T13:00"}"#
        let scripted = ScriptedAssistantTextModel(kind: .appleOnDevice,
            answers: [.success(first), .success(second), .success(first)])
        return MailInboxModel(source: InMemoryMailSource(),
                              assistant: AppleModelService(primary: scripted, fallback: nil),
                              drafter: nil, sender: RecordingMailSender(), broker: RecordingPermissionBroker(),
                              mailApp: FixedMailApp(), timeZone: CalendarFixtures.calendar.timeZone,
                              onEventSuggested: { calendar.propose($0) })
    }

    @Test(arguments: ["differentAccount", "differentRow"])
    func dismissingOneCopyCannotSwallowADifferentAppointment(_ change: String) async throws {
        let store = PlannerStore(url: nil)
        let service = InMemoryCalendarService(events: [])
        let calendar = AppleCalendarTests.model(service: service, store: store)
        let model = inbox(calendar)
        let first = item(41, "A")
        let other = change == "differentRow" ? item(42, "A") : item(41, "B")
        await model.open(first)
        let a = try #require(model.eventCard)
        model.addEventCardToCalendar()
        try #require(calendar.proposals.map(\.id) == [a.id])
        calendar.dismiss(a)
        await model.open(other)
        let b = try #require(model.eventCard)
        try #require(a.start != b.start && b.source.reference == first.messageID)
        model.addEventCardToCalendar()
        #expect(calendar.proposals.map(\.id) == [b.id])
        #expect(model.eventCard == nil)
        // Same physical row in a new mailbox still respects the first dismissal.
        await model.open(item(41, "A", "Archive"))
        model.addEventCardToCalendar()
        #expect(calendar.proposals.map(\.id) == [b.id])
        let decoded = try JSONDecoder().decode(PlannerStore.Contents.self,
                                                from: JSONEncoder().encode(store.snapshot))
        #expect(decoded.proposals.map(\.id) == [b.id])
        #expect(decoded.handledSources.count == 2)
        #expect(await service.storedEvents.isEmpty)
    }

    @Test func legacyDismissalsAreStillRespected() async throws {
        let store = PlannerStore(url: nil)
        let first = item(41, "A")
        try store.update { _ = $0.handledSources.insert("mail:\(first.messageID)") }
        let calendar = AppleCalendarTests.model(store: store)
        let model = inbox(calendar)
        await model.open(first)
        try #require(model.eventCard != nil)
        model.addEventCardToCalendar()
        #expect(calendar.proposals.isEmpty)
        #expect(store.snapshot.handledSources == ["mail:\(first.messageID)"])
    }
}
