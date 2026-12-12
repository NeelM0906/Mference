import Foundation
@testable import MferenceAppCore
import Testing

/// #317: every delete that cannot be undone asks first, and says what goes.
@Suite struct DeleteConfirmationTests {
    @Test func aChatAsksAndSaysItCannotBeUndone() {
        let question = DeleteConfirmation.chat(titled: "Trip to Lisbon")
        #expect(question.title == "Delete \u{201C}Trip to Lisbon\u{201D}?")
        #expect(question.message.contains("can\u{2019}t be undone"))
        #expect(question.button == "Delete Chat")
    }

    @Test func anOccurrenceSaysOnlyItGoes() {
        let one = DeleteConfirmation.event(titled: "Standup", isOccurrence: true)
        #expect(one.message.hasPrefix("Only this occurrence"))
        #expect(one.button == "Delete This Occurrence")
        let all = DeleteConfirmation.event(titled: "Dentist", isOccurrence: false)
        #expect(all.message.hasPrefix("The event is removed") && all.message.contains("your other devices"))
        #expect(all.button == "Delete Event")
    }

    @Test func longAndEmptyTitlesStayReadable() {
        let long = String(repeating: "a", count: 200)
        let title = DeleteConfirmation.chat(titled: long).title
        #expect(title.count <= 72 && title.contains("\u{2026}"))
        #expect(DeleteConfirmation.chat(titled: "  ").title == "Delete \u{201C}Untitled\u{201D}?")
    }

    /// With Reminders sync on, a to-do linked to a reminder says the
    /// reminder goes too; without sync, or without a link, it does not.
    @Test @MainActor func aToDoSaysWhenItsReminderGoesToo() async throws {
        let service = InMemoryCalendarService(remindersAccess: .granted)
        let synced = AppleCalendarTests.model(service: service, defaults: AppleCalendarViewsTests.syncOn())
        _ = await service.addReminderInReminders("Pick up dry cleaning", due: CalendarFixtures.date(15, 0))
        await synced.syncReminders()
        let linked = try #require(synced.todos.first)
        #expect(linked.reminderID != nil)
        #expect(synced.deleteConfirmation(forTodo: linked.id)?.message.contains("from Reminders") == true)

        let local = AppleCalendarTests.model()
        let plain = try #require(local.addTodo(text: "Book flights", due: nil, dueChosen: true))
        let question = try #require(local.deleteConfirmation(forTodo: plain.id))
        #expect(!question.message.contains("Reminders"))
        #expect(question.button == "Delete To-Do")
        #expect(local.deleteConfirmation(forTodo: UUID()) == nil)
    }
}
