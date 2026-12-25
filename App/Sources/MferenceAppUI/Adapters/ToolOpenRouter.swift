import Foundation
import MferenceAppCore

/// Opens what a chat's change tool made, in its own section: the draft in
/// Mail's compose card, the event's day in Calendar, the to-do list, the
/// note. Only ever from the row's button: a chat never switches section by
/// itself, mid-answer or after.
@MainActor
struct ToolOpenRouter {
    /// Switches the shell to a section.
    var show: @MainActor (AppSection) -> Void
    /// The compose card `draft_mail` writes into (the same one Mail shows).
    var mail: MailComposer?
    var calendar: CalendarWeekModel?
    var notes: NotesModel?
    var reopen: @MainActor () -> Void = AppRelaunch.quitAndReopen

    func open(_ target: ToolOpenTarget) async {
        switch target {
        case .mailDraft:
            // Minimized since: brought back. Sent or discarded since: Mail
            // opens without it.
            mail?.restore()
            show(.mail)
        case .calendar(let day):
            if let day, let calendar { await calendar.select(day) }
            show(.calendar)
        case .todos(let day):
            if let calendar {
                // Month and Year hide the to-do list unless asked; Week shows it.
                if calendar.mode == .month || calendar.mode == .year {
                    await calendar.open(day ?? calendar.today, in: .week)
                } else if let day {
                    await calendar.select(day)
                }
            }
            show(.calendar)
        case .note(let title):
            if let notes, let id = Self.newestNote(titled: title, in: notes) { notes.open(noteID: id) }
            show(.notes)
        case .reopenMference:
            reopen()
        }
    }

    /// The most recently edited note with exactly this title, outside the trash.
    static func newestNote(titled title: String, in notes: NotesModel) -> UUID? {
        guard !title.isEmpty, let candidates = try? notes.store.notes(in: .all, matching: title) else { return nil }
        return candidates.first { notes.title(of: $0) == title }?.id
    }
}
