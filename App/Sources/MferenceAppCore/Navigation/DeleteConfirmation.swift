import Foundation

/// The question asked before something is deleted for good: a chat, a
/// calendar event or a to-do. Each delete in the app asks first, because
/// none of them can be undone.
public struct DeleteConfirmation: Equatable, Sendable {
    public var title: String
    public var message: String
    public var button: String

    public init(title: String, message: String, button: String) {
        self.title = title
        self.message = message
        self.button = button
    }

    /// A chat and all its messages.
    public static func chat(titled title: String) -> DeleteConfirmation {
        DeleteConfirmation(title: "Delete \u{201C}\(Self.short(title))\u{201D}?",
                           message: "The chat and its messages are removed from this Mac. This can\u{2019}t be undone.",
                           button: "Delete Chat")
    }

    /// One event, or this occurrence of a repeating one, in the person's
    /// calendar (and so in Calendar and on their other devices).
    public static func event(titled title: String, isOccurrence: Bool) -> DeleteConfirmation {
        DeleteConfirmation(title: "Delete \u{201C}\(Self.short(title))\u{201D}?",
                           message: (isOccurrence ? "Only this occurrence is removed from your calendar"
                                                  : "The event is removed from your calendar")
                               + ", in Calendar too. This can\u{2019}t be undone.",
                           button: isOccurrence ? "Delete This Occurrence" : "Delete Event")
    }

    /// A to-do; with Reminders sync on and a linked reminder, that goes too.
    public static func todo(titled title: String, deletesReminder: Bool) -> DeleteConfirmation {
        DeleteConfirmation(title: "Delete \u{201C}\(Self.short(title))\u{201D}?",
                           message: deletesReminder
                               ? "The to-do is removed here and from Reminders. This can\u{2019}t be undone."
                               : "The to-do is removed. This can\u{2019}t be undone.",
                           button: "Delete To-Do")
    }

    /// Long titles are cut so the question stays one line or two.
    static func short(_ title: String) -> String {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "Untitled" }
        return trimmed.count > 60 ? String(trimmed.prefix(59)) + "\u{2026}" : trimmed
    }
}
