import Foundation

/// The chat's change tools on this Mac (harness D1): an event in Calendar, a
/// reminder in To-dos, a note, and a mail draft. Every one is a `.changes`
/// tool, so the pipeline decides it: Read only refuses it, Ask first asks
/// the person, Allow changes runs it. Nothing here sends anything: a mail
/// is left as a draft in Mail's compose card for the person to send.
public enum AppleChangeTools {
    /// The plugins for the surfaces this app has (nil: not offered).
    public static func plugins(calendar: CalendarWeekModel?, notes: NoteStore?,
                               mail: MailComposer?) -> [any ToolPlugin] {
        var plugins: [any ToolPlugin] = []
        if let calendar { plugins.append(CalendarChangePlugin(calendar: calendar)) }
        if let notes { plugins.append(NoteChangePlugin(notes: notes)) }
        if let mail { plugins.append(MailDraftPlugin(composer: mail)) }
        return plugins
    }

    // MARK: Arguments

    static func string(_ call: ToolCall, _ key: String) -> String? {
        guard case .object(let object) = call.arguments, case .string(let value)? = object[key] else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    static func schema(_ properties: [String: ToolJSON], required: [String]) -> ToolJSON {
        .object(["type": .string("object"), "properties": .object(properties),
                 "required": .array(required.map(ToolJSON.string))])
    }

    static func property(_ description: String, format: String? = nil) -> ToolJSON {
        var object: [String: ToolJSON] = ["type": .string("string"), "description": .string(description)]
        if let format { object["format"] = .string(format) }
        return .object(object)
    }

    /// "2026-12-10T15:00" in `timeZone`, or with its own "Z" or "+01:00".
    /// Seconds are kept; a fraction of a second is ignored.
    static func dateTime(_ text: String, timeZone: TimeZone = .current) -> Date? {
        let pattern = #"^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.[0-9]+)?)?(Z|[+-][0-9]{2}:?[0-9]{2})?$"#
        guard let regex = try? Regex(pattern), let match = try? regex.wholeMatch(in: text) else { return nil }
        func number(_ index: Int) -> Int? { match.output[index].substring.flatMap { Int($0) } }
        guard let year = number(1), let month = number(2), let day = number(3), let hour = number(4),
              let minute = number(5), hour < 24, minute < 60, (number(6) ?? 0) < 60 else { return nil }
        var zone = timeZone
        if let offset = match.output[7].substring.map(String.init) {
            if offset == "Z" {
                zone = TimeZone(secondsFromGMT: 0) ?? timeZone
            } else {
                let digits = offset.dropFirst().filter(\.isNumber)
                guard digits.count == 4, let hours = Int(digits.prefix(2)), let minutes = Int(digits.suffix(2)),
                      hours < 24, minutes < 60,
                      let fixed = TimeZone(secondsFromGMT: (hours * 3600 + minutes * 60)
                                            * (offset.hasPrefix("-") ? -1 : 1)) else { return nil }
                zone = fixed
            }
        }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = zone
        let parts = DateComponents(year: year, month: month, day: day, hour: hour, minute: minute,
                                   second: number(6) ?? 0)
        // A day that does not exist (2026-02-30) is refused, not rolled over.
        guard let date = calendar.date(from: parts), calendar.component(.day, from: date) == day,
              calendar.component(.month, from: date) == month else { return nil }
        return date
    }

    /// "2026-12-10" as the start of that day in `timeZone`.
    static func day(_ text: String, timeZone: TimeZone = .current) -> Date? {
        guard let regex = try? Regex(#"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"#), (try? regex.wholeMatch(in: text)) != nil
        else { return nil }
        let parts = text.split(separator: "-").compactMap { Int($0) }
        guard parts.count == 3 else { return nil }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = timeZone
        guard let date = calendar.date(from: DateComponents(year: parts[0], month: parts[1], day: parts[2])),
              calendar.component(.day, from: date) == parts[2], calendar.component(.month, from: date) == parts[1]
        else { return nil }
        return date
    }

    /// "Thursday 10 December 2026, 15:00", the same on every Mac.
    static func spoken(_ date: Date, time: Bool = true, timeZone: TimeZone = .current) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_GB_POSIX")
        formatter.timeZone = timeZone
        formatter.dateFormat = time ? "EEEE d MMMM yyyy, HH:mm" : "EEEE d MMMM yyyy"
        return formatter.string(from: date)
    }

    static func failure(_ message: String) -> ToolOutcome {
        ToolOutcome(content: message, steps: [ChatStep(kind: .failed, detail: message)])
    }

    /// The session every change plugin uses: no prompt of its own.
    struct Session: ToolSession {
        let handler: @Sendable (ToolCall) async -> ToolOutcome
        func systemPrompt(now: Date) -> String? { nil }
        func run(_ call: ToolCall, context: ToolRunContext) async -> ToolOutcome { await handler(call) }
    }
}

// MARK: - Calendar and To-dos

/// Adds an event to Calendar and a reminder to To-dos, through the model the
/// Calendar screen uses: Calendar access is asked through the broker the
/// first time, and a to-do goes to Reminders when the person turned
/// Reminders sync on.
public struct CalendarChangePlugin: ToolPlugin {
    public let calendar: CalendarWeekModel

    public init(calendar: CalendarWeekModel) {
        self.calendar = calendar
    }

    public var id: String { "calendar" }
    public var title: String { "Calendar" }
    public var symbol: String { "calendar" }

    public static let createEvent = ToolSpec(
        definition: ToolDefinition(
            name: "create_event",
            description: "Add an event to the person's Apple Calendar. The person may be asked to allow it first. "
                + "Use the local time the person means, like 2026-12-10T15:00.",
            parameters: AppleChangeTools.schema([
                "title": AppleChangeTools.property("The event's name, as the person would write it."),
                "start": AppleChangeTools.property("When it starts, local time: YYYY-MM-DDTHH:MM.",
                                                   format: "date-time"),
                "end": AppleChangeTools.property("When it ends, local time; one hour after the start if left out.",
                                                 format: "date-time"),
            ], required: ["title", "start"])),
        effect: .changes, title: "Add an event", note: "Calendar")

    public static let addReminder = ToolSpec(
        definition: ToolDefinition(
            name: "add_reminder",
            description: "Add a reminder to the person's to-dos in Mference (also in Apple Reminders when they "
                + "turned that on). The person may be asked to allow it first.",
            parameters: AppleChangeTools.schema([
                "title": AppleChangeTools.property("What to do, as a short line."),
                "due": AppleChangeTools.property("The day it is due, YYYY-MM-DD; leave out for no day.",
                                                 format: "date"),
            ], required: ["title"])),
        effect: .changes, title: "Add a reminder", note: "To-dos and Reminders")

    public var tools: [ToolSpec] { [Self.createEvent, Self.addReminder] }

    @MainActor public func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? {
        let calendar = calendar
        return AppleChangeTools.Session { call in
            switch call.name {
            case Self.createEvent.name: await Self.createEvent(call, in: calendar)
            case Self.addReminder.name: await Self.addReminder(call, in: calendar)
            default: AppleChangeTools.failure("There is no tool named \(call.name).")
            }
        }
    }

    public func presentation(of call: ToolCall) -> ToolPresentation {
        let title = AppleChangeTools.string(call, "title") ?? ""
        if call.name == Self.addReminder.name {
            let due = AppleChangeTools.string(call, "due")
            return ToolPresentation(title: Self.addReminder.title,
                                    summary: [title, due].compactMap { $0 }.joined(separator: " · "),
                                    kind: .reminder)
        }
        let start = AppleChangeTools.string(call, "start") ?? ""
        let end = AppleChangeTools.string(call, "end")
        return ToolPresentation(title: Self.createEvent.title, summary: "\(title) · \(start)", kind: .event,
                                preview: [title, end.map { "\(start) – \($0)" } ?? start].joined(separator: "\n"))
    }

    static func createEvent(_ call: ToolCall, in calendar: CalendarWeekModel) async -> ToolOutcome {
        guard let title = AppleChangeTools.string(call, "title"),
              let startText = AppleChangeTools.string(call, "start"),
              let start = AppleChangeTools.dateTime(startText) else {
            return AppleChangeTools.failure("create_event needs a title and a start written YYYY-MM-DDTHH:MM.")
        }
        var end = start.addingTimeInterval(3600)
        if let endText = AppleChangeTools.string(call, "end") {
            guard let parsed = AppleChangeTools.dateTime(endText), parsed > start else {
                return AppleChangeTools.failure("The end must be a time after the start, written YYYY-MM-DDTHH:MM.")
            }
            end = parsed
        }
        guard let event = await calendar.addEvent(title: title, start: start, end: end) else {
            let reason = await MainActor.run { () -> String in
                let message = calendar.errorMessage ?? "Calendar access was not given."
                calendar.clearError()
                return message
            }
            return AppleChangeTools.failure("The event was not added: \(reason)")
        }
        return ToolOutcome(content: "Added \u{201C}\(event.title)\u{201D} to Calendar (\(event.calendarName)): "
            + "\(AppleChangeTools.spoken(event.start)) to \(AppleChangeTools.spoken(event.end)).")
    }

    static func addReminder(_ call: ToolCall, in calendar: CalendarWeekModel) async -> ToolOutcome {
        guard let title = AppleChangeTools.string(call, "title") else {
            return AppleChangeTools.failure("add_reminder needs a title.")
        }
        var due: Date?
        if let dueText = AppleChangeTools.string(call, "due") {
            guard let day = AppleChangeTools.day(dueText) else {
                return AppleChangeTools.failure("due must be a date written YYYY-MM-DD.")
            }
            due = day
        }
        let todo = TodoItem(title: title, due: due, source: ItemSource(kind: .manual, label: "Added in a chat"))
        let toReminders = await MainActor.run { () -> Bool in
            calendar.addTodo(todo)
            return calendar.remindersSyncEnabled
        }
        let when = due.map { ", due \(AppleChangeTools.spoken($0, time: false))" } ?? ""
        return ToolOutcome(content: "Added the reminder \u{201C}\(title)\u{201D} to To-dos\(when)"
            + (toReminders ? "; it goes to Apple Reminders too." : "."))
    }
}

// MARK: - Notes

/// Creates a note in Notes, through the one Notes store.
public struct NoteChangePlugin: ToolPlugin {
    public let notes: NoteStore

    public init(notes: NoteStore) {
        self.notes = notes
    }

    public var id: String { "notes" }
    public var title: String { "Notes" }
    public var symbol: String { "note.text" }

    public static let createNote = ToolSpec(
        definition: ToolDefinition(
            name: "create_note",
            description: "Create a new note in Mference's Notes. The person may be asked to allow it first.",
            parameters: AppleChangeTools.schema([
                "title": AppleChangeTools.property("The note's title."),
                "text": AppleChangeTools.property("The note's text; a new line starts a new paragraph."),
            ], required: ["title", "text"])),
        effect: .changes, title: "Create a note", note: "Notes")

    public var tools: [ToolSpec] { [Self.createNote] }

    @MainActor public func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? {
        let notes = notes
        return AppleChangeTools.Session { call in
            guard call.name == Self.createNote.name else {
                return AppleChangeTools.failure("There is no tool named \(call.name).")
            }
            return await Self.createNote(call, in: notes)
        }
    }

    public func presentation(of call: ToolCall) -> ToolPresentation {
        ToolPresentation(title: Self.createNote.title, summary: AppleChangeTools.string(call, "title") ?? "",
                         kind: .note, preview: AppleChangeTools.string(call, "text"))
    }

    static func createNote(_ call: ToolCall, in notes: NoteStore) async -> ToolOutcome {
        guard let title = AppleChangeTools.string(call, "title"), let text = AppleChangeTools.string(call, "text") else {
            return AppleChangeTools.failure("create_note needs a title and some text.")
        }
        let body = text.components(separatedBy: .newlines).map { line in
            NoteDocument.Block.paragraph(runs: line.isEmpty ? [] : [TextRun(line)])
        }
        let error = await MainActor.run { () -> String? in
            do {
                let note = try notes.createNote(title: title)
                try notes.save(.titled(title, body: body), to: note)
                return nil
            } catch {
                return error.localizedDescription
            }
        }
        if let error { return AppleChangeTools.failure("The note was not created: \(error)") }
        return ToolOutcome(content: "Created the note \u{201C}\(title)\u{201D} in Notes.")
    }
}

// MARK: - Mail

/// Puts a new message in Mail's compose card for the person to read, change
/// and send. Never sends: the composer sends only from its Send button.
public struct MailDraftPlugin: ToolPlugin {
    public let composer: MailComposer

    public init(composer: MailComposer) {
        self.composer = composer
    }

    public var id: String { "mail" }
    public var title: String { "Mail" }
    public var symbol: String { "envelope" }

    public static let draftMail = ToolSpec(
        definition: ToolDefinition(
            name: "draft_mail",
            description: "Write a new email as a draft in Mference's Mail, for the person to review and send "
                + "themselves. It is never sent from here. The person may be asked to allow it first.",
            parameters: AppleChangeTools.schema([
                "to": AppleChangeTools.property("Who it is for: email addresses, separated by commas."),
                "subject": AppleChangeTools.property("The subject line."),
                "body": AppleChangeTools.property("The message."),
            ], required: ["subject", "body"])),
        effect: .changes, title: "Draft an email", note: "Mail, never sent")

    public var tools: [ToolSpec] { [Self.draftMail] }

    @MainActor public func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? {
        let composer = composer
        return AppleChangeTools.Session { call in
            guard call.name == Self.draftMail.name else {
                return AppleChangeTools.failure("There is no tool named \(call.name).")
            }
            return await Self.draftMail(call, in: composer)
        }
    }

    public func presentation(of call: ToolCall) -> ToolPresentation {
        let to = AppleChangeTools.string(call, "to")
        let subject = AppleChangeTools.string(call, "subject") ?? ""
        return ToolPresentation(title: Self.draftMail.title,
                                summary: to.map { "To \($0): \(subject)" } ?? subject,
                                kind: .mailDraft, preview: AppleChangeTools.string(call, "body"))
    }

    static func draftMail(_ call: ToolCall, in composer: MailComposer) async -> ToolOutcome {
        guard let subject = AppleChangeTools.string(call, "subject"),
              let body = AppleChangeTools.string(call, "body") else {
            return AppleChangeTools.failure("draft_mail needs a subject and a body.")
        }
        let to = AppleChangeTools.string(call, "to") ?? ""
        let placed = await MainActor.run { () -> Bool in
            // Never write over a draft the person has started.
            let blank = composer.to.isEmpty && composer.subject.isEmpty
                && composer.body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            guard !composer.isOpen || blank else { return false }
            composer.to = to
            composer.subject = subject
            composer.body = body
            composer.open()
            return true
        }
        guard placed else {
            return AppleChangeTools.failure("A draft is already open in Mail, so this one was not written. Ask "
                + "the person to send or discard it first.")
        }
        return ToolOutcome(content: "The draft \u{201C}\(subject)\u{201D} is open in Mail"
            + (to.isEmpty ? "" : " to \(to)") + ", not sent. The person reviews and sends it.")
    }
}
