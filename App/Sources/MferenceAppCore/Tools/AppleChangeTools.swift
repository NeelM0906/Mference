import Foundation

/// The chat's tools for this Mac's own apps (harness D1): events in
/// Calendar (find, add, edit, delete), a reminder in To-dos, a note, and a
/// mail draft. The pipeline decides each by its effect: finding events
/// reads; adds and edits are `.changes` (Read only refuses them, Ask first
/// asks, Allow changes runs them); deleting an event asks in every mode
/// that allows it. Nothing here sends anything: a mail is left as a draft
/// in Mail's compose card for the person to send.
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
                 "additionalProperties": .bool(false), "required": .array(required.map(ToolJSON.string))])
    }

    static func flag(_ description: String) -> ToolJSON {
        .object(["type": .string("boolean"), "description": .string(description)])
    }

    /// A true boolean argument (false when missing).
    static func flag(_ call: ToolCall, _ key: String) -> Bool {
        guard case .object(let object) = call.arguments, case .bool(let value)? = object[key] else { return false }
        return value
    }

    /// A string argument as given, empty included (nil when missing).
    static func rawString(_ call: ToolCall, _ key: String) -> String? {
        guard case .object(let object) = call.arguments, case .string(let value)? = object[key] else { return nil }
        return value
    }

    /// Preserve leading spaces, indentation and final line breaks in the preview and the saved text.
    static func body(_ call: ToolCall, _ key: String) -> String? {
        guard let text = rawString(call, key), !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return nil }
        return text
    }

    static func titleProblem(_ call: ToolCall) -> String? {
        guard let title = rawString(call, "title"), !ToolArguments.isSingleLine(title) else { return nil }
        return "The title must be one non-empty line."
    }

    /// "15:45".
    static func clock(_ date: Date, timeZone: TimeZone = .current) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_GB_POSIX")
        formatter.timeZone = timeZone
        formatter.dateFormat = "HH:mm"
        return formatter.string(from: date)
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
        // Refuse nonexistent days and missing wall times during a daylight-saving transition.
        guard let date = calendar.date(from: parts), calendar.date(date, matchesComponents: parts) else {
            return nil
        }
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

/// Calendar and To-dos through the model the Calendar screen uses: finds,
/// adds, edits and deletes events, and adds to-dos. Calendar access is read
/// afresh for each call and asked through the broker while undecided; a
/// to-do goes to Reminders when the person turned Reminders sync on.
public struct CalendarChangePlugin: ToolPlugin {
    public let calendar: CalendarWeekModel

    public init(calendar: CalendarWeekModel) {
        self.calendar = calendar
    }

    public var id: String { "calendar" }
    public var title: String { "Calendar" }
    public var symbol: String { "calendar" }

    /// A calendar query proposed alongside a file search cannot yet
    /// incorporate the dates the files establish. Never replay it ourselves.
    static let waitingForFiles = "Calendar was not checked. Read the file results first. Only if the person asked "
        + "for a calendar check, call find_events separately for the relevant date. For conflicts, give "
        + "window_start and window_end and omit text."

    public static let findEvents = ToolSpec(
        definition: ToolDefinition(
            name: "find_events",
            description: "List events in Apple Calendar with IDs for edit_event and delete_event. If the date comes "
                + "from files, use search_files first. For conflicts, supply the proposed window_start and window_end "
                + "without a text filter. Give both time ranges and the overlap in minutes.",
            parameters: AppleChangeTools.schema([
                "from": AppleChangeTools.property("The first day, YYYY-MM-DD.", format: "date"),
                "to": AppleChangeTools.property("The last day, YYYY-MM-DD; the same as from if left out.",
                                                format: "date"),
                "text": AppleChangeTools.property("Only events whose title or place contains this."),
                "window_start": AppleChangeTools.property("For conflicts, the proposed start YYYY-MM-DDTHH:MM.",
                                                          format: "date-time"),
                "window_end": AppleChangeTools.property("With window_start, the proposed end. Returns overlaps only.",
                                                        format: "date-time"),
            ], required: ["from"])),
        effect: .reads, title: "Find events", note: "Calendar")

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

    public static let editEvent = ToolSpec(
        definition: ToolDefinition(
            name: "edit_event",
            description: "Change an event's title, time or place in the person's Apple Calendar. Its id must "
                + "come from create_event, edit_event or find_events in this chat; never guess or make one up, and "
                + "use find_events when you don't have it. For a repeating event only that occurrence changes, unless the person "
                + "clearly asked for every occurrence (whole_series). The person may be asked to allow it first.",
            parameters: AppleChangeTools.schema([
                "id": AppleChangeTools.property("The event's id, exactly as create_event, edit_event or find_events "
                                                + "gave it in this chat."),
                "current_title": AppleChangeTools.property("The event's title now, as that tool gave it."),
                "title": AppleChangeTools.property("A new title; leave out to keep it."),
                "start": AppleChangeTools.property("A new start, local time YYYY-MM-DDTHH:MM; the event keeps its "
                                                   + "length unless end is given too.", format: "date-time"),
                "end": AppleChangeTools.property("A new end, local time YYYY-MM-DDTHH:MM.", format: "date-time"),
                "location": AppleChangeTools.property("A new place; an empty text removes it."),
                "whole_series": AppleChangeTools.flag("true only when the person clearly asked to change every "
                                                      + "occurrence of a repeating event."),
            ], required: ["id", "current_title"])),
        effect: .changes, title: "Edit an event", note: "Calendar")

    public static let deleteEvent = ToolSpec(
        definition: ToolDefinition(
            name: "delete_event",
            description: "Delete an event from the person's Apple Calendar. Its id must come from create_event, "
                + "edit_event or find_events in this chat; never guess or make one up, and use find_events when you "
                + "don't have it. The person is always asked first. For a repeating event only that occurrence is deleted, unless "
                + "the person clearly asked for the whole series (whole_series).",
            parameters: AppleChangeTools.schema([
                "id": AppleChangeTools.property("The event's id, exactly as create_event, edit_event or find_events "
                                                + "gave it in this chat."),
                "current_title": AppleChangeTools.property("The event's title now, as that tool gave it."),
                "whole_series": AppleChangeTools.flag("true only when the person clearly asked to delete every "
                                                      + "occurrence of a repeating event."),
            ], required: ["id", "current_title"])),
        effect: .deletes, title: "Delete an event", note: "Calendar, asks every time")

    public static let addReminder = ToolSpec(
        definition: ToolDefinition(
            name: "add_reminder",
            description: "Add a reminder to the person's to-dos in Mference (also in Apple Reminders when they "
                + "turned that on). The person may be asked to allow it first.",
            parameters: AppleChangeTools.schema([
                "title": AppleChangeTools.property("What to do, as a short line."),
                "due": AppleChangeTools.property("The day it is due, YYYY-MM-DD; leave out for no day.",
                                                 format: "date"),
                "day_before": AppleChangeTools.property("For the day before an event, give its date YYYY-MM-DD instead of due.",
                                                        format: "date"),
            ], required: ["title"])),
        effect: .changes, title: "Add a reminder", note: "To-dos and Reminders")

    public var tools: [ToolSpec] {
        [Self.findEvents, Self.createEvent, Self.editEvent, Self.deleteEvent, Self.addReminder]
    }

    /// A calendar day can be 23 or 25 hours long.
    static func dayBefore(_ day: String, timeZone: TimeZone = .current) -> String? {
        var gregorian = Calendar(identifier: .gregorian)
        gregorian.timeZone = timeZone
        guard let date = AppleChangeTools.day(day, timeZone: timeZone),
              let previous = gregorian.date(byAdding: .day, value: -1, to: date) else { return nil }
        let parts = gregorian.dateComponents([.year, .month, .day], from: previous)
        guard let year = parts.year, let month = parts.month, let day = parts.day else { return nil }
        return String(format: "%04d-%02d-%02d", year, month, day)
    }

    private static func dueDay(_ call: ToolCall) -> String? {
        if let day = AppleChangeTools.string(call, "day_before") { return dayBefore(day) }
        return AppleChangeTools.string(call, "due")
    }

    static func window(_ call: ToolCall) -> Range<Date>? {
        guard let first = AppleChangeTools.string(call, "window_start"), let start = AppleChangeTools.dateTime(first),
              let last = AppleChangeTools.string(call, "window_end"), let end = AppleChangeTools.dateTime(last),
              start < end else { return nil }
        return start..<end
    }

    public func argumentProblem(_ call: ToolCall) -> String? {
        if let problem = AppleChangeTools.titleProblem(call) { return problem }
        if let start = AppleChangeTools.string(call, "start").flatMap({ AppleChangeTools.dateTime($0) }),
           let end = AppleChangeTools.string(call, "end").flatMap({ AppleChangeTools.dateTime($0) }),
           end <= start {
            return "The end must be a time after the start, written YYYY-MM-DDTHH:MM."
        }
        if call.name == Self.addReminder.name, let event = AppleChangeTools.string(call, "day_before"),
           AppleChangeTools.string(call, "due") != nil || Self.dayBefore(event) == nil {
            return "Use either due or a valid event date in day_before."
        }
        if call.name == Self.findEvents.name,
           AppleChangeTools.string(call, "window_start") != nil || AppleChangeTools.string(call, "window_end") != nil,
           Self.window(call) == nil {
            return "Give both window_start and a later window_end."
        }
        return nil
    }

    @MainActor public func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? {
        let calendar = calendar
        return AppleChangeTools.Session { call in
            switch call.name {
            case Self.findEvents.name: await Self.findEvents(call, in: calendar)
            case Self.createEvent.name: await Self.createEvent(call, in: calendar)
            case Self.editEvent.name: await Self.editEvent(call, in: calendar)
            case Self.deleteEvent.name: await Self.deleteEvent(call, in: calendar)
            case Self.addReminder.name: await Self.addReminder(call, in: calendar)
            default: AppleChangeTools.failure("There is no tool named \(call.name).")
            }
        }
    }

    public func presentation(of call: ToolCall) -> ToolPresentation {
        let title = AppleChangeTools.string(call, "title") ?? ""
        switch call.name {
        case Self.addReminder.name:
            let due = Self.dueDay(call)
            return ToolPresentation(title: Self.addReminder.title,
                                    summary: [title, due].compactMap { $0 }.joined(separator: " · "),
                                    kind: .reminder)
        case Self.findEvents.name:
            let days = [AppleChangeTools.string(call, "from"), AppleChangeTools.string(call, "to")]
                .compactMap { $0 }.joined(separator: " – ")
            let text = AppleChangeTools.string(call, "text").map { " · \u{201C}\($0)\u{201D}" } ?? ""
            let start = AppleChangeTools.string(call, "window_start")
            let end = AppleChangeTools.string(call, "window_end")
            let preview = start.flatMap { first in end.map { "\(first) – \($0)" } }
            return ToolPresentation(title: Self.findEvents.title, summary: days + text, kind: .event, preview: preview)
        case Self.editEvent.name:
            let changes: [String?] = [
                AppleChangeTools.string(call, "title").map { "Title: \($0)" },
                AppleChangeTools.string(call, "start").map { "Start: \($0)" },
                AppleChangeTools.string(call, "end").map { "End: \($0)" },
                AppleChangeTools.rawString(call, "location").map { $0.isEmpty ? "No place" : "Place: \($0)" },
            ]
            return ToolPresentation(title: Self.editEvent.title, summary: Self.whichEvent(call), kind: .event,
                                    preview: changes.compactMap { $0 }.joined(separator: "\n"))
        case Self.deleteEvent.name:
            return ToolPresentation(title: Self.deleteEvent.title, summary: Self.whichEvent(call), kind: .event)
        default:
            let start = AppleChangeTools.string(call, "start") ?? ""
            let end = AppleChangeTools.string(call, "end")
            return ToolPresentation(title: Self.createEvent.title, summary: "\(title) · \(start)", kind: .event,
                                    preview: [title, end.map { "\(start) – \($0)" } ?? "\(start) · 1 hour"].joined(separator: "\n"))
        }
    }

    /// The card for an edit or a delete, read from Calendar without asking
    /// for access: the event's title, day and time, how far it reaches, and
    /// for an edit what changes, old → new. Falls back to the pure card when
    /// the event cannot be read or is not the one named (the call then
    /// refuses anyway).
    public func approvalPresentation(of call: ToolCall) async -> ToolPresentation {
        let pure = presentation(of: call)
        guard call.name == Self.editEvent.name || call.name == Self.deleteEvent.name,
              let id = AppleChangeTools.string(call, "id"),
              let currentTitle = AppleChangeTools.string(call, "current_title"),
              let event = await calendar.eventWithoutAsking(EventReference(id: id)), event.id == id,
              event.title.trimmingCharacters(in: .whitespacesAndNewlines)
                .compare(currentTitle, options: [.caseInsensitive, .diacriticInsensitive]) == .orderedSame
        else { return pure }
        let scope = event.occurrenceDate == nil ? ""
            : AppleChangeTools.flag(call, "whole_series") ? " · every occurrence in the series" : " · this occurrence only"
        let was = Self.when(event.start, event.end, allDay: event.isAllDay)
        let summary = "\u{201C}\(event.title)\u{201D} · \(was)\(scope)"
        guard call.name == Self.editEvent.name, case .success(let request) = Self.editRequest(call) else {
            return ToolPresentation(title: pure.title, summary: summary, kind: .event)
        }
        let times = Self.newTimes(request, for: event)
        let now = Self.when(times.start, times.end, allDay: event.isAllDay)
        let lines: [String?] = [
            request.title.map { "Title: \(event.title) → \($0)" },
            now == was ? nil : "When: \(was) → \(now)",
            request.location.map { "Place: \(event.location ?? "none") → \($0.isEmpty ? "none" : $0)" },
        ]
        return ToolPresentation(title: pure.title, summary: summary, kind: .event,
                                preview: lines.compactMap { $0 }.joined(separator: "\n"))
    }

    /// "“Standup” · this occurrence only": the event an edit or delete
    /// names, and for an occurrence of a repeating event how far it reaches.
    static func whichEvent(_ call: ToolCall) -> String {
        let name = "\u{201C}\(AppleChangeTools.string(call, "current_title") ?? "")\u{201D}"
        guard let id = AppleChangeTools.string(call, "id"), EventReference(id: id).occurrenceDate != nil else {
            return name
        }
        return name + (AppleChangeTools.flag(call, "whole_series")
            ? " · every occurrence in the series" : " · this occurrence only")
    }

    // MARK: Messages

    /// What the model reads when Calendar access is missing.
    static func noAccess(changing: Bool) -> String {
        "Mference doesn't have Calendar access, so "
            + (changing ? "nothing was changed" : "it can't see the person's events")
            + ". The person can allow it in System Settings › Privacy & Security › Calendars."
    }

    static func failure(_ error: any Error, id: String? = nil, changing: Bool = true) -> ToolOutcome {
        switch error as? CalendarServiceError {
        case .noAccess?:
            return AppleChangeTools.failure(noAccess(changing: changing))
        case .eventNotFound?:
            return AppleChangeTools.failure("There is no event with id \(id ?? "") in Calendar now. Use find_events "
                + "to find it again.")
        case .saveFailed(let detail)?:
            return AppleChangeTools.failure("Calendar could not save the change, so nothing was changed: \(detail)")
        case .seriesUnavailable?:
            return AppleChangeTools.failure("Calendar could not reach the whole repeating series, so nothing was "
                + "changed. Change one occurrence at a time, or the person can change the series in Calendar.")
        case nil:
            return AppleChangeTools.failure("Calendar could not do it: \(error.localizedDescription)")
        }
    }

    static func when(_ start: Date, _ end: Date, allDay: Bool = false) -> String {
        if allDay {
            let last = end.addingTimeInterval(-1)
            let first = AppleChangeTools.spoken(start, time: false)
            let lastDay = AppleChangeTools.spoken(last, time: false)
            return (first == lastDay ? first : "\(first) to \(lastDay)") + ", all day"
        }
        let sameDay = Calendar.current.isDate(start, inSameDayAs: end)
        return "\(AppleChangeTools.spoken(start)) to "
            + (sameDay ? AppleChangeTools.clock(end) : AppleChangeTools.spoken(end))
    }

    /// The checked intervals, in call order. Never quote event text or infer that an unchecked time is free.
    static func windowSummary(_ checks: [(window: Range<Date>, conflicts: Int?)]) -> String {
        checks.map { check in
            let time = when(check.window.lowerBound, check.window.upperBound)
            guard let count = check.conflicts else {
                return "\(time) — I couldn’t check this time because Calendar access was unavailable."
            }
            let detail = count == 0 ? "No blocking events found."
                : (count == 1 ? "1 blocking event." : "\(count) blocking events.")
            return "\(time) — \(detail)"
        }.joined(separator: "\n\n")
    }

    // MARK: Tools

    static func findEvents(_ call: ToolCall, in calendar: CalendarWeekModel) async -> ToolOutcome {
        guard let fromText = AppleChangeTools.string(call, "from"), let from = AppleChangeTools.day(fromText) else {
            return AppleChangeTools.failure("find_events needs from, a date written YYYY-MM-DD.")
        }
        var last = from
        if let toText = AppleChangeTools.string(call, "to") {
            guard let to = AppleChangeTools.day(toText), to >= from else {
                return AppleChangeTools.failure("to must be a date written YYYY-MM-DD, on or after from.")
            }
            last = to
        }
        guard let end = Calendar.current.date(byAdding: .day, value: 1, to: last),
              end.timeIntervalSince(from) <= 367 * 86_400 else {
            return AppleChangeTools.failure("Ask for at most a year of days at a time.")
        }
        let window = Self.window(call)
        if let window, window.lowerBound < from || window.upperBound > end {
            return AppleChangeTools.failure("The conflict window must fit the selected days. Check from and to.")
        }
        let events: [CalendarEvent]
        do {
            events = try await calendar.eventsForChat(from: from, to: end)
        } catch {
            return failure(error, changing: false)
        }
        let text = AppleChangeTools.string(call, "text")
        let matching = events.filter { event in
            if let window, max(window.lowerBound, event.start) >= min(window.upperBound, event.end) { return false }
            guard let text else { return true }
            return event.title.localizedCaseInsensitiveContains(text)
                || (event.location?.localizedCaseInsensitiveContains(text) ?? false)
        }
        let days = from == last ? "on \(AppleChangeTools.spoken(from, time: false))"
            : "from \(AppleChangeTools.spoken(from, time: false)) to \(AppleChangeTools.spoken(last, time: false))"
        let overlap = window.map { " overlapping \(when($0.lowerBound, $0.upperBound))" } ?? ""
        let matchingText = overlap + (text.map { " matching \u{201C}\($0)\u{201D}" } ?? "")
        func report(_ content: String) -> ToolOutcome {
            var outcome = ToolOutcome(content: content)
            if window != nil, text == nil { outcome.calendarBlockingCount = matching.count(where: \.blocksTime) }
            return outcome
        }
        guard !matching.isEmpty else {
            let scope = text == nil ? "Other times were not checked."
                : "For conflicts, check the relevant times without a text filter."
            return report("No events \(days)\(matchingText). \(scope)")
        }
        let lines = matching.map { event -> String in
            var parts = ["\(when(event.start, event.end, allDay: event.isAllDay))", "calendar \(event.calendarName)"]
            if !event.blocksTime {
                parts.append(event.isFree ? "marked free, does not block time" : "all-day listing, does not block time")
            } else if let window {
                let start = max(window.lowerBound, event.start)
                let seconds = Int(min(window.upperBound, event.end).timeIntervalSince(start))
                let minutes = seconds / 60
                let duration = seconds % 60 == 0 ? "\(minutes) minute\(minutes == 1 ? "" : "s")" : "\(seconds) seconds"
                parts.append("overlap \(duration)")
            }
            if let location = event.location, !location.isEmpty { parts.append("at \(location)") }
            if event.occurrenceDate != nil { parts.append("repeats") }
            if !event.isUserCalendar { parts.append("read-only calendar") }
            return "- \u{201C}\(event.title)\u{201D}: \(parts.joined(separator: "; ")) (id: \(event.id))"
        }
        return report("Events \(days)\(matchingText):\n" + lines.joined(separator: "\n"))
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
        do {
            let event = try await calendar.addEventForChat(title: title, start: start, end: end)
            return ToolOutcome(content: "Added \u{201C}\(event.title)\u{201D} to Calendar (\(event.calendarName)): "
                + "\(AppleChangeTools.spoken(event.start)) to \(AppleChangeTools.spoken(event.end)) (id: \(event.id)). "
                + "edit_event and delete_event take that id.")
        } catch {
            return failure(error)
        }
    }

    /// The event an edit or delete names, checked against the title the
    /// model read for it, so a stale or mistyped id never changes another.
    static func named(_ call: ToolCall, verb: String,
                      in calendar: CalendarWeekModel) async -> Result<(EventReference, CalendarEvent), ToolFailure> {
        guard let id = AppleChangeTools.string(call, "id"),
              let currentTitle = AppleChangeTools.string(call, "current_title") else {
            return .failure(ToolFailure(AppleChangeTools.failure(
                "\(verb) needs the event's id and current_title, as find_events gave them.")))
        }
        let reference = EventReference(id: id)
        let event: CalendarEvent
        do {
            event = try await calendar.eventForChat(reference)
        } catch {
            return .failure(ToolFailure(failure(error, id: id)))
        }
        // A repeating event's id without its occurrence part reaches the
        // series' first occurrence in EventKit, not the one meant.
        guard event.id == id else {
            return .failure(ToolFailure(AppleChangeTools.failure(
                "\u{201C}\(event.title)\u{201D} repeats, and id \(id) does not say which occurrence, so nothing was "
                    + "changed. Use find_events and give the id it lists for that day.")))
        }
        guard event.title.trimmingCharacters(in: .whitespacesAndNewlines)
            .compare(currentTitle, options: [.caseInsensitive, .diacriticInsensitive]) == .orderedSame else {
            return .failure(ToolFailure(AppleChangeTools.failure(
                "The event with id \(id) is \u{201C}\(event.title)\u{201D}, not \u{201C}\(currentTitle)\u{201D}, so "
                    + "nothing was changed. Use find_events to find the right one.")))
        }
        return .success((reference, event))
    }

    /// What an edit asks for, before the event is read.
    struct EditRequest {
        var title: String?
        var location: String?
        var start: Date?
        var end: Date?
    }

    static func editRequest(_ call: ToolCall) -> Result<EditRequest, ToolFailure> {
        var request = EditRequest(title: AppleChangeTools.string(call, "title"),
                                  location: AppleChangeTools.rawString(call, "location")
                                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
        if let text = AppleChangeTools.string(call, "start") {
            guard let date = AppleChangeTools.dateTime(text) else {
                return .failure(ToolFailure(AppleChangeTools.failure("start must be written YYYY-MM-DDTHH:MM.")))
            }
            request.start = date
        }
        if let text = AppleChangeTools.string(call, "end") {
            guard let date = AppleChangeTools.dateTime(text) else {
                return .failure(ToolFailure(AppleChangeTools.failure("end must be written YYYY-MM-DDTHH:MM.")))
            }
            request.end = date
        }
        guard request.title != nil || request.location != nil || request.start != nil || request.end != nil else {
            return .failure(ToolFailure(AppleChangeTools.failure(
                "edit_event needs at least one of title, start, end or location.")))
        }
        return .success(request)
    }

    /// The occurrence's new start and end: a new start alone keeps its length.
    static func newTimes(_ request: EditRequest, for event: CalendarEvent) -> (start: Date, end: Date) {
        let start = request.start ?? event.start
        let end = request.end ?? (request.start != nil
            ? start.addingTimeInterval(event.end.timeIntervalSince(event.start)) : event.end)
        return (start, end)
    }

    static func editEvent(_ call: ToolCall, in calendar: CalendarWeekModel) async -> ToolOutcome {
        let request: EditRequest
        switch editRequest(call) {
        case .failure(let failure): return failure.outcome
        case .success(let parsed): request = parsed
        }
        let reference: EventReference, event: CalendarEvent
        switch await named(call, verb: "edit_event", in: calendar) {
        case .failure(let failure): return failure.outcome
        case .success(let found): (reference, event) = found
        }
        let (start, end) = newTimes(request, for: event)
        guard end > start else {
            return AppleChangeTools.failure("The end must be after the start, so nothing was changed.")
        }
        let series = event.occurrenceDate != nil && AppleChangeTools.flag(call, "whole_series")
        // A series keeps its own length when only the start moves (an
        // occurrence moved on its own may have another).
        let change = EventChange(title: request.title, start: request.start,
                                 end: request.end ?? (series || request.start == nil ? nil : end),
                                 location: request.location)
        let changed: CalendarEvent
        do {
            changed = try await calendar.changeEventForChat(reference, change,
                                                            span: series ? .wholeSeries : .thisOccurrence)
        } catch {
            return failure(error, id: AppleChangeTools.string(call, "id"))
        }
        let scope = event.occurrenceDate == nil ? "" : series ? " (every occurrence)" : " (this occurrence only)"
        let place = (change.location ?? event.location).flatMap { $0.isEmpty ? nil : ", at \($0)" } ?? ""
        let day = series ? "On \(AppleChangeTools.spoken(event.occurrenceDate ?? start, time: false)) it is" : "It is"
        // An occurrence's id carries its original start: it stays the same
        // unless the whole series moved in time.
        let id = series && change.start != nil ? nil : series ? event.id : changed.id
        let named = id.map { " (id: \($0))." }
            ?? ". Its occurrences now start at other times, so their ids changed: use find_events before changing "
            + "it again."
        return ToolOutcome(content: "Changed \u{201C}\(event.title)\u{201D}\(scope). \(day) now \u{201C}"
            + "\(change.title ?? event.title)\u{201D}, \(when(start, end, allDay: event.isAllDay))\(place)\(named)")
    }

    static func deleteEvent(_ call: ToolCall, in calendar: CalendarWeekModel) async -> ToolOutcome {
        let reference: EventReference, event: CalendarEvent
        switch await named(call, verb: "delete_event", in: calendar) {
        case .failure(let failure): return failure.outcome
        case .success(let found): (reference, event) = found
        }
        let series = event.occurrenceDate != nil && AppleChangeTools.flag(call, "whole_series")
        do {
            try await calendar.deleteEventForChat(reference, span: series ? .wholeSeries : .thisOccurrence)
        } catch {
            return failure(error, id: AppleChangeTools.string(call, "id"))
        }
        let when = when(event.start, event.end, allDay: event.isAllDay)
        if series { return ToolOutcome(content: "Deleted every occurrence of \u{201C}\(event.title)\u{201D}.") }
        if event.occurrenceDate != nil {
            return ToolOutcome(content: "Deleted this occurrence of \u{201C}\(event.title)\u{201D} (\(when)); the "
                + "rest of the series stays.")
        }
        return ToolOutcome(content: "Deleted \u{201C}\(event.title)\u{201D} (\(when)) from Calendar.")
    }

    static let reminderNotSaved = "I couldn’t save the reminder to To-dos. No reminder was created."

    static func addReminder(_ call: ToolCall, in calendar: CalendarWeekModel) async -> ToolOutcome {
        guard let title = AppleChangeTools.string(call, "title") else {
            return AppleChangeTools.failure("add_reminder needs a title.")
        }
        var due: Date?
        if let dueText = dueDay(call) {
            guard let day = AppleChangeTools.day(dueText) else {
                return AppleChangeTools.failure("due must be a date written YYYY-MM-DD.")
            }
            due = day
        }
        let todo = TodoItem(title: title, due: due, source: ItemSource(kind: .manual, label: "Added in a chat"))
        let (saved, syncEnabled) = await MainActor.run {
            (calendar.storeTodo(todo), calendar.remindersSyncEnabled)
        }
        guard saved else { return AppleChangeTools.failure(reminderNotSaved) }
        let when = due.map { ", due \(AppleChangeTools.spoken($0, time: false))" } ?? ""
        var outcome = ToolOutcome(content: "Added the reminder \u{201C}\(title)\u{201D} to To-dos\(when)."
            + (syncEnabled ? " Apple Reminders sync is unconfirmed." : ""))
        outcome.localCommit = .reminderStored
        outcome.savedItemTitle = title
        return outcome
    }
}

/// A tool's early answer, carried through a `Result`.
struct ToolFailure: Error {
    let outcome: ToolOutcome
    init(_ outcome: ToolOutcome) { self.outcome = outcome }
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

    public func argumentProblem(_ call: ToolCall) -> String? {
        if let problem = AppleChangeTools.titleProblem(call) { return problem }
        return AppleChangeTools.body(call, "text") == nil ? "The note needs some text." : nil
    }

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
                         kind: .note, preview: AppleChangeTools.body(call, "text"))
    }

    static func createNote(_ call: ToolCall, in notes: NoteStore) async -> ToolOutcome {
        guard let title = AppleChangeTools.string(call, "title"), let text = AppleChangeTools.body(call, "text") else {
            return AppleChangeTools.failure("create_note needs a title and some text.")
        }
        let body = text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map { line in
            NoteDocument.Block.paragraph(runs: line.isEmpty ? [] : [TextRun(String(line))])
        }
        let error = await MainActor.run { () -> String? in
            do {
                try notes.createNote(title: title, body: body)
                return nil
            } catch {
                return error.localizedDescription
            }
        }
        if let error { return AppleChangeTools.failure("The note was not created: \(error)") }
        var outcome = ToolOutcome(content: "Created the note \u{201C}\(title)\u{201D} in Notes.")
        outcome.savedItemTitle = title
        return outcome
    }
}

// MARK: - Mail

/// Puts a new message in Mail's compose card for the person to read, change
/// and send. Never sends: the composer sends only from its Send button.
public struct MailDraftPlugin: ToolPlugin {
    public let composer: MailComposer
    static let draftAlreadyOpen = "A draft is already open in Mail, so this one was not written. Ask "
        + "the person to send or discard it first."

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
                "to": AppleChangeTools.property("One email address. Omit if unknown.", format: "email"),
                "subject": AppleChangeTools.property("The subject line.", format: "single-line"),
                "body": AppleChangeTools.property("The message."),
            ], required: ["subject", "body"])),
        effect: .changes, title: "Draft an email", note: "Mail, never sent")

    public var tools: [ToolSpec] { [Self.draftMail] }

    public func argumentProblem(_ call: ToolCall) -> String? {
        AppleChangeTools.body(call, "body") == nil ? "The message body is empty." : nil
    }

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
                                kind: .mailDraft, preview: AppleChangeTools.body(call, "body"))
    }

    static func draftMail(_ call: ToolCall, in composer: MailComposer) async -> ToolOutcome {
        guard let subject = AppleChangeTools.string(call, "subject"),
              let body = AppleChangeTools.body(call, "body") else {
            return AppleChangeTools.failure("draft_mail needs a subject and a body.")
        }
        let to = AppleChangeTools.string(call, "to") ?? ""
        let placed = await MainActor.run { () -> Bool in
            // Never write over a draft the person has started.
            guard !composer.hasContent, !composer.isLocked, !composer.canUndo else { return false }
            composer.to = to
            composer.subject = subject
            composer.body = body
            composer.open()
            return true
        }
        guard placed else {
            return AppleChangeTools.failure(draftAlreadyOpen)
        }
        var outcome = ToolOutcome(content: "The draft \u{201C}\(subject)\u{201D} is open in Mail"
            + (to.isEmpty ? "" : " to \(to)") + ", not sent. The person reviews and sends it.")
        outcome.localCommit = .draftPlaced
        return outcome
    }
}
