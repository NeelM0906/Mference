import Foundation
import SwiftData

/// The summary written into a meeting or file note (spec 4.5, 6.5), shaped
/// by the recording's kind: a meeting's what-happened paragraph, decisions
/// and action items; a talk's or lecture's overview, key ideas, takeaway and
/// quotes; a memo's summary bullets and to-dos (in `actionItems`). After
/// they are written they are ordinary note content: the person can edit or
/// tick them.
public struct MeetingSections: Sendable, Hashable, Codable {
    public var kind: RecordingKind
    /// A meeting's "What happened", or a talk's or lecture's "Overview".
    public var overview: String?
    /// Short bullets: a memo's summary (and summaries written before kinds).
    public var summary: [String]
    public var keyIdeas: [String]
    public var takeaway: String?
    public var quotes: [MeetingQuote]
    public var decisions: [String]
    /// A meeting's action items or a memo's to-dos.
    public var actionItems: [MeetingActionItem]

    public init(kind: RecordingKind = .meeting, overview: String? = nil, summary: [String] = [],
                keyIdeas: [String] = [], takeaway: String? = nil, quotes: [MeetingQuote] = [],
                decisions: [String] = [], actionItems: [MeetingActionItem] = []) {
        self.kind = kind
        self.overview = overview
        self.summary = summary
        self.keyIdeas = keyIdeas
        self.takeaway = takeaway
        self.quotes = quotes
        self.decisions = decisions
        self.actionItems = actionItems
    }

    enum CodingKeys: String, CodingKey {
        case kind, overview, summary, keyIdeas, takeaway, quotes, decisions, actionItems
    }

    /// Sections written before kinds (summary, decisions, action items
    /// only) decode as a meeting; every key is optional.
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(kind: try c.decodeIfPresent(RecordingKind.self, forKey: .kind) ?? .meeting,
                  overview: try c.decodeIfPresent(String.self, forKey: .overview),
                  summary: try c.decodeIfPresent([String].self, forKey: .summary) ?? [],
                  keyIdeas: try c.decodeIfPresent([String].self, forKey: .keyIdeas) ?? [],
                  takeaway: try c.decodeIfPresent(String.self, forKey: .takeaway),
                  quotes: try c.decodeIfPresent([MeetingQuote].self, forKey: .quotes) ?? [],
                  decisions: try c.decodeIfPresent([String].self, forKey: .decisions) ?? [],
                  actionItems: try c.decodeIfPresent([MeetingActionItem].self, forKey: .actionItems) ?? [])
    }

    /// The text a title is written from.
    public var gist: String {
        ([overview].compactMap { $0 } + summary + keyIdeas + [takeaway].compactMap { $0 }).joined(separator: "\n")
    }
}

/// A line quoted from a talk or lecture, at the transcript line it was said
/// in (its time chip plays from there).
public struct MeetingQuote: Sendable, Hashable, Codable {
    public var text: String
    /// Recording time, from the transcript line.
    public var time: TimeInterval
    /// The transcript line holding the quote; nil when none matched.
    public var segmentID: UUID?

    public init(text: String, time: TimeInterval, segmentID: UUID? = nil) {
        self.text = text
        self.time = time
        self.segmentID = segmentID
    }
}

/// One action item: what to do and, when the recording named them, who and by when.
public struct MeetingActionItem: Sendable, Hashable, Codable {
    public var text: String
    public var owner: String?
    /// When it is due, as said ("Friday", "before the beta").
    public var due: String?

    public init(text: String, owner: String? = nil, due: String? = nil) {
        self.text = text
        self.owner = owner
        self.due = due
    }

    /// A model may already have included the entire deadline (or a more
    /// precise version) in the task. Keep it there once, including on import.
    var separateDue: String? {
        guard let due = due?.trimmingCharacters(in: .whitespacesAndNewlines), !due.isEmpty else { return nil }
        let literal = NSRegularExpression.escapedPattern(for: due)
        let pattern = #"(?<![\p{L}\p{N}])"# + literal + #"(?![\p{L}\p{N}])"#
        return text.range(of: pattern, options: [.regularExpression, .caseInsensitive]) == nil ? due : nil
    }
}

/// An action-item checklist row as it stands in the note now.
public struct MeetingActionItemRow: Sendable, Hashable {
    public var item: MeetingActionItem
    public var isDone: Bool

    public init(item: MeetingActionItem, isDone: Bool) {
        self.item = item
        self.isDone = isDone
    }
}

/// How the meeting layer writes into a note's body and title. Notes (N1)
/// owns the document; `NoteStore` conforms (in `Meetings/`), so the meeting
/// layer never edits `bodyJSON` itself. Every call saves and keeps the note's
/// `updatedAt` and `searchText` right. Calls for a note that no longer exists
/// do nothing.
@MainActor
public protocol MeetingNoteWriting: AnyObject {
    /// The context the writer saves on. The meeting owners read and save
    /// recordings on this same context, so the open editor sees every write
    /// (one store, one context, one revision).
    var context: ModelContext { get }
    /// Creates an empty note of `kind` (`.meeting` or `.file`) in the
    /// writer's model context, so `MeetingSession` can attach its recording.
    func createNote(id: UUID, kind: NoteKind, title: String, createdAt: Date) throws
    func setTitle(_ title: String, of noteID: UUID) throws
    /// Writes the sections for the recording's kind (`MeetingBlocks`) at
    /// the top of the body, replacing the ones written before (Redo, or
    /// another kind); the person's own notes below stay.
    func replaceMeetingSections(_ sections: MeetingSections, in noteID: UUID) throws
    /// A speaker was renamed: the written sections say the new name.
    func renameSpeaker(from oldName: String, to newName: String, in noteID: UUID) throws
    /// Whether the note's body may be written (not from a newer version, not damaged).
    func canWrite(_ noteID: UUID) -> Bool
    /// The Action items checklist rows as they are now, in order.
    func actionItems(in noteID: UUID) -> [MeetingActionItemRow]
    /// The written summary as the body holds it now (its text, formatting
    /// and ticks, without its invisible end line), the same in every launch;
    /// nil when the note has none.
    func summaryText(in noteID: UUID) -> String?
    /// What the person typed in the note (outside the title and the
    /// sections), sent with the transcript to the summary.
    func personalNotes(in noteID: UUID) -> String
    /// Adds a paragraph at the end of the body ("Recording ended unexpectedly at 10:42").
    func appendParagraph(_ text: String, to noteID: UUID) throws
    /// Adds a Mark moment marker at the end of the body.
    func appendMarker(at time: TimeInterval, to noteID: UUID) throws
    /// The transcript changed: refresh the note's search text.
    func transcriptDidChange(in noteID: UUID)
    /// Deletes a note that never became one (a cancelled file) for good,
    /// with its recordings.
    func discardNote(_ noteID: UUID) async
}

/// A `MeetingNoteWriting` that keeps the written content in memory and the
/// note rows in a SwiftData context: tests, previews, and the app until
/// `NoteStore` conforms.
@MainActor
public final class InMemoryMeetingNoteWriter: MeetingNoteWriting {
    public struct Body: Sendable, Hashable {
        public var sections: MeetingSections?
        public var actionItems: [MeetingActionItemRow] = []
        public var paragraphs: [String] = []
        public var markers: [TimeInterval] = []
    }

    public let context: ModelContext
    public private(set) var bodies: [UUID: Body] = [:]
    public private(set) var searchRefreshes: [UUID: Int] = [:]
    /// The next write throws this (once).
    public var failNextWrite: (any Error)?

    public init(context: ModelContext) {
        self.context = context
    }

    public func body(of noteID: UUID) -> Body { bodies[noteID] ?? Body() }

    /// Ticks (or unticks) an action item, as the person would in the editor.
    public func setActionItem(at index: Int, done: Bool, in noteID: UUID) {
        guard bodies[noteID]?.actionItems.indices.contains(index) == true else { return }
        bodies[noteID]?.actionItems[index].isDone = done
    }

    public func createNote(id: UUID, kind: NoteKind, title: String, createdAt: Date) throws {
        try takeFailure()
        context.insert(Note(id: id, title: title, kind: kind, createdAt: createdAt))
        try context.save()
        bodies[id] = Body()
    }

    public func setTitle(_ title: String, of noteID: UUID) throws {
        try takeFailure()
        guard let note = note(noteID) else { return }
        note.title = title
        note.updatedAt = .now
        try context.save()
    }

    public func replaceMeetingSections(_ sections: MeetingSections, in noteID: UUID) throws {
        try takeFailure()
        guard note(noteID) != nil else { return }
        bodies[noteID, default: Body()].sections = sections
        bodies[noteID, default: Body()].actionItems = sections.actionItems.map {
            MeetingActionItemRow(item: $0, isDone: false)
        }
    }

    public func actionItems(in noteID: UUID) -> [MeetingActionItemRow] { body(of: noteID).actionItems }

    public func summaryText(in noteID: UUID) -> String? {
        guard let body = bodies[noteID], let sections = body.sections else { return nil }
        let rows = body.actionItems.map { "\($0.isDone) \(String(reflecting: $0.item))" }
        return ([String(reflecting: sections)] + rows).joined(separator: "\n")
    }

    public func renameSpeaker(from oldName: String, to newName: String, in noteID: UUID) throws {
        try takeFailure()
        guard let sections = bodies[noteID]?.sections else { return }
        let renamed = MeetingBlocks.renaming(sections, from: oldName, to: newName)
        let rows = bodies[noteID]?.actionItems ?? []
        bodies[noteID]?.sections = renamed
        bodies[noteID]?.actionItems = zip(renamed.actionItems, rows).map {
            MeetingActionItemRow(item: $0, isDone: $1.isDone)
        }
    }

    /// Notes whose body may not be written; tests set them.
    public var readOnlyNotes: Set<UUID> = []

    public func canWrite(_ noteID: UUID) -> Bool { !readOnlyNotes.contains(noteID) }

    /// Typed notes for the summary; tests set them.
    public var typedNotes: [UUID: String] = [:]

    public func personalNotes(in noteID: UUID) -> String { typedNotes[noteID] ?? "" }

    public func appendParagraph(_ text: String, to noteID: UUID) throws {
        try takeFailure()
        guard note(noteID) != nil else { return }
        bodies[noteID, default: Body()].paragraphs.append(text)
    }

    public func appendMarker(at time: TimeInterval, to noteID: UUID) throws {
        try takeFailure()
        guard note(noteID) != nil else { return }
        bodies[noteID, default: Body()].markers.append(time)
    }

    public func transcriptDidChange(in noteID: UUID) {
        searchRefreshes[noteID, default: 0] += 1
    }

    public func discardNote(_ noteID: UUID) async {
        guard let note = note(noteID) else { return }
        context.delete(note)
        try? context.save()
        bodies[noteID] = nil
    }

    private func note(_ id: UUID) -> Note? {
        try? context.fetch(FetchDescriptor<Note>(predicate: #Predicate { $0.id == id })).first
    }

    private func takeFailure() throws {
        if let error = failNextWrite {
            failNextWrite = nil
            throw error
        }
    }
}
