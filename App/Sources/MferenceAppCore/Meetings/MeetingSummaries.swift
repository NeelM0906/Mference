import Foundation
import Observation
import SwiftData

/// Where a to-do made from an action item goes: the Calendar to-dos
/// (`CalendarWeekModel`), which sync with Reminders as Calendar decided.
@MainActor
public protocol MeetingTodoSink: AnyObject {
    /// One local save. Nil means no change committed, zero means every
    /// assignment was already handled (including by an earlier app version).
    func addMeetingTodos(_ batch: [(todo: TodoItem, legacyReference: String)]) -> Int?
}

extension CalendarWeekModel: MeetingTodoSink {}

/// The summaries of meeting and file notes (spec 4.5, 6.5): runs them one
/// at a time after waiting for a running chat, writes the sections into the
/// note, names the note, and handles Retry, Redo (after a confirm) and Add
/// to To-dos. `AppServices` holds one; views observe it.
@MainActor
@Observable
public final class MeetingSummaries {
    public enum Status: Sendable, Hashable {
        case none
        /// Behind another note's summary.
        case queued
        /// A chat answer is being written; the summary starts after it.
        case waitingForChat
        /// Mference is writing it; the step shows on long meetings.
        case writing(MeetingSummarizer.Step?)
        case written
        /// "Couldn't write a summary", with Retry.
        case failed(String)
    }

    /// The label next to the Summary heading.
    public static let writtenLabel = "Written by Mference on this Mac"
    public static let waitingLabel = "Waiting for chat to finish"

    /// The note whose Redo asks for a confirm now (the UI shows the dialog).
    public private(set) var redoConfirmation: UUID?
    /// A kind switch that would lose the person's changes to the summary.
    public struct KindSwitch: Sendable, Hashable {
        public let noteID: UUID
        public let kind: RecordingKind
    }
    /// The switch that asks for a confirm now (the UI shows the dialog).
    public private(set) var switchConfirmation: KindSwitch?

    public static func switchTitle(for kind: RecordingKind) -> String { "Rewrite as a \(kind.label)?" }
    public static let switchMessage = "Your changes to this summary will be lost."
    private var statuses: [UUID: Status] = [:]
    public private(set) var todoImportErrors: [UUID: String] = [:]
    /// Detections by note, read once per transcript.
    @ObservationIgnored private var detections: [UUID: RecordingKindDetection] = [:]
    /// Bumped when a note's kind changes, so views re-read it.
    private var kindRevision = 0

    @ObservationIgnored private let engine: any EngineServicing
    @ObservationIgnored private let summarizer: MeetingSummarizer
    @ObservationIgnored private let assistant: (any AppleModelServicing)?
    @ObservationIgnored private let context: ModelContext
    @ObservationIgnored private let writer: any MeetingNoteWriting
    @ObservationIgnored private let todos: (any MeetingTodoSink)?
    @ObservationIgnored private let now: @Sendable () -> Date
    @ObservationIgnored private let locale: Locale
    @ObservationIgnored private let timeZone: TimeZone
    @ObservationIgnored private var queue: [(noteID: UUID, redo: Bool)] = []
    @ObservationIgnored private var runner: Task<Void, Never>?

    public init(engine: any EngineServicing, summarizer: MeetingSummarizer, assistant: (any AppleModelServicing)?,
                writer: any MeetingNoteWriting, todos: (any MeetingTodoSink)?,
                now: @escaping @Sendable () -> Date = { Date.now }, locale: Locale = .current,
                timeZone: TimeZone = .current) {
        self.engine = engine
        self.summarizer = summarizer
        self.assistant = assistant
        self.context = writer.context
        self.writer = writer
        self.todos = todos
        self.now = now
        self.locale = locale
        self.timeZone = timeZone
    }

    // MARK: Status

    public func status(for noteID: UUID) -> Status {
        if let status = statuses[noteID] { return status }
        guard let record = fetchNote(noteID)?.recording else { return .none }
        switch record.summaryState {
        case .written: return .written
        // Writing with nothing running here: the app quit while it ran.
        case .failed, .writing: return .failed(MeetingSummaryError.unreadableAnswer.message)
        case .pending:
            // Asked for while the file still transcribes: it runs when the
            // transcript is in. Otherwise the app quit while it ran: Retry.
            return Self.isTranscribing(record) ? .queued : .failed(MeetingSummaryError.unreadableAnswer.message)
        case .none: return .none
        }
    }

    // MARK: Kind

    /// What the transcript was detected as when its summary was written,
    /// with the reason shown beside the switcher. Nil means not detected
    /// yet: detection runs only when a summary is written, so a note
    /// summarized before kinds keeps its summary until it is written again.
    public func detection(for noteID: UUID) -> RecordingKindDetection? {
        if let cached = detections[noteID] { return cached }
        guard let record = fetchNote(noteID)?.recording, let stored = record.detectedKind else { return nil }
        // The reason is not stored; the detector is deterministic, so it is
        // read again, and left out if this build's detector disagrees.
        let again = RecordingKindDetector.detect(record.segments, recordedAsMeeting: record.note?.kind == .meeting)
        let detection = again.kind == stored ? again : RecordingKindDetection(kind: stored, reason: "")
        detections[noteID] = detection
        return detection
    }

    /// The kind the summary is (or will be) written as: the person's pick,
    /// else the detected one.
    public func kind(for noteID: UUID) -> RecordingKind {
        _ = kindRevision
        return fetchNote(noteID)?.recording?.chosenKind ?? detection(for: noteID)?.kind ?? .meeting
    }

    /// The switcher: keeps the person's pick (nil again when it is the
    /// detected kind) and writes the summary again in that shape. A summary
    /// being written finishes first; the new one follows. If the person
    /// changed the written summary (ticked, edited or added to it), the
    /// switch asks first (`switchConfirmation`), since the rewrite replaces it.
    public func setKind(_ kind: RecordingKind, for noteID: UUID) {
        guard let record = fetchNote(noteID)?.recording, self.kind(for: noteID) != kind else { return }
        if !isInFlight(noteID), writer.summaryText(in: noteID) != nil,
           !MeetingSummaryDigest.isUnchanged(record, noteID: noteID, writer: writer) {
            switchConfirmation = KindSwitch(noteID: noteID, kind: kind)
            return
        }
        applyKind(kind, to: noteID)
    }

    public func confirmSwitch() {
        guard let pending = switchConfirmation else { return }
        switchConfirmation = nil
        applyKind(pending.kind, to: pending.noteID)
    }

    /// Cancel keeps the kind and the summary as they are.
    public func cancelSwitch() { switchConfirmation = nil }

    private func isInFlight(_ noteID: UUID) -> Bool {
        switch statuses[noteID] {
        case .queued?, .waitingForChat?, .writing?: true
        default: false
        }
    }

    private func applyKind(_ kind: RecordingKind, to noteID: UUID) {
        guard let record = fetchNote(noteID)?.recording, self.kind(for: noteID) != kind else { return }
        record.chosenKind = kind == detection(for: noteID)?.kind ? nil : kind
        try? context.save()
        kindRevision += 1
        if case .writing? = statuses[noteID] {
            rerun.insert(noteID)
            return
        }
        if queue.contains(where: { $0.noteID == noteID }) { return }
        if statuses[noteID] == .waitingForChat { return }
        enqueue(noteID, redo: record.summaryState == .written)
    }

    /// Notes whose kind changed while their summary was being written.
    @ObservationIgnored private var rerun: Set<UUID> = []

    // MARK: Running

    /// Queues the note's summary (after a meeting, or Retry).
    public func summarize(_ noteID: UUID) { enqueue(noteID, redo: false) }

    public func retry(_ noteID: UUID) { enqueue(noteID, redo: false) }

    /// Redo replaces the summary and action items only after a confirm.
    public func requestRedo(_ noteID: UUID) { redoConfirmation = noteID }

    public func confirmRedo() {
        guard let noteID = redoConfirmation else { return }
        redoConfirmation = nil
        enqueue(noteID, redo: true)
    }

    public func cancelRedo() { redoConfirmation = nil }

    /// At launch, after recovery: summaries left pending on finished notes
    /// (a meeting ended at quit, or a summary the app quit in) run now.
    /// Notes still transcribing get theirs when the transcript is in.
    @discardableResult
    public func resumePending() -> [UUID] {
        let pending = RecordingSummaryState.pending.rawValue
        let records = (try? context.fetch(FetchDescriptor<NoteRecording>(
            predicate: #Predicate { $0.summaryStateRawValue == pending }))) ?? []
        var resumed: [UUID] = []
        for record in records {
            guard let note = record.note, note.deletedAt == nil, record.endedAt != nil, !Self.isTranscribing(record)
            else { continue }
            summarize(note.id)
            resumed.append(note.id)
        }
        return resumed
    }

    /// Waits until every queued summary has finished (tests, quit).
    public func waitUntilIdle() async {
        while let runner { await runner.value }
    }

    private func enqueue(_ noteID: UUID, redo: Bool) {
        guard !queue.contains(where: { $0.noteID == noteID }) else { return }
        // A written summary is replaced only by Redo (after its confirm) or a
        // kind switch (which asks first when the person changed the summary).
        if !redo, fetchNote(noteID)?.recording?.summaryState == .written { return }
        if case .writing? = statuses[noteID] { return }
        if statuses[noteID] == .waitingForChat { return }
        queue.append((noteID, redo))
        statuses[noteID] = .queued
        guard runner == nil else { return }
        runner = Task { [weak self] in
            while let self, !self.queue.isEmpty {
                let job = self.queue.removeFirst()
                await self.run(job.noteID, redo: job.redo)
                // The kind changed while it ran: write it again in the new shape.
                if self.rerun.remove(job.noteID) != nil, self.liveRecord(job.noteID) != nil {
                    self.queue.append((job.noteID, true))
                    self.statuses[job.noteID] = .queued
                }
            }
            self?.runner = nil
        }
    }

    private func run(_ noteID: UUID, redo: Bool) async {
        guard let first = liveRecord(noteID) else {
            statuses[noteID] = nil
            return
        }
        // A file still transcribing: its transcript triggers the summary.
        guard !Self.isTranscribing(first) else {
            first.summaryState = .pending
            try? context.save()
            statuses[noteID] = nil
            return
        }
        // A body this build may not write: don't run Mference for nothing.
        guard writer.canWrite(noteID) else {
            first.summaryState = .failed
            try? context.save()
            statuses[noteID] = .failed(MeetingSummaryError.readOnlyNote.message)
            return
        }
        if engine.status.isGenerating {
            statuses[noteID] = .waitingForChat
            for await status in engine.statusUpdates() where !status.isGenerating { break }
        }
        // Every wait can outlast the note (Empty trash): look it up again.
        guard let record = liveRecord(noteID) else {
            statuses[noteID] = nil
            return
        }
        statuses[noteID] = .writing(nil)
        // Stored as writing until it ends: if the app dies while Mference runs,
        // the next launch shows Retry instead of trying again by itself
        // every launch (`resumePending()` only resumes pending).
        record.summaryState = .writing
        try? context.save()
        let segments = record.segments
        let speakers = record.speakers
        let notes = writer.personalNotes(in: noteID)
        detections[noteID] = nil
        let detected = RecordingKindDetector.detect(segments, recordedAsMeeting: record.note?.kind == .meeting)
        detections[noteID] = detected
        record.detectedKind = detected.kind
        let kind = record.chosenKind ?? detected.kind
        try? context.save()
        let outcome: Result<MeetingSections, any Error>
        do {
            outcome = .success(try await summarizer.summarize(segments: segments, speakers: speakers, kind: kind,
                                                              notes: notes) {
                [weak self] step in
                await MainActor.run { self?.statuses[noteID] = .writing(step) }
            })
        } catch {
            outcome = .failure(error)
        }
        guard let record = liveRecord(noteID) else {
            statuses[noteID] = nil
            return
        }
        do {
            var sections = try outcome.get()
            // Speakers renamed while it was written: the summary used the old names.
            let names = Dictionary(record.speakers.map { ($0.id, $0.name) }, uniquingKeysWith: { first, _ in first })
            for speaker in speakers {
                if let name = names[speaker.id], name != speaker.name {
                    sections = MeetingBlocks.renaming(sections, from: speaker.name, to: name)
                }
            }
            try writer.replaceMeetingSections(sections, in: noteID)
            record.summaryDigestRawValue = MeetingSummaryDigest.current(in: noteID, writer: writer)
            // New action items: they can be added to To-dos again (also after
            // a failed switch, which runs as a retry, not a redo).
            record.todosAddedAt = nil
            todoImportErrors[noteID] = nil
            record.summaryState = .written
            try? context.save()
            if !redo { await nameNote(noteID, from: sections) }
            statuses[noteID] = .written
        } catch MeetingSummaryError.emptyTranscript {
            record.summaryState = .none
            try? context.save()
            statuses[noteID] = Status.none
        } catch {
            record.summaryState = .failed
            try? context.save()
            statuses[noteID] = .failed(MeetingSummaryError.unreadableAnswer.message)
        }
    }

    /// The note's recording if the note still exists (it can be deleted for
    /// good while a summary waits or runs).
    private func liveRecord(_ noteID: UUID) -> NoteRecording? {
        guard let note = fetchNote(noteID), !note.isDeleted, let record = note.recording, !record.isDeleted
        else { return nil }
        return record
    }

    static func isTranscribing(_ record: NoteRecording) -> Bool {
        switch record.transcriptionState {
        case .queued, .running, .live: true
        case .none, .done, .failed: false
        }
    }

    /// Apple's model writes the title from the summary (Mference when it is off
    /// or unavailable, inside `AppleModelService`); the time-stamped default
    /// stays if both fail, or if the person already named the note.
    private func nameNote(_ noteID: UUID, from sections: MeetingSections) async {
        guard let assistant, let note = fetchNote(noteID), isDefaultTitle(note) else { return }
        guard let result = try? await assistant.title(for: sections.gist) else { return }
        let title = result.value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty, let current = fetchNote(noteID), isDefaultTitle(current) else { return }
        try? writer.setTitle(title, of: noteID)
    }

    private func isDefaultTitle(_ note: Note) -> Bool {
        let title = note.title.trimmingCharacters(in: .whitespacesAndNewlines)
        if title.isEmpty { return true }
        guard let record = note.recording else { return false }
        if let file = record.sourceFileName { return title == MeetingCopy.fileTitle(file) }
        return title == MeetingCopy.defaultTitle(record.startedAt, locale: locale, timeZone: timeZone)
    }

    // MARK: Add to To-dos

    /// The Action items checklist rows as they stand in the note now.
    public func actionItems(for noteID: UUID) -> [MeetingActionItemRow] {
        writer.actionItems(in: noteID)
    }

    /// "Add n to To-dos": the unchecked action items now in the note.
    public func uncheckedActionItemCount(for noteID: UUID) -> Int {
        writer.actionItems(in: noteID).filter { !$0.isDone }.count
    }

    /// The button reads "Added to To-dos".
    public func todosAdded(for noteID: UUID) -> Bool {
        fetchNote(noteID)?.recording?.todosAddedAt != nil
    }

    /// One to-do per unchecked action item, once per summary. Returns how many were added.
    @discardableResult
    public func addActionItemsToTodos(for noteID: UUID) -> Int {
        guard let todos, let note = fetchNote(noteID), note.deletedAt == nil,
              let record = note.recording, record.todosAddedAt == nil
        else { return 0 }
        let rows = writer.actionItems(in: noteID).filter { !$0.isDone }
        guard !rows.isEmpty else { return 0 }
        let label = note.title.isEmpty ? "Meeting" : note.title
        let created = now()
        let batch = rows.map { row in
            let item = row.item
            let owner = item.owner?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            // Length prefixes keep punctuation in names and tasks unambiguous.
            // A renamed note or reordered summary still identifies the same work.
            let fields = [item.text, owner, item.separateDue ?? ""].map { "\($0.utf8.count):\($0)" }.joined()
            let source = ItemSource(kind: .meeting, label: owner.isEmpty ? label : "\(label) · \(owner)",
                                    reference: "note-v2:\(noteID.uuidString):\(fields)")
            return (todo: TodoItem(title: Self.todoTitle(item), source: source, createdAt: created),
                    legacyReference: "note:\(noteID.uuidString):\(item.text)")
        }
        guard let added = todos.addMeetingTodos(batch) else {
            todoImportErrors[noteID] = "Couldn’t save these to-dos. Try adding them again."
            return 0
        }
        record.todosAddedAt = created
        do {
            try context.save()
            todoImportErrors[noteID] = nil
        } catch {
            // The planner already committed. A retry can safely finish the
            // note receipt without creating any duplicate to-dos.
            record.todosAddedAt = nil
            todoImportErrors[noteID] = "The to-dos are saved, but the note couldn’t be updated. Try adding again."
        }
        return added
    }

    /// A to-do's title: the action item, with the due text the recording
    /// named ("Send the deck (due Friday)"). A to-do's due is a date, and
    /// "Friday" or "before the beta" is not one, so it stays in words.
    static func todoTitle(_ item: MeetingActionItem) -> String {
        guard let due = item.separateDue else { return item.text }
        return "\(item.text) (due \(due))"
    }

    private func fetchNote(_ id: UUID) -> Note? {
        try? context.fetch(FetchDescriptor<Note>(predicate: #Predicate { $0.id == id })).first
    }
}
