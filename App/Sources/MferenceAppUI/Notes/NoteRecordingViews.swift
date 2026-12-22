import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The finished meeting or transcribed file around its note (boards 4-5):
/// the player, the date / length / speaker chips (click one to rename the
/// speaker), "Summarised as" with the kind switcher and the Summary /
/// Transcript toggle, and one slim line for the summary ("Summary written
/// by Quick on this Mac · Redo", its progress, or its failure with Retry)
/// with Add to To-dos. The summary is the note's body; the Transcript tab
/// shows the whole transcript instead. N3's views over N4's MeetingSession
/// and MeetingSummaries.
struct NoteRecordingHeader: View {
    @State private var reviewing = false
    @Environment(ShellModel.self) private var shell: ShellModel?
    @Environment(ChatViewModel.self) private var chat: ChatViewModel?
    let model: NotesModel
    let note: Note
    let transcript: TranscriptModel
    let player: RecordingPlayerModel
    @Binding var tab: NoteRecordingTab

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Only once the audio is known to be there (no flash while it loads).
            if player.hasAudio == true {
                RecordingPlayerBar(player: player, transcript: transcript)
                Divider().overlay(MFColor.chromeDivider)
            }
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                if let recording = note.recording {
                    RecordingChips(startedAt: recording.startedAt, duration: recording.duration, transcript: transcript,
                                   locale: model.locale, timeZone: model.calendar.timeZone,
                                   canRename: model.showsSummaryActions(for: note))
                }
                kindRow
                if chat != nil, note.deletedAt == nil, !transcript.segments.isEmpty {
                    HStack {
                        Button("Review recap in Chat", systemImage: "slider.horizontal.3") { reviewing = true }
                        Spacer()
                        if let shell {
                            Button("Meetings", systemImage: "arrow.up.right") { shell.show(.meetings) }
                        }
                    }
                        .buttonStyle(.plain)
                        .font(MFFont.calloutEmphasis)
                        .foregroundStyle(MFColor.accent)
                        .sheet(isPresented: $reviewing) {
                            SourceReview(title: model.title(of: note),
                                         content: transcript.finalSegments.map {
                                             "\(VoiceFormat.clock($0.start)) \(transcript.speaker(for: $0).name) — \($0.text)"
                                         }.joined(separator: "\n"),
                                         instruction: "Lead with decisions and commitments. Include speakers and timestamps. Keep unstated dates and owners open.")
                        }
                }
                if let summaries = model.summaries {
                    summaryLine(summaries)
                }
            }
            .padding(.horizontal, NoteEditorMetrics.horizontalInset)
            .padding(.top, MFSpacing.m)
        }
    }

    /// "Summarised as" and the switcher (when summaries run in this build), then Summary | Transcript.
    private var kindRow: some View {
        SummaryKindRow(switcher: switcher, tab: $tab)
    }

    private var switcher: SummaryKindSwitcher? {
        guard let summaries = model.summaries,
              Self.showsSwitcher(detection: summaries.detection(for: note.id),
                                 summaryState: note.recording?.summaryState) else { return nil }
        return SummaryKindSwitcher(selected: summaries.kind(for: note.id), detection: summaries.detection(for: note.id),
                                   isEnabled: Self.canSwitch(summaries.status(for: note.id))
                                       && model.showsSummaryActions(for: note)) { kind in
            model.editor.saveNow(force: true)
            summaries.setKind(kind, for: note.id)
            tab = .summary
        }
    }

    /// The room the row has in a window this wide: the Notes sidebar and
    /// list, their dividers, and the editor's side insets come off.
    static func kindRowWidth(windowWidth: CGFloat) -> CGFloat {
        windowWidth - NotesMetrics.sidebarWidth - NotesMetrics.listWidth - 2 * MFLayout.hairline
            - 2 * NoteEditorMetrics.horizontalInset
    }

    /// The switcher shows once a summary was written or its kind detected;
    /// a summary written before kinds shows it with nothing marked detected.
    static func showsSwitcher(detection: RecordingKindDetection?, summaryState: RecordingSummaryState?) -> Bool {
        detection != nil || summaryState == .written
    }

    /// The switcher waits while a summary is queued or written.
    static func canSwitch(_ status: MeetingSummaries.Status) -> Bool {
        switch status {
        case .none, .written, .failed: true
        case .queued, .waitingForChat, .writing: false
        }
    }

    @ViewBuilder
    private func summaryLine(_ summaries: MeetingSummaries) -> some View {
        let actions = model.showsSummaryActions(for: note)
        let state = Self.summaryState(summaries.status(for: note.id))
        let count = summaries.uncheckedActionItemCount(for: note.id)
        let added = summaries.todosAdded(for: note.id)
        let showsTodos = actions && (count > 0 || added)
        let noTasks = state.flatMap { state -> String? in
            if case .written = state { return SummaryKindCopy.noTasksLine(summaries.kind(for: note.id)) }
            return nil
        }
        if let noTasks {
            Text(noTasks)
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
        }
        if showsTodos, let message = summaries.todoImportErrors[note.id] {
            Text(message)
                .font(MFFont.caption)
                .foregroundStyle(MFColor.danger)
        }
        if state != nil || showsTodos {
            HStack(alignment: .firstTextBaseline, spacing: MFSpacing.compact) {
                switch state {
                case .written(let label):
                    Text(Self.writtenLine(label))
                        .font(MFFont.callout)
                        .foregroundStyle(MFColor.tertiary)
                    if actions {
                        Text("·").font(MFFont.callout).foregroundStyle(MFColor.tertiary).accessibilityHidden(true)
                        Button("Redo") { summaries.requestRedo(note.id) }
                            .buttonStyle(.plain)
                            .font(MFFont.calloutEmphasis)
                            .foregroundStyle(MFColor.secondary)
                            .help("Write the summary and action items again")
                    }
                case .working(let label):
                    ProgressView().controlSize(.small)
                    Text(label).font(MFFont.callout).foregroundStyle(MFColor.secondary)
                case .failed(let message):
                    Text(message).font(MFFont.callout).foregroundStyle(MFColor.danger)
                    if actions {
                        Button("Retry") { summaries.retry(note.id) }
                            .buttonStyle(.mfSecondary)
                    }
                case nil:
                    EmptyView()
                }
                Spacer(minLength: MFSpacing.s)
                if showsTodos {
                    AddToTodosButton(count: count, added: added) { model.addActionItemsToTodos(for: note) }
                }
            }
        }
    }

    /// What the summary line says; nil when no summary was asked for.
    static func summaryState(_ status: MeetingSummaries.Status) -> SummaryHeader.State? {
        switch status {
        case .none: nil
        case .written: .written(MeetingSummaries.writtenLabel)
        case .waitingForChat: .working(MeetingSummaries.waitingLabel)
        case .queued, .writing: .working("Writing the summary on this Mac…")
        case .failed(let message): .failed(message)
        }
    }

    /// "Written by Quick on this Mac" → "Summary written by Quick on this Mac".
    static func writtenLine(_ label: String) -> String {
        guard let first = label.first else { return "Summary" }
        return "Summary " + first.lowercased() + label.dropFirst()
    }
}
