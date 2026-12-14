import MferenceAppCore
import MferenceDesign
import SwiftUI

// The "Summarised as" row of a finished recording (boards "Notes: a talk,
// detected" and "Notes: a meeting, with speakers"): the kind switcher with
// the detected kind marked and the reason beside it, and the Summary /
// Transcript toggle. Picking a kind writes the summary again in its shape.

/// Which of a recording's two views fills the note's body.
enum NoteRecordingTab: Hashable, CaseIterable {
    case summary, transcript

    var label: String {
        switch self {
        case .summary: "Summary"
        case .transcript: "Transcript"
        }
    }
}

/// The switcher and the Summary / Transcript toggle in one row. Labels never
/// shorten: when the row is narrow the reason moves below it, then the
/// "Summarised as" caption goes, then the kinds fold into a menu.
struct SummaryKindRow: View {
    /// Nil when this recording shows no switcher.
    let switcher: SummaryKindSwitcher?
    @Binding var tab: NoteRecordingTab
    /// Nil: the widest form that fits (tests pin one).
    var layout: SummaryKindSwitcher.Layout?

    var body: some View {
        if let switcher {
            if let layout {
                row(switcher, layout)
            } else {
                ViewThatFits(in: .horizontal) {
                    row(switcher, .full)
                    row(switcher, .reasonBelow)
                    row(switcher, .buttonsOnly)
                    row(switcher, .menu)
                }
            }
        } else {
            HStack(spacing: MFSpacing.s) {
                Spacer(minLength: MFSpacing.s)
                NoteRecordingTabPicker(tab: $tab)
            }
        }
    }

    private func row(_ switcher: SummaryKindSwitcher, _ layout: SummaryKindSwitcher.Layout) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.xs) {
            HStack(spacing: MFSpacing.s) {
                switcher.laidOut(layout)
                Spacer(minLength: 0)
                NoteRecordingTabPicker(tab: $tab)
            }
            if !layout.showsReasonInline, let reason = switcher.reason {
                Text(reason)
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// "Summarised as [Meeting] [Talk · detected] [Lecture] [Memo]  One speaker, no tasks heard".
struct SummaryKindSwitcher: View {
    /// The row's forms, widest first.
    enum Layout: CaseIterable {
        /// Caption, kinds and reason.
        case full
        /// Caption and kinds; the reason goes below the row.
        case reasonBelow
        /// The kinds alone.
        case buttonsOnly
        /// The kinds in a menu titled with the chosen one ("Talk · detected").
        case menu

        var showsReasonInline: Bool { self == .full }
    }

    let selected: RecordingKind
    let detection: RecordingKindDetection?
    let isEnabled: Bool
    var layout: Layout = .full
    let onSelect: (RecordingKind) -> Void

    init(selected: RecordingKind, detection: RecordingKindDetection?, isEnabled: Bool,
         onSelect: @escaping (RecordingKind) -> Void) {
        self.selected = selected
        self.detection = detection
        self.isEnabled = isEnabled
        self.onSelect = onSelect
    }

    /// Why the transcript reads as the detected kind, if it was detected.
    var reason: String? {
        guard let reason = detection?.reason, !reason.isEmpty else { return nil }
        return reason
    }

    func laidOut(_ layout: Layout) -> SummaryKindSwitcher {
        var copy = self
        copy.layout = layout
        return copy
    }

    var body: some View {
        HStack(spacing: MFSpacing.s) {
            if layout == .full || layout == .reasonBelow {
                Text("Summarised as")
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .fixedSize()
            }
            if layout == .menu {
                menu
            } else {
                buttons
            }
            if layout.showsReasonInline, let reason {
                Text(reason)
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .fixedSize()
            }
        }
    }

    private var buttons: some View {
        HStack(spacing: MFSpacing.xxs) {
            ForEach(RecordingKind.allCases, id: \.self) { kind in
                let isSelected = kind == selected
                Button(Self.title(kind, detected: detection?.kind)) { onSelect(kind) }
                    .buttonStyle(KindButtonStyle(isSelected: isSelected))
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
                    .help(help(kind, isSelected: isSelected))
            }
        }
        .padding(MFSpacing.xxs)
        .background(Capsule().fill(MFColor.fillSubtle))
        .overlay(Capsule().strokeBorder(MFColor.hairline, lineWidth: MFLayout.hairline))
        .disabled(!isEnabled)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Summary style")
    }

    private var menu: some View {
        Menu {
            ForEach(RecordingKind.allCases, id: \.self) { kind in
                Toggle(Self.title(kind, detected: detection?.kind),
                       isOn: Binding(get: { kind == selected }, set: { _ in onSelect(kind) }))
            }
        } label: {
            Text(Self.title(selected, detected: detection?.kind))
                .font(MFFont.callout)
        }
        .menuStyle(.button)
        .fixedSize()
        .disabled(!isEnabled)
        .accessibilityLabel("Summary style")
        .help(help(selected, isSelected: true))
    }

    private func help(_ kind: RecordingKind, isSelected: Bool) -> String {
        isSelected ? "This summary is written as a \(kind.label.lowercased())"
                   : "Write the summary as a \(kind.label.lowercased())"
    }

    /// "Talk · detected" for the kind the transcript reads as.
    static func title(_ kind: RecordingKind, detected: RecordingKind?) -> String {
        kind == detected ? "\(kind.label) · detected" : kind.label
    }

    private struct KindButtonStyle: ButtonStyle {
        let isSelected: Bool
        @Environment(\.isEnabled) private var isEnabled

        func makeBody(configuration: Configuration) -> some View {
            configuration.label
                .font(isSelected ? MFFont.calloutEmphasis : MFFont.callout)
                .fixedSize()
                .foregroundStyle(isSelected ? MFColor.accent : MFColor.secondary)
                .padding(.horizontal, MFSpacing.compact)
                .frame(height: SummaryKindMetrics.kindButtonHeight)
                .background(Capsule().fill(isSelected ? MFColor.accentFill
                                                      : (configuration.isPressed ? MFColor.hairline : .clear)))
                .contentShape(Capsule())
                .opacity(isEnabled ? 1 : SummaryKindMetrics.disabledOpacity)
        }
    }
}

/// Summary | Transcript.
struct NoteRecordingTabPicker: View {
    @Binding var tab: NoteRecordingTab

    var body: some View {
        HStack(spacing: MFSpacing.xxs) {
            ForEach(NoteRecordingTab.allCases, id: \.self) { item in
                let isSelected = item == tab
                Button(item.label) { tab = item }
                    .buttonStyle(.plain)
                    .font(isSelected ? MFFont.calloutEmphasis : MFFont.callout)
                    .fixedSize()
                    .foregroundStyle(isSelected ? MFColor.ink : MFColor.secondary)
                    .padding(.horizontal, MFSpacing.m)
                    .frame(height: SummaryKindMetrics.tabHeight)
                    .background(RoundedRectangle(cornerRadius: MFRadius.s).fill(isSelected ? MFColor.fill : .clear))
                    .contentShape(RoundedRectangle(cornerRadius: MFRadius.s))
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
            }
        }
        .padding(MFSpacing.xxs)
        .background(RoundedRectangle(cornerRadius: MFRadius.m).fill(MFColor.fillSubtle))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.hairline, lineWidth: MFLayout.hairline))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Show")
    }
}

/// The whole transcript in the note's body (the Transcript tab).
struct NoteTranscriptPane: View {
    let transcript: TranscriptModel
    let player: RecordingPlayerModel
    let notes: NotesModel
    let note: Note
    @State private var query = ""
    @State private var speaker: String?
    @State private var follows = true
    @State private var editing: TranscriptSegment?
    @State private var correction = ""
    @State private var issue: String?
    @State private var message: String?

    private var canEdit: Bool { note.deletedAt == nil && note.recording?.transcriptionState == .done }

    var body: some View {
        let segments = transcript.finalSegments
        let term = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let indices = segments.indices.filter { index in
            let line = segments[index]
            return (speaker == nil || line.speakerID == speaker) &&
                (term.isEmpty || line.text.localizedCaseInsensitiveContains(term) ||
                 transcript.speaker(for: line).name.localizedCaseInsensitiveContains(term))
        }
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack(spacing: MFSpacing.s) {
                TextField("Search transcript", text: $query)
                    .textFieldStyle(.roundedBorder)
                Menu {
                    Button("All speakers") { speaker = nil }
                    ForEach(RecordingChips.speakersInOrder(transcript), id: \.id) { person in
                        Button(person.name) { speaker = person.id }
                    }
                } label: {
                    Label(speaker.map { transcript.speaker(id: $0).name } ?? "Speakers", systemImage: "person.2")
                        .lineLimit(1)
                }
                .fixedSize()
                if player.hasAudio == true {
                    Toggle("Follow", isOn: $follows).toggleStyle(.button)
                        .help("Keep the playing line in view")
                }
            }
            if let message {
                Text(message).font(MFFont.caption).foregroundStyle(MFColor.secondary)
            }
            if indices.isEmpty {
                Text(segments.isEmpty ? "No speech was found in this recording." : "No matching lines.")
                    .foregroundStyle(MFColor.secondary)
                Spacer()
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: MFSpacing.s) {
                            ForEach(indices, id: \.self) { i in
                                let line = segments[i]
                                HStack(alignment: .top, spacing: MFSpacing.xs) {
                                    TranscriptRow(segment: line, nextStart: i + 1 < segments.count ? segments[i + 1].start : nil,
                                                  speaker: transcript.speaker(for: line), player: player)
                                    if canEdit {
                                        Button("Correct line", systemImage: "pencil") {
                                            player.pause()
                                            correction = line.text
                                            issue = nil
                                            editing = line
                                        }
                                        .help("Correct transcript")
                                        Button("Add timestamp to note", systemImage: "bookmark") {
                                            if notes.editor.insertTranscriptAnchor(segmentID: line.id, in: note.id) {
                                                notes.editor.saveNow(force: true)
                                                message = "Added a time link to the note at " + VoiceFormat.clock(line.start) + "."
                                            } else { message = "Unable to add a time link to this note." }
                                        }
                                        .help("Insert this time in the note at the last editing position")
                                    }
                                }
                                .buttonStyle(.plain)
                                .labelStyle(.iconOnly)
                                .id(line.id)
                            }
                        }
                    }
                    .task(id: notes.revealedSegmentID) {
                        if let id = notes.revealedSegmentID {
                            follows = false
                            await Task.yield()
                            proxy.scrollTo(id, anchor: .center)
                        }
                    }
                    .onScrollPhaseChange { _, phase in
                        if phase == .interacting { follows = false }
                    }
                    .onChange(of: player.playingSegment(in: segments)) { _, id in
                        if follows, editing == nil, term.isEmpty, speaker == nil, let id {
                            proxy.scrollTo(id, anchor: .center)
                        }
                    }
                    .onChange(of: follows) {
                        if follows, let id = player.playingSegment(in: segments) {
                            query = ""
                            speaker = nil
                            proxy.scrollTo(id, anchor: .center)
                        }
                    }
                }
            }
        }
        .padding(.horizontal, NoteEditorMetrics.horizontalInset)
        .padding(.vertical, MFSpacing.l)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(MFColor.surface)
        .onChange(of: query) { if !query.isEmpty { follows = false } }
        .onChange(of: speaker) { if speaker != nil { follows = false } }
        .sheet(item: $editing) { line in
            VStack(alignment: .leading, spacing: MFSpacing.l) {
                Text("Correct transcript · " + VoiceFormat.clock(line.start)).font(MFFont.title)
                TextEditor(text: $correction).font(MFFont.body).frame(height: 120)
                    .accessibilityLabel("Corrected transcript")
                Text("The audio and existing summary stay unchanged. You can regenerate the summary separately.")
                    .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                if let issue { Text(issue).foregroundStyle(MFColor.danger) }
                HStack {
                    Spacer()
                    Button("Cancel") { editing = nil }.keyboardShortcut(.cancelAction)
                    Button("Save correction") {
                        do {
                            try notes.store.correct(line, text: correction, in: note.id, transcript: transcript)
                            message = "Transcript updated. The existing summary hasn’t changed."
                            editing = nil
                        } catch { issue = "Couldn’t save this correction. Close and reopen the transcript to check the latest version." }
                    }
                    .disabled(correction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .keyboardShortcut(.defaultAction)
                }
            }
            .padding(MFSpacing.xl)
            .frame(width: 460)
        }
    }
}

/// A speaker chip that renames the speaker everywhere in the note.
struct SpeakerChip: View {
    let speaker: SpeakerInfo
    let transcript: TranscriptModel
    let canRename: Bool
    @State private var renaming = false
    @State private var name = ""

    var body: some View {
        Button {
            name = speaker.name
            renaming = true
        } label: {
            HStack(spacing: MFSpacing.snug) {
                Circle().fill(SpeakerPalette.color(speaker.colorIndex))
                    .frame(width: FinishedMetrics.speakerDot, height: FinishedMetrics.speakerDot)
                    .accessibilityHidden(true)
                Text(speaker.name)
                if canRename {
                    Image(systemName: "pencil")
                        .font(.system(size: SummaryKindMetrics.pencilGlyph, weight: .medium))
                        .foregroundStyle(MFColor.tertiary)
                        .accessibilityHidden(true)
                }
            }
            .modifier(ChipLook())
        }
        .buttonStyle(.plain)
        .disabled(!canRename)
        .accessibilityLabel("Speaker \(speaker.name)")
        .accessibilityHint(canRename ? "Rename this speaker" : "")
        .help(canRename ? "Rename \(speaker.name)" : speaker.name)
        .popover(isPresented: $renaming, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                Text("Name for \(speaker.name)")
                    .font(MFFont.calloutEmphasis)
                    .foregroundStyle(MFColor.ink)
                TextField("Name", text: $name)
                    .textFieldStyle(.roundedBorder)
                    .font(MFFont.body)
                    .frame(width: SummaryKindMetrics.renameFieldWidth)
                    .onSubmit(commit)
                    .accessibilityLabel("Name for \(speaker.name)")
                Text("Rename a speaker and the summary and transcript update. Names stay in this note.")
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(width: SummaryKindMetrics.renameFieldWidth, alignment: .leading)
                HStack {
                    Spacer()
                    Button("Cancel") { renaming = false }
                        .buttonStyle(.mfSecondary)
                        .keyboardShortcut(.cancelAction)
                    Button("Rename", action: commit)
                        .buttonStyle(MFButtonStyle(.primary))
                        .keyboardShortcut(.defaultAction)
                        .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(MFSpacing.l)
        }
    }

    private func commit() {
        transcript.rename(speakerID: speaker.id, to: name)
        renaming = false
    }
}

/// Talks and lectures list no tasks; this says so beside the summary.
enum SummaryKindCopy {
    static func noTasksLine(_ kind: RecordingKind) -> String? {
        switch kind {
        case .talk, .lecture:
            "No action items: this recording is a \(kind.label.lowercased()). Switch to Meeting to list tasks anyway."
        case .meeting, .memo: nil
        }
    }
}

enum SummaryKindMetrics {
    /// The board's kind buttons and the Summary / Transcript toggle.
    static let kindButtonHeight: CGFloat = 26
    static let tabHeight: CGFloat = 28
    static let pencilGlyph: CGFloat = 10
    static let renameFieldWidth: CGFloat = 240
    /// As the design's disabled controls.
    static let disabledOpacity: Double = 0.5
}
