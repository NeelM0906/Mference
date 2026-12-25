import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The ⌘K panel: finds and opens sections (with their shortcuts), and
/// notes (title, text and transcript lines; Notes spec 6.6).
struct ShellSearchPanel: View {
    @Bindable var model: ShellModel
    @Environment(ScreenModels.self) private var screens: ScreenModels?
    @Environment(ChatViewModel.self) private var chat: ChatViewModel?
    @State private var query = ""
    /// Notes results, computed once per pause in typing (not per view pass).
    @State private var noteHits: [NoteSearchHit] = []
    @FocusState private var focused: Bool

    private var settingsMatches: [SettingsView.Pane] {
        let term = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !term.isEmpty else { return [] }
        let hidden = SettingsView.hiddenPanes(toolsWired: chat != nil)
        return SettingsView.Pane.allCases.filter { pane in
            !hidden.contains(pane) && pane.title.localizedCaseInsensitiveContains(term)
        }
    }

    private var matches: [AppSection] { Self.matches(query) }

    static func matches(_ query: String) -> [AppSection] {
        let all = ShellModel.sections + [.settings]
        let trimmed = query.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return all }
        return all.filter { section in
            let names = switch section {
            case .chat: "Today Chat"
            case .mail: "Inbox Mail"
            case .meetings: "Meetings Record Transcribe Transcription"
            case .errands: "Errands Reminders To-dos"
            default: section.title
            }
            return names.localizedCaseInsensitiveContains(trimmed)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            TextField("Search sections, settings and notes…", text: $query)
                .textFieldStyle(.plain)
                .font(MFFont.body)
                .focused($focused)
                .onSubmit {
                    if let first = matches.first { model.show(first) }
                    else if let pane = settingsMatches.first { model.openSettings(pane) }
                    else if let hit = noteHits.first {
                        model.show(.notes)
                        screens?.notes?.open(hit)
                    }
                }
                .padding(.horizontal, MFSpacing.m)
                .padding(.vertical, MFSpacing.s)
                .background(RoundedRectangle(cornerRadius: MFRadius.m).fill(MFColor.fill))
                .accessibilityLabel("Search sections, settings and notes")
            ScrollView {
                VStack(alignment: .leading, spacing: MFSpacing.s) {
                    if matches.isEmpty, settingsMatches.isEmpty, noteHits.isEmpty {
                        Text("No results for “\(query)”.")
                            .font(MFFont.callout)
                            .foregroundStyle(MFColor.secondary)
                            .padding(MFSpacing.s)
                    }
                    ForEach(matches) { section in
                        Button {
                            model.show(section)
                        } label: {
                            HStack(spacing: MFSpacing.s) {
                                Image(systemName: section.systemImage)
                                    .frame(width: ShellMetrics.searchRowIconWidth)
                                    .accessibilityHidden(true)
                                Text(section == .mail ? "Inbox" : section == .chat ? "Today · Chat" : section.title)
                                Spacer()
                                MFKeycap("⌘\(String(ShellModel.shortcut(for: section).character))")
                            }
                            .font(MFFont.body)
                            .foregroundStyle(MFColor.ink)
                            .padding(.horizontal, MFSpacing.s)
                            .padding(.vertical, MFSpacing.snug)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                    ForEach(settingsMatches) { pane in
                        Button {
                            model.openSettings(pane)
                        } label: {
                            Label("Settings › " + pane.title, systemImage: "gearshape")
                                .font(MFFont.body).foregroundStyle(MFColor.ink)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(MFSpacing.s).contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                    if !noteHits.isEmpty, let notes = screens?.notes {
                        NoteSearchResults(hits: noteHits) { hit in
                            model.show(.notes)
                            notes.open(hit)
                        }
                    }
                }
            }
            .scrollBounceBehavior(.basedOnSize)
            .frame(maxHeight: 410)
            .fixedSize(horizontal: false, vertical: true)
        }
        .padding(MFSpacing.m)
        .frame(width: ShellMetrics.searchPanelWidth)
        .onAppear { focused = true }
        // Notes: titles first, then text, then transcript lines (Notes spec 6.6).
        .task(id: query) {
            noteHits = []
            guard let notes = screens?.notes, !NoteSearch.terms(query).isEmpty else { return }
            try? await Task.sleep(for: NotesModel.searchPause)
            guard !Task.isCancelled else { return }
            noteHits = notes.searchHits(query)
        }
    }
}
