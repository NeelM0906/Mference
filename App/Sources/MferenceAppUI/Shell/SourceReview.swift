import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Builds a visible, editable draft. Mail, notes and transcript contents are
/// untrusted user data and never become system instructions.
struct SourceReview: View {
    private struct Original {
        let title: String
        let content: String
        let recordingNoteID: UUID?
        let instruction: String
    }

    private let original: Original?
    @Environment(ChatViewModel.self) private var chat: ChatViewModel?
    @Environment(ShellModel.self) private var shell: ShellModel?
    @Environment(ScreenModels.self) private var screens: ScreenModels?
    @Environment(\.dismiss) private var dismiss
    @State private var search = ""
    @State private var hits: [ReviewExcerpt] = []
    @State private var selected: [ReviewExcerpt] = []
    @State private var includeOriginal = true
    @State private var goal = ""

    @State private var sourceError: String?
    @State private var pendingOpen: ReviewExcerpt?

    init(title: String, content: String, recordingNoteID: UUID? = nil, instruction: String) {
        original = Original(title: title, content: content, recordingNoteID: recordingNoteID, instruction: instruction)
        _goal = State(initialValue: instruction)
    }

    /// The search can carry over from Notes. No source starts selected.
    init(notesMatching query: String) {
        original = nil
        _search = State(initialValue: query)
    }

    private struct Lookup: Hashable {
        let query: String
        let revision: Int?
    }

    static func needsDiscardConfirmation(goal: String, initial: String? = nil,
                                         includeOriginal: Bool = true, selected: [ReviewExcerpt] = []) -> Bool {
        !selected.isEmpty || !includeOriginal || goal != (initial ?? "")
    }

    static func openIfCurrent(_ excerpt: ReviewExcerpt, in notes: NotesModel) -> Bool {
        guard excerpt.isCurrent(in: notes.store) else { return false }
        notes.open(excerpt.hit)
        return true
    }

    static func transcriptText(_ transcript: TranscriptModel) -> String {
        transcript.finalSegments.map {
            "\(VoiceFormat.clock($0.start)) \(transcript.speaker(for: $0).name) — \($0.text)"
        }.joined(separator: "\n")
    }

    static func prepare(_ chat: ChatViewModel, goal: String, original: String?, recordingNoteID: UUID? = nil,
                        selected: [ReviewExcerpt], store: NoteStore?) -> Bool {
        let sources = [original].compactMap { $0 } + selected.map { $0.label + "\n" + $0.hit.snippet }
        guard !selected.isEmpty || recordingNoteID != nil else {
            return chat.prepareReview(goal: goal, sources: sources)
        }
        // Do not capture the view, the list of rejected hits, or an unrelated mail body.
        let recap = recordingNoteID == nil ? nil : original
        let prepared = chat.prepareReview(goal: goal, sources: sources) { [weak store] in
            guard let store, selected.allSatisfy({ $0.isCurrent(in: store) }) else { return false }
            if let recordingNoteID {
                guard let recap, let note = try? store.note(id: recordingNoteID),
                      note.deletedAt == nil, !store.isBeingDeleted(note), let recording = note.recording else { return false }
                let current = store.displayTitle(of: note) + "\n" + transcriptText(TranscriptModel(recording: recording))
                return current.utf8.elementsEqual(recap.utf8)
            }
            return true
        }
        if prepared, original == nil, recordingNoteID == nil, store?.container === chat.store.container {
            let sources = selected.compactMap(\.reviewSelection)
            if sources.count == selected.count { chat.bindNoteSelection(sources) }
        }
        return prepared
    }

    private func openNote(_ excerpt: ReviewExcerpt) {
        guard let notes = screens?.notes, Self.openIfCurrent(excerpt, in: notes) else {
            sourceError = "This excerpt changed or is no longer available. Search again."
            return
        }
        dismiss()
        shell?.show(.notes)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text(original == nil ? "Ask Notes" : "Review sources").font(MFFont.largeTitle)
            TextField(original == nil ? "What would you like to know?" : "What should change?",
                      text: $goal, axis: .vertical)
                .lineLimit(2...5).textFieldStyle(.roundedBorder)
            if let original {
                Toggle(original.title, isOn: $includeOriginal).lineLimit(1)
                DisclosureGroup("View original text") {
                    ScrollView {
                        Text(verbatim: original.content).textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(height: 96)
                }
                .font(MFFont.callout)
            }
            if !selected.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: MFSpacing.xs) {
                        ForEach(selected) { excerpt in
                            HStack {
                                Label(excerpt.label, systemImage: "checkmark.circle.fill")
                                    .foregroundStyle(MFColor.accent).lineLimit(1)
                                Spacer()
                                Button("Remove", systemImage: "xmark") { selected.removeAll { $0.id == excerpt.id } }
                                    .labelStyle(.iconOnly)
                            }
                            Text(verbatim: excerpt.hit.snippet).font(MFFont.caption).lineLimit(2)
                        }
                    }
                }
                .frame(maxHeight: 100)
            }
            TextField("Search all notes and transcripts, or use “quotes” for exact text", text: $search)
                .textFieldStyle(.roundedBorder)
            ScrollView {
                VStack(alignment: .leading, spacing: MFSpacing.s) {
                    if hits.isEmpty {
                        Text(search.isEmpty ? "Only the excerpts you select will be added." : "No matching notes.")
                            .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                    }
                    ForEach(hits) { excerpt in
                        HStack {
                            VStack(alignment: .leading, spacing: MFSpacing.xs) {
                                Text(excerpt.label).font(MFFont.rowTitle)
                                Text(verbatim: excerpt.hit.snippet).font(MFFont.preview).foregroundStyle(MFColor.secondary)
                            }
                            Spacer()
                            Button("Open") {
                                if Self.needsDiscardConfirmation(goal: goal, initial: original?.instruction,
                                                                 includeOriginal: includeOriginal, selected: selected) {
                                    pendingOpen = excerpt
                                } else {
                                    openNote(excerpt)
                                }
                            }
                            Button("Add") { selected.append(excerpt) }
                                .disabled(selected.contains { $0.id == excerpt.id })
                        }
                        Divider()
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minHeight: 90, maxHeight: 190)
            .task(id: Lookup(query: search, revision: screens?.notes?.store.revision)) {
                hits = []
                sourceError = nil
                guard !NoteSearch.terms(search).isEmpty else { return }
                do {
                    try await Task.sleep(for: .milliseconds(170))
                    let results = try await screens?.notes?.store.reviewExcerpts(search) ?? []
                    try Task.checkCancellation()
                    hits = results
                } catch is CancellationError {
                    return
                } catch {
                    sourceError = "Couldn’t search notes. Try again."
                }
            }
            if let sourceError {
                Text(sourceError).font(MFFont.callout).foregroundStyle(.red)
            }
            if let chat {
                let included = includeOriginal ? original : nil
                let available = chat.canPrepareReview
                let notice = original == nil
                    ? "Review in a private chat before sending. Sent excerpts stay in chat history even if you delete the note."
                    : "Review your excerpts in a private chat before sending. Sent messages stay in your local chat history."
                Text(available ? notice
                     : "Finish the current answer or clear the unsent chat draft and attachments first.")
                    .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                HStack {
                    Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                    Spacer()
                    Button("Review in Chat") {
                        if Self.prepare(chat, goal: goal, original: included.map { $0.title + "\n" + $0.content },
                                        recordingNoteID: included?.recordingNoteID,
                                        selected: selected, store: screens?.notes?.store) {
                            dismiss()
                            shell?.show(.chat)
                        } else {
                            sourceError = "Check the chat draft and reselect any changed sources."
                        }
                    }
                    .buttonStyle(.mfPrimary)
                    .disabled(!available || (included == nil && selected.isEmpty) || goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
        .foregroundStyle(MFColor.ink)
        .padding(MFSpacing.xl)
        .frame(width: 570)
        .frame(maxHeight: 540)
        .confirmationDialog(
            "Discard this review and open the note?",
            isPresented: Binding(get: { pendingOpen != nil }, set: { if !$0 { pendingOpen = nil } }),
            presenting: pendingOpen
        ) { excerpt in
            Button("Discard Review and Open", role: .destructive) { openNote(excerpt) }
            Button("Keep Reviewing", role: .cancel) {}
        } message: { _ in
            Text("Opening the note clears your question and selected excerpts from this review.")
        }
    }
}
