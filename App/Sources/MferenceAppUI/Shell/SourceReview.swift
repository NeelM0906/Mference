import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Builds a visible, editable draft. Mail, notes and transcript contents are
/// untrusted user data and never become system instructions.
struct SourceReview: View {
    let title: String
    let content: String
    var recordingNoteID: UUID? = nil
    let instruction: String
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

    private struct Lookup: Hashable {
        let query: String
        let revision: Int?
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
        return chat.prepareReview(goal: goal, sources: sources) { [weak store] in
            guard let store, selected.allSatisfy({ $0.isCurrent(in: store) }) else { return false }
            if let recordingNoteID {
                guard let recap, let note = try? store.note(id: recordingNoteID),
                      note.deletedAt == nil, !store.isBeingDeleted(note), let recording = note.recording else { return false }
                let current = store.displayTitle(of: note) + "\n" + transcriptText(TranscriptModel(recording: recording))
                return current.utf8.elementsEqual(recap.utf8)
            }
            return true
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text("Review sources").font(MFFont.largeTitle)
            TextField("What should change?", text: $goal, axis: .vertical)
                .lineLimit(2...5).textFieldStyle(.roundedBorder)
            Toggle(title, isOn: $includeOriginal).lineLimit(1)
            DisclosureGroup("View original text") {
                ScrollView { Text(verbatim: content).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
                    .frame(height: 96)
            }
            .font(MFFont.callout)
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
            TextField("Search notes and transcripts, or use “quotes” for exact text", text: $search)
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
                                screens?.notes?.open(excerpt.hit)
                                dismiss()
                                shell?.show(.notes)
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
                let available = chat.canPrepareReview
                Text(available ? "Review the draft in a private chat. Keep Web and Files off for notes. Nothing is sent automatically."
                     : "Finish the current answer or clear the unsent chat draft and attachments first.")
                    .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                HStack {
                    Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                    Spacer()
                    Button("Review in Chat") {
                        if Self.prepare(chat, goal: goal, original: includeOriginal ? title + "\n" + content : nil,
                                        recordingNoteID: includeOriginal ? recordingNoteID : nil,
                                        selected: selected, store: screens?.notes?.store) {
                            dismiss()
                            shell?.show(.chat)
                        } else {
                            sourceError = "Check the chat draft and reselect any changed sources."
                        }
                    }
                    .buttonStyle(.mfPrimary)
                    .disabled(!available || (!includeOriginal && selected.isEmpty) || goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
        .onAppear { goal = instruction }
        .foregroundStyle(MFColor.ink)
        .padding(MFSpacing.xl)
        .frame(width: 570)
        .frame(maxHeight: 540)
    }
}
