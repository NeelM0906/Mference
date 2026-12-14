import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Builds a visible, editable draft. Mail, notes and transcript contents are
/// untrusted user data and never become system instructions.
struct SourceReview: View {
    let title: String
    let content: String
    let instruction: String
    @Environment(ChatViewModel.self) private var chat: ChatViewModel?
    @Environment(ShellModel.self) private var shell: ShellModel?
    @Environment(ScreenModels.self) private var screens: ScreenModels?
    @Environment(\.dismiss) private var dismiss
    @State private var search = ""
    @State private var hits: [NoteSearchHit] = []
    @State private var selected: [NoteSearchHit] = []
    @State private var includeOriginal = true
    @State private var goal = ""

    private var sources: [String] {
        var data = includeOriginal ? [title + "\n" + content] : []
        for hit in selected {
            data.append(Self.label(hit) + "\n" + hit.snippet)
        }
        return data
    }

    static func label(_ hit: NoteSearchHit) -> String {
        if case .transcript(_, let time) = hit.match {
            return hit.title + " · " + VoiceFormat.clock(time)
        }
        return hit.title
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
                        ForEach(selected) { hit in
                            HStack {
                                Label(Self.label(hit), systemImage: "checkmark.circle.fill")
                                    .foregroundStyle(MFColor.accent).lineLimit(1)
                                Spacer()
                                Button("Remove", systemImage: "xmark") { selected.removeAll { $0.id == hit.id } }
                                    .labelStyle(.iconOnly)
                            }
                            Text(hit.snippet).font(MFFont.caption).lineLimit(2)
                        }
                    }
                }
                .frame(maxHeight: 100)
            }
            TextField("Look up a phrase in notes and transcripts", text: $search)
                .textFieldStyle(.roundedBorder)
            ScrollView {
                VStack(alignment: .leading, spacing: MFSpacing.s) {
                    if hits.isEmpty {
                        Text(search.isEmpty ? "Only the excerpts you select will be added." : "No matching notes.")
                            .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                    }
                    ForEach(hits) { hit in
                        HStack {
                            VStack(alignment: .leading, spacing: MFSpacing.xs) {
                                Text(Self.label(hit)).font(MFFont.rowTitle)
                                Text(hit.snippet).font(MFFont.preview).foregroundStyle(MFColor.secondary)
                            }
                            Spacer()
                            Button("Open") {
                                screens?.notes?.open(hit)
                                dismiss()
                                shell?.show(.notes)
                            }
                            Button("Add") { selected.append(hit) }
                                .disabled(selected.contains { $0.id == hit.id })
                        }
                        Divider()
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minHeight: 90, maxHeight: 190)
            .task(id: search) {
                hits = []
                guard !NoteSearch.terms(search).isEmpty else { return }
                try? await Task.sleep(for: .milliseconds(170))
                if !Task.isCancelled { hits = screens?.notes?.searchHits(search) ?? [] }
            }
            if let chat {
                let available = chat.canPrepareReview
                Text(available ? "Review the draft in a private chat. Web and Files start off. Nothing is sent automatically."
                     : "Finish the current answer or clear the unsent chat draft and attachments first.")
                    .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                HStack {
                    Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                    Spacer()
                    Button("Review in Chat") {
                        if chat.prepareReview(goal: goal, sources: sources) {
                            dismiss()
                            shell?.show(.chat)
                        }
                    }
                    .buttonStyle(.mfPrimary)
                    .disabled(!available || sources.isEmpty || goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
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
