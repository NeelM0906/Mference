import AppKit
import MferenceAppCore
import MferenceDesign
import SwiftUI

public struct SelectedReviewView: View {
    @Bindable private var flow: SelectedReview
    private let services: AppServices
    @State private var choosing = false
    @State private var inspected: SelectedSource?
    @State private var search = ""
    @State private var confirmation: Change?
    @FocusState private var questionFocused: Bool

    private enum Change: String, Identifiable {
        case abandon = "Discard the current follow-up question?"
        case discard = "Discard this unsaved draft?"
        case replace = "Replace the saved draft and its excerpts?"
        case forget = "Delete the saved draft and discard any edits?"
        case reopen = "Replace the current sources, question and answer with the saved draft?"
        var id: String { rawValue }
        var action: String {
            switch self {
            case .forget: "Delete"
            case .reopen, .replace: "Replace"
            case .discard, .abandon: "Discard"
            }
        }
    }

    public init(flow: SelectedReview, services: AppServices) {
        self.flow = flow
        self.services = services
    }

    public func receive(_ selection: AskSelection) async {
        switch selection {
        case .empty: break
        case .text(let value): flow.addText(value)
        case .files(let urls): await flow.addFiles(urls)
        }
    }

    private var archived: Bool { !flow.archivedSources.isEmpty }
    private var displayed: [SelectedSource] { archived ? flow.archivedSources : flow.excerpts }
    private var busy: Bool { flow.running || flow.loading }
    var needsComparisonSource: Bool {
        flow.sources.count < 2 && SelectedWorkflow.starter(in: flow.question) == .compare
    }
    var reviewWarnings: [String] {
        flow.editing ? SelectedEvidence.review(flow.draft, sources: displayed) : flow.warnings
    }

    public var body: some View {
        GeometryReader { geometry in
            let narrow = geometry.size.width < 720
            let layout = narrow
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: MFSpacing.xl))
                : AnyLayout(HStackLayout(alignment: .top, spacing: MFSpacing.xl))
            ScrollView {
                layout {
                    sourceList.frame(width: narrow ? nil : 316)
                    workspace.frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(MFSpacing.roomy)
            }
        }
        .background(MFColor.surface)
        .font(MFFont.body)
        .foregroundStyle(MFColor.ink)
        .frame(minWidth: 420, minHeight: 360)
        .onAppear { questionFocused = true }
        .onChange(of: flow.preparingEnabled) { _, enabled in
            if !enabled { search = "" }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            Task { await flow.resume() }
        }
        .sheet(isPresented: $choosing) { SelectedContextPicker(services: services, add: flow.add) }
        .sheet(item: $inspected) { source in
            SelectedSourceInspector(source: source, archived: flow.hasArchivedCopy)
        }
        .onChange(of: displayed) { _, current in
            if let inspected, !current.contains(inspected) { self.inspected = nil }
        }
        .alert(item: $confirmation) { change in
            let title = change == .forget && !flow.forgetDiscardsCurrentReview
                ? "Delete only the saved draft and its excerpts?" : change.rawValue
            return Alert(title: Text(title), primaryButton: .cancel(Text("Cancel")),
                  secondaryButton: .destructive(Text(change.action)) {
                      switch change {
                      case .replace: flow.save()
                      case .abandon: flow.abandonFollowUp()
                      case .discard: flow.endEditing()
                      case .forget: flow.forget()
                      case .reopen: flow.reopen()
                      }
                  })
        }
    }

    private var sourceList: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text(archived ? (flow.hasArchivedCopy ? "Saved excerpts" : "Draft excerpts") : "Selected sources")
                .font(MFFont.title).accessibilityAddTraits(.isHeader)
            Text(archived ? "Copies used for this draft. Originals won’t be reopened by the draft."
                 : "Only these excerpts go to the local model. No Memory, web or tools.")
                .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if !flow.editing {
                ViewThatFits(in: .horizontal) {
                    HStack { addButtons }
                    VStack(alignment: .leading) { addButtons }
                }
                .disabled(busy)
                if !flow.followUpTitles.isEmpty {
                    if flow.needsOriginals {
                        Text("Select the same originals in this order to continue.")
                            .font(MFFont.calloutEmphasis).foregroundStyle(MFColor.preview)
                        ForEach(Array(flow.followUpTitles.enumerated()), id: \.offset) { index, name in
                            let status = flow.matchesOriginal(at: index) ? "Selected"
                                : (index < flow.sources.count ? "Different source" : "Needed")
                            Text(verbatim: "\(index + 1). \(name) · \(status)").font(MFFont.callout)
                        }
                    }
                    Button("Start a new question") { confirmation = .abandon }
                        .buttonStyle(.mfQuiet).disabled(busy)
                }
            }
            ForEach(Array(displayed.enumerated()), id: \.element.id) { index, source in
                HStack(spacing: MFSpacing.s) {
                    Button { inspected = source } label: {
                        VStack(alignment: .leading, spacing: MFSpacing.xs) {
                            Text(verbatim: "[\(index + 1)]  \(source.title)").font(MFFont.rowTitle).lineLimit(2)
                            Text(verbatim: source.locator).font(MFFont.caption).foregroundStyle(MFColor.secondary)
                            Text(verbatim: String(source.text.prefix(180))).font(MFFont.callout).lineLimit(3)
                            if source.isPartial {
                                Text("Partial text only").font(MFFont.calloutEmphasis).foregroundStyle(MFColor.preview)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityHint("Inspect the selected text and calculate table values.")
                    if !flow.editing {
                        Button { flow.remove(source.id) } label: { Image(systemName: "xmark") }
                            .buttonStyle(.mfQuiet).accessibilityLabel("Remove \(source.title)")
                    }
                }
                .padding(MFSpacing.m)
                .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.m))
            }
            if flow.isPrivate {
                Label("Private review. Closing clears your work.", systemImage: "lock").font(MFFont.caption)
            } else {
                if !flow.editing && !displayed.isEmpty { recall }
                if flow.hasSavedDraft {
                    Divider()
                    HStack {
                        if !flow.editing {
                            Button("Open saved draft") {
                                if flow.sources.isEmpty && flow.question.isEmpty { flow.reopen() }
                                else { confirmation = .reopen }
                            }.buttonStyle(.mfSecondary)
                        }
                        Button("Forget…") { confirmation = .forget }.buttonStyle(.mfQuiet)
                    }
                    .disabled(busy)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private var addButtons: some View {
        Button("Add files…", systemImage: "folder") {
            let picker = NSOpenPanel()
            picker.canChooseDirectories = false
            picker.allowsMultipleSelection = true
            picker.allowedContentTypes = Composer.contentTypes(for: .document) + Composer.contentTypes(for: .image)
            if picker.runModal() == .OK {
                let urls = picker.urls
                Task { await receive(.files(urls)) }
            }
        }
        .buttonStyle(.mfSecondary)
        .keyboardShortcut("o", modifiers: [.control, .command])
        Menu("More sources") {
            Button("Notes, meetings, Mail or Calendar…") { choosing = true }
            Button("Paste selection") {
                if let value = AskSelection.read(.general) { Task { await receive(value) } }
                else { flow.addText("") }
            }
        }
        .fixedSize()
    }

    private var recall: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            Toggle("Prepare excerpt search", isOn: Binding(
                get: { flow.preparingEnabled },
                set: { value in Task { await flow.setPreparation(value) } }))
                .disabled(busy)
            Text("Only in this window. Search adds no sources.")
                .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if flow.preparingEnabled {
                TextField("Find in excerpts", text: $search)
                    .onChange(of: search) { _, _ in flow.clearMatches() }
                    .onSubmit {
                        let query = search
                        Task {
                            guard query == search else { return }
                            await flow.findMatches(query)
                        }
                    }
                    .disabled(busy)
                ForEach(flow.matches) { match in
                    Button(match.title) { inspected = match }.buttonStyle(.mfQuiet)
                }
            }
        }
    }

    private var workspace: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack {
                Text(flow.editing ? "Review" : "Ask about sources").font(MFFont.title)
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                Text(flow.displayedModel.shortName).font(MFFont.caption).foregroundStyle(MFColor.secondary)
            }
            if flow.editing {
                Text(verbatim: flow.question).font(MFFont.callout).foregroundStyle(MFColor.secondary)
                SelectedWorkflowDraft(text: $flow.draft)
                warningList
                HStack {
                    Button(archived ? "Close draft" : "Back to answer") {
                        if flow.isSaved { flow.endEditing() } else { confirmation = .discard }
                    }.buttonStyle(.mfQuiet)
                    Spacer()
                    if !flow.isPrivate {
                        Button(flow.isSaved ? "Saved locally" : "Save locally") {
                            if flow.hasSavedDraft { confirmation = .replace } else { flow.save() }
                        }
                        .keyboardShortcut("s")
                        .disabled(flow.isSaved || flow.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        .buttonStyle(.mfPrimary)
                    }
                }
                if !flow.isPrivate {
                    Text("Saving keeps the question, draft and displayed excerpts on this Mac until you forget them.")
                        .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                    if !flow.isSaved {
                        Text("Save your edits to ask a follow-up.").font(MFFont.caption).foregroundStyle(MFColor.secondary)
                    } else {
                        followUp
                        if archived && flow.sources.isEmpty {
                            Text("You’ll need to select the originals again. The saved draft stays on this Mac.")
                                .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                        }
                    }
                }
            } else {
                TextField("What would you like to know?", text: $flow.question, axis: .vertical)
                    .lineLimit(3...8).textFieldStyle(.plain).focused($questionFocused)
                    .padding(MFSpacing.m)
                    .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.m))
                    .disabled(busy)
                HStack {
                    SelectedWorkflowPicker(question: $flow.question, sources: flow.sources) {
                        questionFocused = true
                    }
                    .disabled(busy)
                    Spacer()
                    if busy {
                        Button("Stop") { flow.cancel() }.buttonStyle(.mfSecondary).keyboardShortcut(.cancelAction)
                    } else {
                        Button(flow.answer.isEmpty ? "Ask" : "Ask again") { Task { await flow.ask() } }
                            .buttonStyle(.mfPrimary).keyboardShortcut(.return, modifiers: [.control, .command])
                            .disabled(!flow.canAsk || needsComparisonSource)
                    }
                }
                if flow.needsFollowUpText {
                    Text("Add your follow-up or edit the question before asking.")
                        .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                }
                if needsComparisonSource {
                    Text("Choose two sources to compare or edit the question.")
                        .font(MFFont.callout).foregroundStyle(MFColor.preview)
                }
                if !flow.answer.isEmpty {
                    Divider()
                    Text("Model answer · No actions taken").font(MFFont.calloutEmphasis)
                    Text(SelectedAnswerText.render(flow.answer, sourceCount: flow.sources.count))
                        .textSelection(.enabled)
                        .environment(\.openURL, OpenURLAction { url in
                            guard let target = source(for: url) else { return .discarded }
                            inspected = target
                            return .handled
                        })
                    warningList
                    Button("Edit as unsent draft") { flow.editAnswer() }.buttonStyle(.mfSecondary).disabled(busy)
                    if !flow.isPrivate { followUp }
                }
            }
            if let message = flow.message {
                Text(verbatim: message)
                    .font(MFFont.calloutEmphasis).foregroundStyle(MFColor.secondary)
            }
        }
    }

    private var followUp: some View {
        Button("Ask a follow-up") {
            flow.startFollowUp()
            questionFocused = true
        }
        .buttonStyle(.mfQuiet)
        .disabled(busy)
        .help("Keep the previous question editable. Draft text and model answers stay out of the next request.")
    }

    private var warningList: some View {
        let warnings = reviewWarnings
        return ForEach(warnings.indices, id: \.self) { index in
            Text(verbatim: warnings[index]).font(MFFont.callout).foregroundStyle(MFColor.preview)
        }
    }

    func source(for url: URL) -> SelectedSource? {
        let prefix = "mference-source:"
        let address = url.absoluteString
        let sources = flow.excerpts
        guard address.hasPrefix(prefix), let number = Int(address.dropFirst(prefix.count)),
              number > 0, number <= sources.count, address == prefix + String(number) else { return nil }
        return sources[number - 1]
    }
}
