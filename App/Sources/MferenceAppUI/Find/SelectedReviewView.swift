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
        case discard = "Discard this unsaved draft?"
        case replace = "Replace the saved draft and its excerpts?"
        case forget = "Delete the saved draft and discard any edits?"
        case reopen = "Replace the current sources, question and answer with the saved draft?"
        var id: String { rawValue }
        var action: String {
            switch self {
            case .forget: "Delete"
            case .reopen, .replace: "Replace"
            case .discard: "Discard"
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
        let starter = SelectedWorkflow.compare.question
        return flow.sources.count < 2 &&
            (flow.question == starter || flow.question.hasPrefix(starter + "\n\n"))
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
            Alert(title: Text(change.rawValue), primaryButton: .cancel(Text("Cancel")),
                  secondaryButton: .destructive(Text(change.action)) {
                      switch change {
                      case .replace: flow.save()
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
            if !flow.editing {
                ViewThatFits(in: .horizontal) {
                    HStack { addButtons }
                    VStack(alignment: .leading) { addButtons }
                }
                .disabled(busy)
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
            Text("In memory for this window only. Search never adds sources.")
                .font(MFFont.caption).foregroundStyle(MFColor.secondary)
            if flow.preparingEnabled {
                TextField("Find in excerpts", text: $search)
                    .onSubmit { Task { await flow.findMatches(search) } }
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
                }
            } else {
                TextField("What would you like to know?", text: $flow.question, axis: .vertical)
                    .lineLimit(3...8).textFieldStyle(.plain).focused($questionFocused)
                    .padding(MFSpacing.m)
                    .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.m))
                    .disabled(busy)
                HStack {
                    SelectedWorkflowPicker(question: $flow.question, sources: flow.sources).disabled(busy)
                    Spacer()
                    if busy {
                        Button("Stop") { flow.cancel() }.buttonStyle(.mfSecondary).keyboardShortcut(.cancelAction)
                    } else {
                        Button(flow.answer.isEmpty ? "Ask" : "Ask again") { Task { await flow.ask() } }
                            .buttonStyle(.mfPrimary).keyboardShortcut(.return, modifiers: [.control, .command])
                            .disabled(!flow.canAsk || needsComparisonSource)
                    }
                }
                if needsComparisonSource {
                    Text("Choose two sources to compare or edit the question.")
                        .font(MFFont.callout).foregroundStyle(MFColor.preview)
                }
                if !flow.answer.isEmpty {
                    Divider()
                    Text("Model answer · No actions taken").font(MFFont.calloutEmphasis)
                    Text(linkedAnswer)
                        .textSelection(.enabled)
                        .environment(\.openURL, OpenURLAction { url in
                            guard let target = source(for: url) else { return .discarded }
                            inspected = target
                            return .handled
                        })
                    warningList
                    Button("Edit as unsent draft") { flow.editAnswer() }.buttonStyle(.mfSecondary).disabled(busy)
                }
            }
            if let message = flow.message {
                Text(verbatim: message).font(MFFont.calloutEmphasis).foregroundStyle(MFColor.secondary)
            }
        }
    }

    private var warningList: some View {
        let warnings = reviewWarnings
        return ForEach(warnings.indices, id: \.self) { index in
            Text(verbatim: warnings[index]).font(MFFont.callout).foregroundStyle(MFColor.preview)
        }
    }

    /// Links can only be constructed here from validated source ordinals.
    /// Model output is never interpreted as Markdown or as an arbitrary URL.
    private var linkedAnswer: AttributedString {
        let answer = flow.answer
        let count = flow.sources.count
        var result = AttributedString()
        var start = answer.startIndex
        for match in answer.matches(of: /\[([1-9][0-9]*)\]/) {
            guard let number = Int(match.1), number <= count else { continue }
            result += AttributedString(String(answer[start..<match.range.lowerBound]))
            var label = AttributedString(String(match.0))
            label.link = URL(string: "mference-source:\(number)")
            result += label
            start = match.range.upperBound
        }
        result += AttributedString(String(answer[start...]))
        return result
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
