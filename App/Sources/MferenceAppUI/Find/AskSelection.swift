import AppKit
import MferenceDesign
import SwiftUI

/// A handoff to source review. No selection starts a search or a model request.
public enum AskSelection: Equatable, Sendable {
    case empty
    case text(String)
    case files([URL])

    /// Prefer Finder's typed file URLs to its plain-text display names. Never
    /// turn text that happens to look like a path into an instruction to read it.
    @MainActor public static func read(_ board: NSPasteboard) -> Self? {
        if board.types?.contains(.fileURL) == true {
            let urls = board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true])
            return localFiles(urls as? [URL] ?? [])
        }
        return board.string(forType: .string).flatMap(selectedText)
    }

    static func selectedText(_ text: String) -> Self? {
        text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : .text(text)
    }

    static func localFiles(_ urls: [URL]) -> Self? {
        guard !urls.isEmpty, urls.allSatisfy({ url in
            url.isFileURL && ["", "localhost"].contains(url.host()?.lowercased() ?? "")
        }) else { return nil }
        return .files(urls)
    }
}

struct AskSelectionBar: View {
    let review: (AskSelection) -> Void
    let chooseFiles: () -> [URL]?
    var paste: () -> AskSelection? = { AskSelection.read(.general) }

    @State private var feedback: String?
    @State private var textTargeted = false
    @State private var fileTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.xs) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: MFSpacing.s) {
                    reviewButton
                    inputButtons
                    Spacer(minLength: MFSpacing.s)
                    Text("Drop files here or text on Paste Selection")
                        .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                }
                HStack(spacing: MFSpacing.s) {
                    reviewButton
                    inputButtons
                }
                VStack(alignment: .leading, spacing: MFSpacing.s) {
                    reviewButton
                    inputButtons
                }
            }
            if let feedback {
                Text(feedback).font(MFFont.callout).foregroundStyle(MFColor.preview)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, MFSpacing.l)
        .padding(.vertical, MFSpacing.s)
        .background(fileTargeted ? MFColor.accentFill : MFColor.canvas)
        .dropDestination(for: URL.self) { urls, _ in
            accept(AskSelection.localFiles(urls))
        } isTargeted: { fileTargeted = $0 }
    }

    private var reviewButton: some View {
        Button("Review sources", systemImage: "text.magnifyingglass") { review(.empty) }
            .buttonStyle(.mfPrimary)
            .keyboardShortcut("e", modifiers: [.command, .shift])
            .help("Review sources (⇧⌘E)")
            .accessibilityHint("Choose sources and ask a question.")
    }

    private var inputButtons: some View {
        HStack(spacing: MFSpacing.s) {
            Button("Paste Selection", systemImage: "doc.on.clipboard", action: pasteSelection)
                .buttonStyle(.mfSecondary)
                .keyboardShortcut("v", modifiers: [.command, .shift])
                .help("Paste copied text or files for review (⇧⌘V), or drop selected text here")
                .background(textTargeted ? MFColor.accentFill : Color.clear, in: Capsule())
                .dropDestination(for: String.self) { items, _ in
                    accept(items.count == 1 ? items.first.flatMap(AskSelection.selectedText) : nil)
                } isTargeted: { textTargeted = $0 }
            Button("Choose Files…", systemImage: "folder", action: pick)
                .buttonStyle(.mfSecondary)
                .keyboardShortcut("o", modifiers: [.command, .control])
                .help("Choose documents for review (⌃⌘O) or drop them here")
        }
    }

    func pasteSelection() { accept(paste()) }

    func pick() {
        guard let urls = chooseFiles() else { return }
        accept(AskSelection.localFiles(urls))
    }

    @discardableResult
    func accept(_ selection: AskSelection?) -> Bool {
        guard let selection else {
            feedback = "Choose local files or a nonempty text selection."
            return false
        }
        feedback = nil
        review(selection)
        return true
    }
}
