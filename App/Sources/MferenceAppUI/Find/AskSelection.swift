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
            // AppKit omits unreadable items. Require every advertised file
            // while leaving Finder's separate display names out of the count.
            guard let items = board.pasteboardItems,
                  let urls = board.readObjects(forClasses: [NSURL.self],
                                               options: [.urlReadingFileURLsOnly: true]) as? [URL],
                  urls.count == items.count(where: { $0.types.contains(.fileURL) }) else { return nil }
            return localFiles(urls)
        }
        return board.string(forType: .string).flatMap(selectedText)
    }

    static func selectedText(_ text: String) -> Self? {
        guard !text.utf8.contains(0),
              text.unicodeScalars.contains(where: { !$0.properties.isWhitespace }) else { return nil }
        return .text(text)
    }

    static func localFiles(_ urls: [URL]) -> Self? {
        guard !urls.isEmpty, urls.allSatisfy({ url in
            url.isFileURL && url.path(percentEncoded: false).hasPrefix("/") &&
                ["", "localhost"].contains(url.host()?.lowercased() ?? "")
        }) else { return nil }
        return .files(urls)
    }
}

struct AskSelectionBar: View {
    let review: (AskSelection) -> Void
    let chooseFiles: () -> [URL]?
    var paste: () -> AskSelection? = { AskSelection.read(.general) }

    @State private var feedback: String?
    @AccessibilityFocusState private var feedbackFocused: Bool
    @State private var textTargeted = false
    @State private var fileTargeted = false

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.xs) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: MFSpacing.s) {
                    reviewButton(showKeys: true)
                    inputButtons(showKeys: true)
                    Spacer(minLength: MFSpacing.s)
                    Text("Drop files here or text on Paste Selection")
                        .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                }
                HStack(spacing: MFSpacing.s) {
                    reviewButton(showKeys: false)
                    inputButtons(showKeys: false)
                }
                VStack(alignment: .leading, spacing: MFSpacing.s) {
                    reviewButton(showKeys: false)
                    inputButtons(showKeys: false)
                }
            }
            if let feedback {
                Text(feedback).font(MFFont.callout).foregroundStyle(MFColor.preview)
                    .accessibilityFocused($feedbackFocused)
                    .onAppear { feedbackFocused = true }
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

    private func actionLabel(_ title: String, icon: String, keys: String?, primary: Bool = false) -> some View {
        HStack(spacing: MFSpacing.s) {
            Label(title, systemImage: icon)
            if let keys { MFKeycap(keys, onInk: primary).accessibilityHidden(true) }
        }
    }

    private func reviewButton(showKeys: Bool) -> some View {
        Button { review(.empty) } label: {
            actionLabel("Review sources", icon: "text.magnifyingglass", keys: showKeys ? "⇧⌘E" : nil, primary: true)
        }
        .buttonStyle(.mfPrimary)
        .keyboardShortcut("e", modifiers: [.command, .shift])
        .help("Review sources (⇧⌘E)")
        .accessibilityIdentifier("find.review")
        .accessibilityHint("Choose sources and ask a question.")
    }

    private func inputButtons(showKeys: Bool) -> some View {
        HStack(spacing: MFSpacing.s) {
            Button(action: pasteSelection) {
                actionLabel("Paste Selection", icon: "doc.on.clipboard", keys: showKeys ? "⇧⌘V" : nil)
            }
            .buttonStyle(.mfSecondary)
            .keyboardShortcut("v", modifiers: [.command, .shift])
            .accessibilityIdentifier("find.paste")
            .accessibilityHint("Review copied text or files from the clipboard.")
            .help("Paste copied text or files for review (⇧⌘V), or drop selected text here")
            .background(textTargeted ? MFColor.accentFill : Color.clear, in: Capsule())
            .dropDestination(for: String.self) { items, _ in
                accept(items.count == 1 ? items.first.flatMap(AskSelection.selectedText) : nil)
            } isTargeted: { textTargeted = $0 }
            Button(action: pick) {
                actionLabel("Choose Files…", icon: "folder", keys: showKeys ? "⌃⌘O" : nil)
            }
            .buttonStyle(.mfSecondary)
            .keyboardShortcut("o", modifiers: [.command, .control])
            .accessibilityIdentifier("find.files")
            .accessibilityHint("Select one or more local files to review.")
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
