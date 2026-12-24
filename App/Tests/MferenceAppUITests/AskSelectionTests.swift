import AppKit
import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import SwiftUI
import Testing

@MainActor
@Suite struct AskSelectionTests {
    private func board() -> NSPasteboard {
        let board = NSPasteboard(name: .init("ai.mference.tests.selection.\(UUID().uuidString)"))
        board.clearContents()
        return board
    }

    @Test func servicesMenuNamesAnInstalledReadOnlySelector() throws {
        let info = try ShellBundleTests.plist("Info.plist")
        let entries = try #require(info["NSServices"] as? [[String: Any]])
        let entry = try #require(entries.first { $0["NSMessage"] as? String == "askSelection" })
        let message = try #require(entry["NSMessage"] as? String)
        let title = try #require(entry["NSMenuItem"] as? [String: String])
        #expect(title["default"] == "Ask Mference")
        #expect(entry["NSPortName"] as? String == info["CFBundleExecutable"] as? String)
        let types = try #require(entry["NSSendTypes"] as? [String])
        let expected = [NSPasteboard.PasteboardType.fileURL, .string].map(\.rawValue)
        #expect(Set(types) == Set(expected))
        #expect(entry["NSReturnTypes"] == nil)
        #expect(SelectionService.shared.responds(to: NSSelectorFromString(message + ":userData:error:")))
    }

    @Test func explicitPastePreservesTheSelectionAndNeverTreatsAPathAsAFile() {
        let board = board()
        defer { board.releaseGlobally() }
        let text = "  file:///tmp/Example.csv\n決定 €20\t\n"
        board.setString(text, forType: .string)
        #expect(AskSelection.read(board) == .text(text))
        #expect(board.string(forType: .string) == text)
    }

    @Test func finderFilesAreReviewedInOrderWithoutTreatingDisplayNamesAsText() {
        let board = board()
        defer { board.releaseGlobally() }
        let urls = ["Alpha.txt", "Quarterly Prices.csv"].map { URL(fileURLWithPath: "/synthetic/\($0)") }
        board.writeObjects([urls[0] as NSURL, urls[1] as NSURL, "Selected documents" as NSString])
        #expect(AskSelection.read(board) == .files(urls))
    }

    @Test func aDamagedFileItemDoesNotSilentlyDropPartOfTheSelection() throws {
        let board = board()
        defer { board.releaseGlobally() }
        let first = NSPasteboardItem()
        first.setString("file:///synthetic/First.csv", forType: .fileURL)
        let second = NSPasteboardItem()
        second.setString("https://example.invalid/not-a-file", forType: .fileURL)
        second.setString("Misleading fallback", forType: .string)
        try #require(board.writeObjects([first, second]))
        #expect(AskSelection.read(board) == nil)
    }

    @Test func emptyOrUnsupportedContentDoesNotOpenReview() {
        let board = board()
        defer { board.releaseGlobally() }
        #expect(AskSelection.read(board) == nil)
        board.setString(" \n\t", forType: .string)
        #expect(AskSelection.read(board) == nil)
        board.clearContents()
        board.setData(Data([0x89, 0x50]), forType: .png)
        #expect(AskSelection.read(board) == nil)
        #expect(AskSelection.selectedText("Before\u{0}after") == nil)
    }

    @Test func fileDropsRejectNonFilesAndMixedRemoteSelections() throws {
        let file = URL(fileURLWithPath: "/synthetic/report.csv")
        let web = try #require(URL(string: "https://example.invalid/report.csv"))
        let remote = try #require(URL(string: "file://remote.invalid/report.csv"))
        let relative = try #require(URL(string: "file:relative.csv"))
        #expect(AskSelection.localFiles([]) == nil)
        #expect(AskSelection.localFiles([file, web]) == nil)
        #expect(AskSelection.localFiles([remote]) == nil)
        #expect(AskSelection.localFiles([relative]) == nil)
        #expect(AskSelection.localFiles([file]) == .files([file]))
    }

    @Test func serviceUsesOnlyTheProvidedPasteboardAndRejectsAnEmptyRequest() {
        let board = board()
        defer { board.releaseGlobally() }
        var opened: [AskSelection] = []
        let service = SelectionService { opened.append($0) }
        var error: NSString?
        service.askSelection(board, userData: nil, error: &error)
        #expect(error != nil)
        #expect(opened.isEmpty)
        let selection = "Check the new price."
        board.setString(selection, forType: .string)
        error = nil
        service.askSelection(board, userData: nil, error: &error)
        #expect(error == nil)
        #expect(opened == [.text(selection)])
    }

    @Test(arguments: [420, 960])
    func visibleActionsHandOffOnlyTheExplicitInput(width: Int) throws {
        var reads = 0
        var opened: [AskSelection] = []
        let file = URL(fileURLWithPath: "/synthetic/sheet.csv")
        let bar = AskSelectionBar(review: { opened.append($0) }, chooseFiles: { [file] }, paste: {
            reads += 1
            return .text("Selected quote")
        })
        let host = NSHostingView(rootView: bar.frame(width: CGFloat(width)).environment(\.accessibilityEnabled, true))
        host.frame = CGRect(origin: .zero, size: host.fittingSize)
        host.layoutSubtreeIfNeeded()
        // Walk the local SwiftUI tree as NotesScreenTests does. No system-wide AX permission.
        var buttons = [String: [NSObject]]()
        func visit(_ element: Any, depth: Int = 0) {
            guard depth < 20, let node = element as? NSObject else { return }
            func read(_ name: String) -> Any? {
                node.responds(to: NSSelectorFromString(name)) ? node.value(forKey: name) : nil
            }
            if read("accessibilityRole") as? String == "AXButton",
               let id = read("accessibilityIdentifier") as? String {
                buttons[id, default: []].append(node)
            }
            for child in read("accessibilityChildren") as? [Any] ?? [] { visit(child, depth: depth + 1) }
        }
        visit(host)
        #expect(reads == 0)
        for id in ["find.review", "find.files", "find.paste"] {
            let matches = try #require(buttons[id])
            try #require(matches.count == 1)
            let button = matches[0] as AnyObject
            let pressed = withExtendedLifetime(host) { button.accessibilityPerformPress?() ?? false }
            try #require(pressed)
        }
        #expect(reads == 1)
        #expect(opened == [.empty, .files([file]), .text("Selected quote")])
    }

    @Test func openingThePanelAndCancellingThePickerNeverReadTheClipboard() throws {
        var reads = 0
        var opened: [AskSelection] = []
        let bar = AskSelectionBar(review: { opened.append($0) }, chooseFiles: { nil }, paste: {
            reads += 1
            return .text("Only the selection")
        })
        try HarnessSnapshotTests.render(bar, name: "Ask-selection", size: CGSize(width: 590, height: 100))
        #expect(reads == 0)
        bar.pick()
        #expect(opened.isEmpty)
        bar.pasteSelection()
        #expect(reads == 1)
        #expect(opened == [.text("Only the selection")])
    }

    @Test func chosenFilesAndDroppedTextUseTheSameHandoffWithoutReadingTheClipboard() {
        let files = [URL(fileURLWithPath: "/synthetic/Prices.csv")]
        var opened: [AskSelection] = []
        let bar = AskSelectionBar(review: { opened.append($0) }, chooseFiles: { files }, paste: {
            Issue.record("Unexpected paste")
            return nil
        })
        bar.pick()
        let accepted = bar.accept(AskSelection.selectedText("Decision at 12:34"))
        #expect(accepted)
        #expect(opened == [.files(files), .text("Decision at 12:34")])
    }

    @Test func reviewAndAskInChatAreSeparateActions() throws {
        var opened: [AskSelection] = []
        var chats: [URL] = []
        let model = FindViewModel(find: .preview())
        let panel = FindPanelView(model: model, session: PricingPanelSession(), isPrivate: { true },
                                  askAbout: { chats.append($0) }, openFind: {}, close: {},
                                  review: { opened.append($0) })
        try HarnessSnapshotTests.render(panel, name: "Ask-entry", size: FindMetrics.panelSize)
        #expect(!model.find.settings.enabled)
        #expect(opened.isEmpty && chats.isEmpty)
        let result = FindPreviewTests.result("/synthetic/sample.txt")
        model.apply(FindResults(query: "sample", results: [result], wordsOnly: true, seconds: 0.01))
        panel.reviewFile(URL(fileURLWithPath: "/synthetic/stale.txt"))
        #expect(opened.isEmpty && chats.isEmpty)
        panel.reviewFile(result.url)
        #expect(opened == [.files([result.url])])
        #expect(chats.isEmpty)
        panel.askAbout(result.url)
        #expect(chats == [result.url])
        #expect(opened.count == 1)
    }
}
