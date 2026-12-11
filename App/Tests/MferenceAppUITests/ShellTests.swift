import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

@Suite struct ShellTests {
    @Test func sectionShortcuts() {
        let keys = ShellModel.sections.map { String(ShellModel.shortcut(for: $0).character) }
        #expect(keys == ["1", "2", "3", "4", "5", "6"])
        #expect(ShellModel.shortcut(for: .scan).character == "6")
        #expect(ShellModel.shortcut(for: .settings).character == ",")
    }

    /// Issue #10: Errands is not offered (no pill, Go menu entry, ⌘K row or
    /// shortcut) while it is still to come; the shared `AppSection` keeps it.
    @Test func errandsIsHiddenFromTheShell() {
        #expect(ShellModel.sections.map(\.title) == ["Chat", "Find", "Mail", "Calendar", "Notes", "Scan"])
        #expect(AppSection.pills.contains(.errands), "the shared contract is unchanged")
        #expect(ShellModel.shortcut(for: .errands).character != "6")

        let model = ShellModel(selection: .errands, defaults: nil)
        #expect(model.selection == .chat, "a restored or scripted Errands opens Chat")
        model.show(.mail)
        model.show(.errands)
        #expect(model.selection == .chat)
        model.toggleSettings()
        model.toggleSettings()
        #expect(model.selection == .chat)
    }

    @Test func showSelectsAndClosesSearch() {
        let model = ShellModel(defaults: nil)
        #expect(model.selection == .chat)
        model.isSearchPresented = true
        model.show(.scan)
        #expect(model.selection == .scan)
        #expect(!model.isSearchPresented)
    }

    @Test func settingsGearReturnsToThePreviousSection() {
        let model = ShellModel(selection: .mail, defaults: nil)
        model.toggleSettings()
        #expect(model.selection == .settings)
        model.toggleSettings()
        #expect(model.selection == .mail)
        model.show(.scan)
        model.show(.settings)
        model.show(.settings)
        model.toggleSettings()
        #expect(model.selection == .scan, "opening Settings twice keeps the section to return to")
    }

    @Test func appearanceCyclesAndPersists() throws {
        let suite = "ShellTests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = ShellModel(defaults: defaults)
        #expect(model.appearance == .system)
        model.setAppearance(model.appearance.next)
        #expect(model.appearance == .light)
        #expect(ShellModel(defaults: defaults).appearance == .light)
        #expect(ShellModel.Appearance.dark.next == .system)
        #expect(ShellModel.Appearance.system.colorScheme == nil)
    }

    @Test func notesIsBuiltWithItsNoteIcon() {
        #expect(!AppSection.notes.isComingLater)
        #expect(AppSection.notes.systemImage == "note.text")
        #expect(AppSection.allCases.filter(\.isComingLater) == [.errands])
    }

    @Test func phaseCSectionsHaveHonestCopy() {
        for section in AppSection.allCases where section.isComingLater {
            let copy = ComingLaterView.copy(for: section)
            #expect(copy.headline != section.title)
            #expect(copy.detail.contains("later version"))
            #expect(!copy.promise.isEmpty)
        }
    }
}

/// G-A3 renders of the shell: the chrome over each section, as the mockup
/// boards frame them. Written to a temp directory unless MFERENCE_SNAPSHOT_DIR is set.
@Suite struct ShellSnapshotTests {
    static let boards: [(AppSection, String)] = [
        (.chat, "02-chat-web"),
        (.notes, "notes-01-main"),
    ]

    // Each render holds the main actor; yielding between renders lets other
    // suites' queued main-actor work run instead of waiting out the whole
    // loop (a full run once held it ~10 s and timed out the Voice waits).
    @Test(arguments: [ColorScheme.light, .dark])
    func chromeBoards(colorScheme: ColorScheme) async throws {
        for (section, name) in Self.boards {
            await Task.yield()
            let model = ShellModel(selection: section, defaults: nil)
            let url = try Snapshot.render(RootView(model: model, chrome: .inline), name: name, colorScheme: colorScheme)
            #expect(FileManager.default.fileExists(atPath: url.path))
        }
    }

    @Test func everySectionRenders() async throws {
        for section in AppSection.allCases {
            await Task.yield()
            let model = ShellModel(selection: section, defaults: nil)
            let view = Snapshot.framed(RootView(model: model, chrome: .inline), framing: .mockup)
            #expect(ImageRenderer(content: view).cgImage != nil, "\(section) did not render")
        }
    }
}

/// Screens contribute top-bar actions through `shellToolbar`.
@Suite struct ShellToolbarSlotTests {
    final class Seen { var ids: [String] = [] }

    @Test func itemsFromTheScreenReachTheShell() {
        let seen = Seen()
        let screen = VStack {
            Text("Mail").shellToolbar(id: "mail.compose") { Button("Compose") {} }
            Text("List").shellToolbar(id: "mail.refresh") { Button("Refresh") {} }
        }
        let view = screen.overlayPreferenceValue(ShellToolbarKey.self) { items in
            let _ = (seen.ids = items.map(\.id))
            Color.clear
        }
        #expect(ImageRenderer(content: view.frame(width: 300, height: 100)).cgImage != nil)
        #expect(seen.ids == ["mail.compose", "mail.refresh"])
    }

    @Test func screenActionsTakeTheGeneralControlsPlace() {
        #expect(ShellTrailingControls.showsGeneralControls(screenItems: []))
        let scan = ShellToolbarItem(id: "scan.actions", view: AnyView(Text("Open file")))
        #expect(!ShellTrailingControls.showsGeneralControls(screenItems: [scan]))
    }

    /// The section pills step back to icons only when the bar with every
    /// name would not fit, so macOS never folds the screen's actions and
    /// Settings into its » menu (which shows nothing for them).
    @Test func pillsStepBackOnlyWhenTheNamedBarWouldNotFit() {
        // Not measured yet: keep the names.
        #expect(!ShellMetrics.usesCompactPills(windowWidth: 0, fullBarWidth: 900))
        #expect(!ShellMetrics.usesCompactPills(windowWidth: 1_200, fullBarWidth: 0))
        #expect(ShellMetrics.usesCompactPills(windowWidth: 1_000, fullBarWidth: 1_000))
        #expect(!ShellMetrics.usesCompactPills(
            windowWidth: 1_000 + ShellMetrics.toolbarChromeAllowance, fullBarWidth: 1_000))
    }

    @Test func compactPillsAreNarrowerAndKeepTheOpenSectionNamed() {
        let model = ShellModel(selection: .scan, defaults: nil)
        let full = NSHostingView(rootView: ShellPillBar(model: model)).fittingSize.width
        let compact = NSHostingView(rootView: ShellPillBar(model: model, compact: true)).fittingSize.width
        // Five names go; Scan's stays.
        #expect(compact < full - 150)
        let allIcons = NSHostingView(rootView: ShellPillBar(model: ShellModel(selection: .settings, defaults: nil),
                                                            compact: true)).fittingSize.width
        #expect(allIcons < compact)
    }

    @Test func itemsAreEqualByID() {
        let a = ShellToolbarItem(id: "x", view: AnyView(Text("1")))
        let b = ShellToolbarItem(id: "x", view: AnyView(Text("2")))
        #expect(a == b)
    }
}
