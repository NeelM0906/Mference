import AppKit
import Foundation
import MferenceAppCore
import MferenceDesign
import SwiftUI
import Testing
@testable import MferenceAppUI

/// The "Summarised as" row of a finished recording: the detected kind is
/// marked, talks say why they list no tasks, and the switcher waits while
/// a summary is being written.
@Suite struct SummaryKindViewTests {
    @Test func theDetectedKindIsMarked() {
        #expect(SummaryKindSwitcher.title(.talk, detected: .talk) == "Talk · detected")
        #expect(SummaryKindSwitcher.title(.meeting, detected: .talk) == "Meeting")
        #expect(SummaryKindSwitcher.title(.memo, detected: nil) == "Memo")
    }

    @Test func talksAndLecturesSayTheyListNoTasks() {
        #expect(SummaryKindCopy.noTasksLine(.talk)
            == "No action items: this recording is a talk. Switch to Meeting to list tasks anyway.")
        #expect(SummaryKindCopy.noTasksLine(.lecture)?.contains("a lecture") == true)
        #expect(SummaryKindCopy.noTasksLine(.meeting) == nil)
        #expect(SummaryKindCopy.noTasksLine(.memo) == nil)
    }

    @Test func theSwitcherWaitsWhileASummaryIsWritten() {
        #expect(NoteRecordingHeader.canSwitch(.written))
        #expect(NoteRecordingHeader.canSwitch(.failed("Couldn't write a summary")))
        #expect(NoteRecordingHeader.canSwitch(.none))
        #expect(!NoteRecordingHeader.canSwitch(.queued))
        #expect(!NoteRecordingHeader.canSwitch(.waitingForChat))
        #expect(!NoteRecordingHeader.canSwitch(.writing(nil)))
    }

    /// The labels never shorten: at the default window the four kinds still
    /// show as buttons (the reason moves below the row, then the caption
    /// goes), and at the smallest window the kinds fold into a menu that fits.
    @Test func theKindRowFitsWithoutShorteningItsLabels() {
        let detection = RecordingKindDetection(kind: .talk, reason: "One speaker, no tasks heard")
        func width(_ layout: SummaryKindSwitcher.Layout) -> CGFloat {
            let switcher = SummaryKindSwitcher(selected: .talk, detection: detection, isEnabled: true) { _ in }
            return NSHostingView(rootView: SummaryKindRow(switcher: switcher, tab: .constant(.summary), layout: layout))
                .fittingSize.width
        }
        let widths = SummaryKindSwitcher.Layout.allCases.map(width)
        // Each step is narrower than the one before.
        #expect(zip(widths, widths.dropFirst()).allSatisfy { $0 > $1 })
        let defaultRoom = NoteRecordingHeader.kindRowWidth(windowWidth: MFLayout.defaultWindow.width)
        #expect(SummaryKindSwitcher.Layout.allCases.contains { $0 != .menu && width($0) <= defaultRoom })
        let smallestRoom = NoteRecordingHeader.kindRowWidth(windowWidth: MFLayout.minimumWindow.width)
        #expect(width(.menu) <= smallestRoom)
        // Only the widest form keeps the reason in the row; the others show it below.
        #expect(SummaryKindSwitcher.Layout.allCases.filter(\.showsReasonInline) == [.full])
    }

    /// Folded into a menu, the switcher still says which kind is chosen.
    @Test(.enabled(if: ProcessInfo.processInfo.operatingSystemVersion.majorVersion >= 27,
                   "On macOS 26.7.3 a lone menu that nobody reads has no accessibility tree"))
    func theMenuSaysWhichKindIsChosen() {
        let detection = RecordingKindDetection(kind: .talk, reason: "One speaker, no tasks heard")
        let switcher = SummaryKindSwitcher(selected: .talk, detection: detection, isEnabled: true) { _ in }
        let view = NSHostingView(rootView: switcher.laidOut(.menu))
        view.frame = CGRect(origin: .zero, size: view.fittingSize)
        view.layoutSubtreeIfNeeded()
        // Every value and title in the view's accessibility tree.
        func values(_ element: Any, depth: Int = 0) -> [String] {
            guard depth < 12 else { return [] }
            guard let node = element as? NSObject else { return [] }
            func read(_ key: String) -> Any? {
                node.responds(to: NSSelectorFromString(key)) ? node.value(forKey: key) : nil
            }
            let own = [(read("accessibilityValue") as? String).map { "value: " + $0 },
                       (read("accessibilityLabel") as? String).map { "label: " + $0 }].compactMap { $0 }
            let children = read("accessibilityChildren") as? [Any] ?? []
            return own + children.flatMap { values($0, depth: depth + 1) }
        }
        #expect(values(view).contains("value: Talk · detected"))
    }

    @Test func theSwitcherShowsOnceDetectedOrWritten() {
        let talk = RecordingKindDetection(kind: .talk, reason: "One speaker, no tasks heard")
        #expect(NoteRecordingHeader.showsSwitcher(detection: talk, summaryState: .failed))
        // Written before kinds: shown, nothing marked detected.
        #expect(NoteRecordingHeader.showsSwitcher(detection: nil, summaryState: .written))
        #expect(!NoteRecordingHeader.showsSwitcher(detection: nil, summaryState: RecordingSummaryState.none))
        #expect(!NoteRecordingHeader.showsSwitcher(detection: nil, summaryState: nil))
    }
}
