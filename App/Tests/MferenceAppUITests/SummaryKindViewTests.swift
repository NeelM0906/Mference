import Foundation
import MferenceAppCore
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

    @Test func theSwitcherShowsOnceDetectedOrWritten() {
        let talk = RecordingKindDetection(kind: .talk, reason: "One speaker, no tasks heard")
        #expect(NoteRecordingHeader.showsSwitcher(detection: talk, summaryState: .failed))
        // Written before kinds: shown, nothing marked detected.
        #expect(NoteRecordingHeader.showsSwitcher(detection: nil, summaryState: .written))
        #expect(!NoteRecordingHeader.showsSwitcher(detection: nil, summaryState: RecordingSummaryState.none))
        #expect(!NoteRecordingHeader.showsSwitcher(detection: nil, summaryState: nil))
    }
}
