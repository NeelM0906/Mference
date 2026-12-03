import MferenceAppCore
import MferenceDesign
import Observation
import SwiftUI

/// What the menu bar item and the quit confirmation can do to the meeting
/// that is recording. N4's `MeetingSession` provides it (through an adapter
/// in `VoiceModels`); tests use a double.
@MainActor
public protocol LiveRecordingControls: AnyObject {
    func pauseRecording() async
    func resumeRecording() async
    /// Mark moment (⇧⌘M): a marker line at the recording time.
    func markMomentInRecording() async
    /// Stop and summarize (the menu bar): a normal stop; the last phrases,
    /// the speaker pass and the summary follow as usual.
    func stopRecording() async
    /// Quit: the session ends the meeting through the speech service's quick
    /// shutdown (finishing deferred to the next launch), saves that end and
    /// leaves the summary to the next launch.
    func finishForQuit() async
}

/// The menu bar item's menu while a meeting records (D7): the time, the
/// call-audio hint when there is one, Open, Pause or Resume, Stop.
public struct RecordingMenuContent: View {
    let live: LiveSessionStatus
    let controls: (any LiveRecordingControls)?
    let callAudioHint: CallAudioHintActions?
    let onOpen: () -> Void

    /// The hint line's text and actions, from `VoiceModels`.
    public struct CallAudioHintActions {
        let message: String
        let openSettings: () -> Void
        let dismiss: () -> Void

        public init(message: String, openSettings: @escaping () -> Void, dismiss: @escaping () -> Void) {
            self.message = message
            self.openSettings = openSettings
            self.dismiss = dismiss
        }
    }

    public init(live: LiveSessionStatus, controls: (any LiveRecordingControls)?,
                callAudioHint: CallAudioHintActions? = nil, onOpen: @escaping () -> Void) {
        self.live = live
        self.controls = controls
        self.callAudioHint = callAudioHint
        self.onOpen = onOpen
    }

    public var body: some View {
        Text(Self.title(live, at: .now))
        if let callAudioHint {
            Divider()
            Text(callAudioHint.message)
            Button("Open Call Audio in System Settings…", action: callAudioHint.openSettings)
            Button("Hide This Hint", action: callAudioHint.dismiss)
        }
        Divider()
        Button("Open the meeting note", action: onOpen)
        if live.isPaused {
            Button("Resume") { Task { await controls?.resumeRecording() } }
                .disabled(controls == nil)
        } else {
            Button("Pause") { Task { await controls?.pauseRecording() } }
                .disabled(controls == nil)
        }
        Button("Stop and summarize") { Task { await controls?.stopRecording() } }
            .disabled(controls == nil)
    }

    static func title(_ live: LiveSessionStatus, at now: Date) -> String {
        (live.isPaused ? "Paused · " : "Recording · ") + VoiceFormat.clock(live.recordedTime(at: now))
    }
}

/// The menu bar label: a red dot and the time.
///
/// No `TimelineView` here: inside a `MenuBarExtra` label it makes the
/// status item redraw without pause (a pegged main thread and gigabytes of
/// status-bar images within a minute, so the app hangs as soon as a meeting
/// starts). `RecordingMenuClock` ticks once a second instead.
public struct RecordingMenuLabel: View {
    let live: LiveSessionStatus
    let clock: RecordingMenuClock

    public init(live: LiveSessionStatus, clock: RecordingMenuClock) {
        self.live = live
        self.clock = clock
    }

    public var body: some View {
        Label(Self.text(live, at: clock.now),
              systemImage: live.isPaused ? "pause.circle" : "record.circle")
            .monospacedDigit()
            .onAppear { clock.start(anchoredAt: live.updatedAt) }
            .onChange(of: live.updatedAt) { _, anchor in clock.start(anchoredAt: anchor) }
            .onDisappear { clock.stop() }
    }

    /// The label's time at `now`, the same whole second the timer chip shows.
    static func text(_ live: LiveSessionStatus, at now: Date) -> String {
        VoiceFormat.clock(VoiceFormat.liveTime(live, at: now))
    }
}

/// The menu bar label's clock: `now` advances once a second while a meeting
/// records, in phase with the status's `updatedAt` (as the timer chip's and
/// the recording bar's clocks are), and in every run-loop mode, so it keeps
/// ticking while the menu is open.
@MainActor @Observable
public final class RecordingMenuClock {
    public private(set) var now: Date
    @ObservationIgnored private var timer: Timer?

    public init(now: Date = .now) { self.now = now }

    /// Starts (or re-phases) the ticks at `anchor` plus whole seconds.
    public func start(anchoredAt anchor: Date) {
        stop()
        now = .now
        let timer = Timer(fire: Self.nextTick(after: now, anchoredAt: anchor), interval: 1,
                          repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.now = .now }
        }
        timer.tolerance = 0.05
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    public func stop() {
        timer?.invalidate()
        timer = nil
    }

    /// The first whole second after `now`, counted from `anchor`, plus a
    /// few milliseconds so the label reads the new second when it fires.
    static func nextTick(after now: Date, anchoredAt anchor: Date) -> Date {
        let elapsed = max(0, now.timeIntervalSince(anchor))
        return anchor.addingTimeInterval(elapsed.rounded(.down) + 1 + 0.01)
    }
}
