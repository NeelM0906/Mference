import Foundation
import Testing

/// Waits until `condition` holds, checking every few milliseconds, for up
/// to `timeout` (generous, so a loaded machine never fails a test that would
/// pass). Records an issue if it never holds. Tests wait for the specific
/// state they need this way, never for a count of yields.
///
/// The timeout counts time this wait could have seen progress, not wall
/// time: each check-to-check gap adds at most `maxCountedGap`. When another
/// test holds the main actor for seconds (a full-suite run renders whole
/// screens with `ImageRenderer`), the work this test waits for is queued
/// behind that block too, so the block must not use up the budget before
/// that work has had a chance to run.
@MainActor
func waitUntil(_ what: String = "the condition", timeout: Duration = .seconds(10),
               sourceLocation: SourceLocation = #_sourceLocation,
               _ condition: @MainActor () -> Bool) async {
    let maxCountedGap: Duration = .milliseconds(250)
    var counted: Duration = .zero
    var lastCheck = ContinuousClock.now
    while !condition() {
        let now = ContinuousClock.now
        counted += min(now - lastCheck, maxCountedGap)
        lastCheck = now
        guard counted < timeout else {
            Issue.record("Timed out waiting for \(what)", sourceLocation: sourceLocation)
            return
        }
        try? await Task.sleep(for: .milliseconds(2))
    }
}
