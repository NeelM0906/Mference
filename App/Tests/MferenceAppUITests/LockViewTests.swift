import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

@MainActor
@Suite(.serialized) struct LockViewTests {
    /// Never asks for a real fingerprint.
    struct NoOwner: OwnerChecking {
        var canAsk = true
        func isOwner(reason: String) async -> Bool { false }
    }

    static func lock(on: Bool, canAsk: Bool = true) -> AppLock {
        AppLock(store: InMemorySettingsStore(["appLock.isOn": on, "appLock.idleMinutes": 5]), owner: NoOwner(canAsk: canAsk))
    }

    @Test func everyChoiceHasItsWords() {
        #expect(AppLock.idleChoices.map(AppLockSettings.title(minutes:))
                == ["1 minute away", "5 minutes away", "15 minutes away", "1 hour away", "Only when it opens"])
    }

    @Test func theSettingSaysWhatItDoesNotDo() {
        #expect(AppLockSettings.limits.contains("does not encrypt your files"))
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func snapshots(scheme: ColorScheme) throws {
        let suffix = scheme == .dark ? "-dark" : ""
        try HarnessSnapshotTests.render(LockScreen(lock: Self.lock(on: true)), name: "privacy-lock" + suffix,
                                        size: CGSize(width: 1300, height: 830), colorScheme: scheme)
        for (name, lock) in [("on", Self.lock(on: true)), ("off", Self.lock(on: false)), ("no-password", Self.lock(on: false, canAsk: false))] {
            try HarnessSnapshotTests.render(AppLockSettings(lock: lock).padding(MFSpacing.xxl), name: "privacy-lock-settings-\(name)" + suffix,
                                            size: CGSize(width: 640, height: 420), colorScheme: scheme)
        }
    }
}
