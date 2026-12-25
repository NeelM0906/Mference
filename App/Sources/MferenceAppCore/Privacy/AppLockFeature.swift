import Foundation

extension OpenAgentFeatures {
    /// App Lock: Touch ID or the Mac password before Mference shows anything
    /// (App/CONTRACTS.md, "App Lock"). While it is off there is no setting for
    /// it, nothing watches for use, and the lock is always open.
    public static let appLock = false
}

extension AppServices {
    /// A lock left on by a build that offers it must not lock one that has no
    /// setting to turn it off, so without the feature nothing saved is read.
    static func makeAppLock(_ settings: AppSettings, isOffered: Bool = OpenAgentFeatures.appLock) -> AppLock {
        AppLock(store: isOffered ? settings.store : InMemorySettingsStore())
    }

    /// Nobody at a locked Mference may say yes to a permission for the person:
    /// `ask` opens its alert only while Mference is open, and an answer counts
    /// only if it still is. A lock closes the alert (`AppRuntime.hideForLock`);
    /// then it is shown again after the unlock.
    static func reason(_ ask: @escaping @MainActor @Sendable (AppPermission) -> Bool,
                       behind lock: AppLock) -> LivePermissionBroker.ReasonPresenter {
        { permission in
            guard await lock.isOn else { return await ask(permission) }
            while await lock.waitUntilUnlocked() {
                // From the run loop and not inside a main-actor job: a modal
                // alert in one holds up all others, and with them the idle time.
                let answer: Bool? = await withCheckedContinuation { done in
                    RunLoop.main.perform(inModes: [.common]) {
                        MainActor.assumeIsolated {
                            guard !lock.isLocked else { return done.resume(returning: nil) }
                            let goesOn = ask(permission)
                            done.resume(returning: lock.isLocked ? nil : goesOn)
                        }
                    }
                }
                if let answer { return answer }
            }
            return false
        }
    }
}
