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

    /// Nobody at a locked Mference may say yes to a permission for the person.
    /// A lock also closes the alert (`AppRuntime.hideForLock`); then it is
    /// shown again after the unlock.
    static func reason(_ present: @escaping LivePermissionBroker.ReasonPresenter,
                       behind lock: AppLock) -> LivePermissionBroker.ReasonPresenter {
        { permission in
            guard await lock.isOn else { return await present(permission) }
            while await lock.waitUntilUnlocked() {
                if await present(permission) { return true }
                guard await lock.isLocked else { return false }
            }
            return false
        }
    }
}
