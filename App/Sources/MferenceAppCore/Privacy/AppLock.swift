import Foundation
import LocalAuthentication
import Observation

/// Asks the person to prove it is them. The app's is Touch ID or the Mac
/// password; tests pass a fake.
@MainActor
public protocol OwnerChecking {
    /// False only when this account has no password, so that there is nothing
    /// to ask for.
    var canAsk: Bool { get }
    /// `reason` completes "Mference is trying to ...". False for every other
    /// answer than a yes: Cancel, a wrong finger, Touch ID locked out, an
    /// error nobody knows.
    func isOwner(reason: String) async -> Bool
}

public struct DeviceOwnerCheck: OwnerChecking {
    /// Why macOS cannot ask now; nil when it can.
    var problem: @MainActor () -> (any Error)? = {
        var error: NSError?
        // In steps: the compiler of Xcode 26 does not find one type for both errors.
        if LAContext().canEvaluatePolicy(.deviceOwnerAuthentication, error: &error) { return nil }
        if let error { return error }
        return LAError(.authenticationFailed)
    }
    var ask: @MainActor (String) async throws -> Bool = { reason in
        // A new context each time: a used one stays unlocked. Held until the
        // answer is there: macOS cancels the question of one that goes away.
        let context = LAContext()
        defer { context.invalidate() }
        return try await context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason)
    }

    public init() {}

    public var canAsk: Bool { (problem() as? LAError)?.code != .passcodeNotSet }

    public func isOwner(reason: String) async -> Bool { (try? await ask(reason)) == true }
}

/// Hides Mference until the person unlocks it, at launch and after a time
/// without use. It does not encrypt anything. Every way into the app asks
/// `isLocked` before it shows or takes content: the window, the ⌥Space panel,
/// the menu bar items, the main menu's own commands and the "Ask Mference"
/// service (App/CONTRACTS.md, "App Lock"). The main window calls `lock()` when it closes. What runs goes on;
/// its next question waits for `waitUntilUnlocked()`.
@MainActor
@Observable
public final class AppLock {
    /// Minutes without use before it locks. 0: only at launch.
    public static let idleChoices = [1, 5, 15, 60, 0]
    static let isOnKey = "appLock.isOn"
    static let idleKey = "appLock.idleMinutes"

    public private(set) var isOn: Bool
    public private(set) var idleMinutes: Int
    /// Set at launch and by the idle time; `isLocked` also reads the clock.
    private var locked: Bool
    /// Whether the system's own question is on screen.
    public private(set) var isAsking = false
    /// The last try to unlock did not work; the person can try again.
    public private(set) var needsAnotherTry = false

    /// Runs once each time it locks, for what is open outside the window.
    /// `AppRuntime.hideForLock()` is its only owner.
    @ObservationIgnored public var onLock: () -> Void = {}

    @ObservationIgnored private let store: any SettingsStore
    @ObservationIgnored private let owner: any OwnerChecking
    /// Counts on while the Mac sleeps, and nobody can set it back.
    @ObservationIgnored private let now: () -> ContinuousClock.Instant
    @ObservationIgnored private let sleep: @Sendable (Duration) async throws -> Void
    @ObservationIgnored private var lastUse: ContinuousClock.Instant
    @ObservationIgnored private var idle: Task<Void, Never>?
    @ObservationIgnored private var waiting: [UUID: CheckedContinuation<Bool, Never>] = [:]

    public init(store: any SettingsStore, owner: any OwnerChecking = DeviceOwnerCheck(),
                now: @escaping () -> ContinuousClock.Instant = { .now },
                sleep: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0, clock: .continuous) }) {
        self.store = store
        self.owner = owner
        self.now = now
        self.sleep = sleep
        // A value that nobody can read is no reason to leave it open.
        let isOn = store.object(forKey: Self.isOnKey).map { $0 as? Bool ?? true } ?? false
        self.isOn = isOn
        let minutes = store.object(forKey: Self.idleKey) as? Int ?? 5
        idleMinutes = Self.idleChoices.contains(minutes) ? minutes : 5
        lastUse = now()
        locked = isOn
    }

    isolated deinit { idle?.cancel() }

    /// False when this account has no password: the lock cannot be turned on,
    /// and one that is on opens without asking.
    public var canAsk: Bool { owner.canAsk }

    /// Whether to show nothing of the person's. True as soon as the idle time
    /// is over, also when no timer has fired yet (the Mac slept).
    public var isLocked: Bool { isOn && (locked || isIdle) }

    /// The person used Mference: a click, a key or scrolling in one of its
    /// windows, or a phrase they dictated. While locked it opens nothing.
    /// False for the one that finds the idle time over: it was aimed at what
    /// is hidden now, so it must do nothing else.
    @discardableResult
    public func noteUse() -> Bool {
        guard isOn else { return true }
        guard !isLocked else {
            let isTheFirst = !locked
            lock()
            return !isTheFirst
        }
        lastUse = now()
        waitForIdle()
        return true
    }

    /// Locks now, if the lock is on.
    public func lock() {
        guard isOn, !locked else { return }
        locked = true
        idle?.cancel()
        onLock()
    }

    /// For a question that an answer or an errand wants to put: returns at
    /// once while Mference is open, else when the person has unlocked it.
    /// False when the task was cancelled (Stop); then ask nothing.
    public func waitUntilUnlocked() async -> Bool {
        guard isLocked else { return !Task.isCancelled }
        lock()
        let id = UUID()
        let isOpen = await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                if Task.isCancelled { continuation.resume(returning: false) } else { waiting[id] = continuation }
            }
        } onCancel: {
            Task { @MainActor in self.waiting.removeValue(forKey: id)?.resume(returning: false) }
        }
        return isOpen && !Task.isCancelled
    }

    /// Asks for Touch ID or the password. Returns whether Mference is open.
    @discardableResult
    public func unlock() async -> Bool {
        guard isLocked else { return true }
        // The question is on screen already, and nobody has answered it.
        guard !isAsking else { return false }
        needsAnotherTry = false
        guard await confirm("unlock Mference") else {
            needsAnotherTry = true
            return false
        }
        open()
        return true
    }

    /// Turning it on or off both ask first: on, to know that the person can
    /// open it again; off, so that nobody else can.
    @discardableResult
    public func setOn(_ on: Bool) async -> Bool {
        guard on != isOn else { return true }
        guard on ? owner.canAsk : true, await confirm(on ? "turn on App Lock" : "turn off App Lock") else { return false }
        isOn = on
        store.set(on, forKey: Self.isOnKey)
        open()
        return true
    }

    /// A longer time, or none, asks first: it makes the lock weaker, like
    /// turning it off. A shorter one does not. Ignored while locked, like
    /// everything else in Settings, and while a question is on screen: its
    /// answer would overwrite this choice.
    @discardableResult
    public func setIdleMinutes(_ minutes: Int) async -> Bool {
        guard !isLocked, !isAsking, Self.idleChoices.contains(minutes) else { return false }
        let isWeaker = idleMinutes != 0 && (minutes == 0 || minutes > idleMinutes)
        if isOn, isWeaker, await !confirm("change when it locks") { return false }
        idleMinutes = minutes
        store.set(minutes, forKey: Self.idleKey)
        // Counts from here. After a yes it is also open: the timer may have
        // locked it while the question was on screen.
        open()
        return true
    }

    private var isIdle: Bool {
        guard idleMinutes > 0 else { return false }
        return lastUse.duration(to: now()) >= .seconds(idleMinutes * 60)
    }

    private func open() {
        locked = false
        needsAnotherTry = false
        lastUse = now()
        waitForIdle()
        let waited = waiting.values
        waiting = [:]
        waited.forEach { $0.resume(returning: true) }
    }

    /// One question at a time. An account with no password has nothing to ask
    /// for, and must not be shut out of its own app for good.
    private func confirm(_ reason: String) async -> Bool {
        // Idle for too long, and the timer has not said so yet: say it first.
        if isLocked { lock() }
        guard owner.canAsk else { return true }
        guard !isAsking else { return false }
        isAsking = true
        defer { isAsking = false }
        return await owner.isOwner(reason: reason)
    }

    /// So that open windows hide by themselves.
    private func waitForIdle() {
        idle?.cancel()
        guard isOn, idleMinutes > 0 else { return }
        idle = Task { [weak self, sleep, idleMinutes] in
            try? await sleep(.seconds(idleMinutes * 60))
            guard !Task.isCancelled else { return }
            self?.lock()
        }
    }
}
