import Foundation
import LocalAuthentication
@testable import MferenceAppCore
import Testing

/// A minute at most: a wait that nothing ends would hang the suite.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct AppLockTests {
    /// Answers for Touch ID; never asks the real one.
    final class FakeOwner: OwnerChecking {
        var canAsk = true
        var answers: [Bool]
        var reasons: [String] = []
        var onAsk: () async -> Void = {}
        init(_ answers: [Bool] = []) { self.answers = answers }
        func isOwner(reason: String) async -> Bool {
            reasons.append(reason)
            await onAsk()
            return answers.isEmpty ? false : answers.removeFirst()
        }
    }

    final class Clock {
        var now = ContinuousClock.now
        func pass(_ seconds: Int) { now += .seconds(seconds) }
    }

    /// The lock's timer, which ends when the test says so.
    @MainActor
    final class FakeTimer {
        var asked: [Duration] = []
        private var running: [CheckedContinuation<Void, Never>] = []
        func sleep(_ duration: Duration) async {
            asked.append(duration)
            await withCheckedContinuation { running.append($0) }
        }
        func end(_ index: Int) { running[index].resume() }
    }

    let owner = FakeOwner()
    let clock = Clock()

    func lock(on: Bool = true, minutes: Int = 5, store: InMemorySettingsStore? = nil) -> AppLock {
        let store = store ?? InMemorySettingsStore([AppLock.isOnKey: on, AppLock.idleKey: minutes])
        return AppLock(store: store, owner: owner, now: { [clock] in clock.now })
    }

    @Test func offByDefaultAndNeverLocks() {
        let lock = AppLock(store: InMemorySettingsStore(), owner: owner, now: { [clock] in clock.now })
        clock.pass(86_400)
        lock.lock()
        #expect(!lock.isOn && !lock.isLocked && owner.reasons.isEmpty)
    }

    @Test func lockedAtLaunchUntilTheOwnerAnswers() async {
        owner.answers = [false, true]
        let lock = lock()
        #expect(lock.isLocked)
        #expect(await !lock.unlock() && lock.isLocked, "a wrong finger or Cancel")
        #expect(await lock.unlock() && !lock.isLocked)
        #expect(owner.reasons.count == 2)
    }

    @Test func storedValuesNobodyCanReadLeaveItLocked() async {
        for minutes in [-5, 0, 7, .max] {
            let lock = AppLock(store: InMemorySettingsStore([AppLock.isOnKey: "1", AppLock.idleKey: minutes]), owner: owner,
                               now: { [clock] in clock.now })
            #expect(lock.isOn && lock.isLocked)
            #expect(lock.idleMinutes == (minutes == 0 ? 0 : 5))
            owner.answers = [true]
            #expect(await lock.unlock() && !lock.isLocked)
        }
    }

    /// Nobody touches the window, so only the timer can hide it.
    @Test func theTimerLocksAndUseStartsItAnew() async {
        let timer = FakeTimer()
        owner.answers = [true]
        let lock = AppLock(store: InMemorySettingsStore([AppLock.isOnKey: true, AppLock.idleKey: 5]), owner: owner,
                           now: { [clock] in clock.now }, sleep: { await timer.sleep($0) })
        var locks = 0
        lock.onLock = { locks += 1 }
        await lock.unlock()
        await settle()
        lock.noteUse()
        await settle()
        #expect(timer.asked == [.seconds(300), .seconds(300)])
        timer.end(0)
        await settle()
        #expect(!lock.isLocked && locks == 0, "the first one was cancelled by the use")
        timer.end(1)
        await settle()
        #expect(lock.isLocked && locks == 1)
    }

    /// The Mac woke up and the timer is late: what is open outside the window
    /// still closes, before anybody answers.
    @Test func aLateTimerDoesNotKeepOtherWindowsOpen() async {
        owner.answers = [true, false]
        let lock = lock(minutes: 5)
        await lock.unlock()
        var locks = 0
        lock.onLock = { locks += 1 }
        clock.pass(300)
        #expect(await !lock.unlock() && lock.isLocked && locks == 1)
    }

    @Test func aNewIdleTimeCountsAtOnceAndIsKept() async {
        let store = InMemorySettingsStore([AppLock.isOnKey: true, AppLock.idleKey: 60])
        owner.answers = [true]
        let lock = lock(store: store)
        await lock.unlock()
        lock.setIdleMinutes(7)
        #expect(lock.idleMinutes == 60, "not one of the choices")
        lock.setIdleMinutes(1)
        clock.pass(60)
        #expect(lock.isLocked && self.lock(store: store).idleMinutes == 1)
    }

    @Test func locksAfterTheIdleTimeAndUseStartsItAgain() async {
        owner.answers = [true]
        let lock = lock(minutes: 5)
        await lock.unlock()
        clock.pass(299)
        #expect(!lock.isLocked)
        lock.noteUse()
        clock.pass(299)
        #expect(!lock.isLocked)
        clock.pass(1)
        #expect(lock.isLocked, "read from the clock: no timer has fired")
        lock.noteUse()
        #expect(lock.isLocked, "a click on the locked window does not open it")
    }

    @Test func onlyAtLaunchNeverLocksByItself() async {
        owner.answers = [true]
        let lock = lock(minutes: 0)
        await lock.unlock()
        clock.pass(86_400)
        #expect(!lock.isLocked)
    }

    @Test func turningItOnAndOffAsks() async {
        let store = InMemorySettingsStore()
        owner.answers = [false, true, false, true]
        let lock = lock(store: store)
        #expect(await !lock.setOn(true) && !lock.isOn)
        #expect(await lock.setOn(true) && lock.isOn && !lock.isLocked)
        #expect(self.lock(store: store).isLocked, "and at the next launch")
        #expect(await !lock.setOn(false) && lock.isOn)
        #expect(await lock.setOn(false) && !lock.isOn && !lock.isLocked)
        #expect(!self.lock(store: store).isLocked)
    }

    /// Without a password there is nothing to ask for.
    @Test func anAccountWithNoPasswordCannotLockItselfOut() async {
        owner.canAsk = false
        let off = lock(on: false)
        #expect(await !off.setOn(true) && !off.isOn)
        let on = lock()
        #expect(on.isLocked)
        #expect(await on.unlock() && !on.isLocked && owner.reasons.isEmpty)
        #expect(await on.setOn(false) && !on.isOn, "and it can be turned off")
    }

    // MARK: Questions of what is running

    @Test func aQuestionWaitsForTheUnlock() async {
        owner.answers = [false, true]
        let lock = lock()
        var asked = false
        let errand = Task { asked = await lock.waitUntilUnlocked() }
        await settle()
        await lock.unlock()
        await settle()
        #expect(!asked, "a refused unlock lets nothing through")
        await lock.unlock()
        await errand.value
        #expect(asked)
        #expect(await lock.waitUntilUnlocked(), "at once while open")
    }

    @Test func turningTheLockOffLetsAQuestionThroughToo() async {
        owner.answers = [true]
        let lock = lock()
        let errand = Task { await lock.waitUntilUnlocked() }
        await settle()
        #expect(await lock.setOn(false))
        #expect(await errand.value)
    }

    @Test func stopEndsTheWait() async {
        let lock = lock()
        let errand = Task { await lock.waitUntilUnlocked() }
        await settle()
        errand.cancel()
        #expect(await !errand.value)
        let stopped = Task { () -> Bool in
            withUnsafeCurrentTask { $0?.cancel() }
            return await lock.waitUntilUnlocked()
        }
        #expect(await !stopped.value)
    }

    /// Lets the tasks that can go on do so.
    private func settle() async { for _ in 0..<10 { await Task.yield() } }

    @Test func whatIsOpenOutsideTheWindowHearsOfEachLockOnce() async {
        owner.answers = [true]
        let lock = lock()
        var locks = 0
        lock.onLock = { locks += 1 }
        lock.lock()
        #expect(locks == 0, "locked since launch, when nothing was open yet")
        await lock.unlock()
        lock.lock()
        lock.lock()
        #expect(locks == 1 && lock.isLocked)
    }

    @Test(arguments: [
        LAError(.authenticationFailed), LAError(.userCancel), LAError(.userFallback), LAError(.systemCancel),
        LAError(.appCancel), LAError(.invalidContext), LAError(.notInteractive), LAError(.biometryNotAvailable),
        LAError(.biometryNotEnrolled), LAError(.biometryLockout), LAError(.biometryNotPaired), LAError(.biometryDisconnected),
        NSError(domain: LAErrorDomain, code: -9_999),
        // The same number as "no password is set", from somewhere else.
        NSError(domain: "another.example", code: LAError.passcodeNotSet.rawValue),
    ] as [any Error])
    func everyOtherFailureKeepsItLocked(error: any Error) async {
        for before in [nil, error] as [(any Error)?] {
            var system = DeviceOwnerCheck()
            let person = FakeOwner()
            system.problem = { before }
            system.ask = { reason in
                guard await person.isOwner(reason: reason) else { throw error }
                return true
            }
            let lock = AppLock(store: InMemorySettingsStore([AppLock.isOnKey: true]), owner: system, now: { [clock] in clock.now })
            #expect(await !lock.unlock() && lock.isLocked && lock.needsAnotherTry)
            #expect(await !lock.setOn(false) && lock.isOn && lock.isLocked)
            person.answers = [true]
            #expect(await lock.unlock() && !lock.isLocked && !lock.needsAnotherTry, "and the next try can work")
        }
    }

    @Test func noPasswordSetIsTheOneExceptionAndIsNotAsked() async {
        var system = DeviceOwnerCheck()
        system.problem = { LAError(.passcodeNotSet) }
        system.ask = { _ in
            Issue.record("there is nothing to ask for")
            return false
        }
        #expect(!system.canAsk)
        let lock = AppLock(store: InMemorySettingsStore([AppLock.isOnKey: true]), owner: system, now: { [clock] in clock.now })
        #expect(lock.isLocked)
        #expect(await lock.unlock() && !lock.isLocked)
    }

    @Test func oneQuestionAtATime() async {
        let lock = lock()
        var second: Bool?
        owner.answers = [true]
        owner.onAsk = {
            second = await lock.unlock()
            #expect(!lock.needsAnotherTry, "nobody has answered yet")
        }
        #expect(await lock.unlock())
        #expect(second == false && owner.reasons.count == 1)
    }

    @Test func theIdleTimeStaysWhileLocked() {
        let lock = lock(minutes: 5)
        lock.setIdleMinutes(0)
        #expect(lock.idleMinutes == 5 && lock.isLocked)
    }
}
