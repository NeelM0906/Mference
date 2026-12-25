import Foundation
@testable import MferenceAppCore
import Synchronization
import Testing

/// The one lock in `AppServices`, and what waits for it (App/CONTRACTS.md,
/// "App Lock").
@MainActor
@Suite(.timeLimit(.minutes(1))) struct AppLockServicesTests {
    typealias FakeOwner = AppLockTests.FakeOwner

    func lock(_ answers: [Bool], on: Bool = true) -> AppLock {
        AppLock(store: InMemorySettingsStore([AppLock.isOnKey: on, AppLock.idleKey: 0]), owner: FakeOwner(answers))
    }

    func request(in conversation: UUID) -> ToolApprovalRequest {
        ToolApprovalRequest(conversation: conversation, toolName: "create_note", pluginID: "notes", effect: .changes,
                            presentation: ToolPresentation(title: "Create a note", summary: "Groceries"), mayAllowForChat: true)
    }

    /// Turns the main actor, for what must not have happened.
    func settle() async { for _ in 0..<20 { await Task.yield() } }

    /// A lock left on by another build cannot lock one that has no setting for it.
    @Test func theLockFollowsItsFeature() {
        let settings = AppSettings(store: InMemorySettingsStore([AppLock.isOnKey: true]))
        #expect(AppServices.preview(settings: settings).appLock.isLocked == OpenAgentFeatures.appLock)
        let off = AppServices.makeAppLock(settings, isOffered: false)
        off.lock()
        #expect(!off.isOn && !off.isLocked && off.noteUse())
        #expect(AppServices.makeAppLock(settings, isOffered: true).isLocked)
    }

    @Test func aLockedAppAsksAfterTheUnlock() async {
        let lock = lock([true])
        let approvals = AppServices.preview(appLock: lock).toolApprovals
        let asked = request(in: UUID())
        let task = Task { await approvals.ask(asked) }
        await settle()
        #expect(approvals.pending.isEmpty)
        await lock.unlock()
        await waitUntil { !approvals.pending.isEmpty }
        #expect(approvals.pending.map(\.id) == [asked.id])
        approvals.answer(asked.id, with: .approveOnce)
        #expect(await task.value == .approveOnce)
    }

    /// Two calls wait for the unlock. "Allow for this chat" on the first
    /// covers the second.
    @Test func aGrantCoversTheOtherQuestionThatWaited() async {
        let lock = lock([true])
        let approvals = AppServices.preview(appLock: lock).toolApprovals
        let chat = UUID()
        let first = request(in: chat), second = request(in: chat)
        let tasks = [first, second].map { request in Task { await approvals.ask(request) } }
        await settle()
        await lock.unlock()
        await waitUntil { approvals.pending.count == 2 }
        approvals.answer(approvals.pending[0].id, with: .allowForChat)
        let answers = [await tasks[0].value, await tasks[1].value]
        #expect(Set(answers) == [.allowForChat, .approveOnce] && approvals.pending.isEmpty)
    }

    @Test func stopWhileLockedAsksNothing() async {
        let lock = lock([true])
        let approvals = AppServices.preview(appLock: lock).toolApprovals
        let task = Task { await approvals.ask(request(in: UUID())) }
        await settle()
        task.cancel()
        #expect(await task.value == .cancelled)
        await lock.unlock()
        await settle()
        #expect(approvals.pending.isEmpty)
    }

    // MARK: The reason for a macOS permission

    @Test func aPermissionIsExplainedOnlyAfterTheUnlock() async {
        let lock = lock([true])
        let shown = Mutex<[AppPermission]>([])
        let reason = AppServices.reason({ permission in
            shown.withLock { $0.append(permission) }
            return true
        }, behind: lock)
        let task = Task { await reason(.calendar) }
        await settle()
        #expect(shown.withLock { $0 }.isEmpty)
        await lock.unlock()
        #expect(await task.value)
        #expect(shown.withLock { $0 } == [.calendar])
    }

    /// The lock closes an open alert, which reads as "Not now". Nobody said that.
    @Test func aReasonTheLockClosedIsShownAgain() async {
        let lock = lock([true, true])
        await lock.unlock()
        let shown = Mutex(0)
        let reason = AppServices.reason({ _ in
            let times = shown.withLock { $0 += 1; return $0 }
            if times == 1 { lock.lock() }
            return times == 2
        }, behind: lock)
        let task = Task { await reason(.camera) }
        await waitUntil { lock.isLocked }
        await lock.unlock()
        #expect(await task.value)
        #expect(shown.withLock { $0 } == 2)
    }

    /// The lock fell while the alert was up. Whoever pressed Continue then may
    /// be somebody else, so it does not count.
    @Test func aYesGivenWhileLockedIsNotTaken() async {
        let lock = lock([true, true])
        await lock.unlock()
        let shown = Mutex(0)
        let reason = AppServices.reason({ _ in
            if shown.withLock({ $0 += 1; return $0 }) == 1 { lock.lock() }
            return true
        }, behind: lock)
        let task = Task { await reason(.camera) }
        await waitUntil { shown.withLock { $0 } == 1 && lock.isLocked }
        await settle()
        #expect(lock.isLocked && shown.withLock { $0 } == 1)
        await lock.unlock()
        #expect(await task.value)
        #expect(shown.withLock { $0 } == 2, "asked again after the unlock")
    }

    @Test func notNowIsAnAnswerAndIsNotAskedAgain() async {
        for on in [true, false] {
            let lock = lock([true], on: on)
            await lock.unlock()
            let shown = Mutex(0)
            let reason = AppServices.reason({ _ in shown.withLock { $0 += 1 }; return false }, behind: lock)
            #expect(await !reason(.calendar))
            #expect(shown.withLock { $0 } == 1)
        }
    }
}
