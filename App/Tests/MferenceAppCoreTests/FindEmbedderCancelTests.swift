import Foundation
import Synchronization
import Testing
@testable import MferenceAppCore

/// PR review (#301): Answer now and Stop cancel a Files search, and the live
/// embedder's wait for its serial queue must end with them, not when the
/// model load or embedding finishes. Model-free: the queue work is a stand-in.
@Suite struct FindEmbedderCancelTests {
    /// Holds a queue until released, or for 10 s at most so a broken
    /// wait cannot hang the suite.
    private final class Gate: Sendable {
        let semaphore = DispatchSemaphore(value: 0)
        func hold() { _ = semaphore.wait(timeout: .now() + .seconds(10)) }
        func release() { semaphore.signal() }
    }

    private final class Count: Sendable {
        private let count = Mutex(0)
        func add() { count.withLock { $0 += 1 } }
        var value: Int { count.withLock { $0 } }
    }

    private final class Flag: Sendable {
        private let value = Mutex(false)
        func set() { value.withLock { $0 = true } }
        var isSet: Bool { value.withLock { $0 } }
    }

    @Test func workReturnsItsResult() async throws {
        let queue = DispatchQueue(label: "test.find.embedder.result")
        let value = try await FindEmbedderLive.queueWork(on: queue, qos: .utility) { 42 }
        #expect(value == 42)
    }

    @Test func anErrorFromTheWorkReachesTheCaller() async throws {
        struct LoadFailed: Error {}
        let queue = DispatchQueue(label: "test.find.embedder.error")
        await #expect(throws: LoadFailed.self) {
            try await FindEmbedderLive.queueWork(on: queue, qos: .utility) { () -> Int in throw LoadFailed() }
        }
    }

    @Test func aCancelWhileQueuedStopsWaitingAndSkipsTheWork() async throws {
        let queue = DispatchQueue(label: "test.find.embedder.queued")
        let gate = Gate()
        queue.async { gate.hold() }
        let ran = Flag()
        let started = ContinuousClock.now
        let task = Task {
            try await FindEmbedderLive.queueWork(on: queue, qos: .utility) { ran.set() }
        }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let result = await task.result
        let waited = ContinuousClock.now - started
        gate.release()
        #expect(waited < .seconds(5), "waited \(waited)")
        #expect(throws: CancellationError.self) { try result.get() }
        // The queue drains; work whose caller left never runs.
        await withCheckedContinuation { done in queue.async { done.resume() } }
        #expect(!ran.isSet)
    }

    @Test func aCancelWhileRunningStopsWaiting() async throws {
        let queue = DispatchQueue(label: "test.find.embedder.running")
        let gate = Gate()
        let entered = DispatchSemaphore(value: 0)
        let started = ContinuousClock.now
        let task = Task {
            try await FindEmbedderLive.queueWork(on: queue, qos: .utility) { () -> Int in
                entered.signal()
                gate.hold()
                return 1
            }
        }
        let didEnter = await withCheckedContinuation { done in
            DispatchQueue.global().async { done.resume(returning: entered.wait(timeout: .now() + 5)) }
        }
        try #require(didEnter == .success)
        task.cancel()
        let result = await task.result
        let waited = ContinuousClock.now - started
        gate.release()
        #expect(waited < .seconds(5), "waited \(waited)")
        #expect(throws: CancellationError.self) { try result.get() }
    }

    @Test func anAlreadyCancelledCallerDoesNotQueueWork() async throws {
        let queue = DispatchQueue(label: "test.find.embedder.precancelled")
        let ran = Flag()
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await FindEmbedderLive.queueWork(on: queue, qos: .utility) {
                ran.set()
            }
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        await withCheckedContinuation { done in queue.async { done.resume() } }
        #expect(!ran.isSet)
    }

    /// A search cancelled while the model loads leaves the loaded model in
    /// the slot; the next search uses it without a second load.
    @Test func aCancelDuringTheLoadKeepsTheModelForTheNextSearch() async throws {
        let queue = DispatchQueue(label: "test.find.embedder.load")
        let slot = ModelSlot<Int>()
        let loads = Count()
        let gate = Gate()
        let entered = DispatchSemaphore(value: 0)
        let first = Task {
            try await FindEmbedderLive.withLoaded(slot, on: queue, qos: .utility, load: { () -> Int in
                loads.add()
                entered.signal()
                gate.hold()
                return 7
            }) { $0 * 2 }
        }
        let didEnter = await withCheckedContinuation { done in
            DispatchQueue.global().async { done.resume(returning: entered.wait(timeout: .now() + 5)) }
        }
        try #require(didEnter == .success)
        let started = ContinuousClock.now
        first.cancel()
        let result = await first.result
        #expect(ContinuousClock.now - started < .seconds(5))
        #expect(throws: CancellationError.self) { try result.get() }
        gate.release()
        let second = try await FindEmbedderLive.withLoaded(slot, on: queue, qos: .utility, load: { () -> Int in
            loads.add()
            return 100
        }) { $0 * 2 }
        #expect(second == 14)
        #expect(loads.value == 1)
    }

    /// A failed load leaves the slot empty, so the next search loads again.
    @Test func aFailedLoadIsTriedAgainByTheNextSearch() async throws {
        struct LoadFailed: Error {}
        let queue = DispatchQueue(label: "test.find.embedder.failedload")
        let slot = ModelSlot<Int>()
        let loads = Count()
        await #expect(throws: LoadFailed.self) {
            try await FindEmbedderLive.withLoaded(slot, on: queue, qos: .utility, load: { () -> Int in
                loads.add()
                throw LoadFailed()
            }) { $0 }
        }
        let value = try await FindEmbedderLive.withLoaded(slot, on: queue, qos: .utility, load: { () -> Int in
            loads.add()
            return 3
        }) { $0 + 1 }
        #expect(value == 4)
        #expect(loads.value == 2)
    }

    /// A cancel that lands after the work resumed the caller changes
    /// nothing: the result stands and the continuation is not resumed twice.
    @Test func aCancelAfterTheWorkFinishedKeepsTheResult() async throws {
        let waiter = QueueWaiter<Int>()
        let value = try await withCheckedThrowingContinuation { continuation in
            #expect(waiter.install(continuation))
            waiter.resume(with: .success(5))
            waiter.cancel()
        }
        #expect(value == 5)
        // The same race through queueWork, many times: each call either
        // returns its value or throws CancellationError, and never traps.
        let queue = DispatchQueue(label: "test.find.embedder.race")
        for round in 0..<200 {
            let task = Task { try await FindEmbedderLive.queueWork(on: queue, qos: .utility) { round } }
            if round.isMultiple(of: 2) { await Task.yield() }
            task.cancel()
            switch await task.result {
            case .success(let returned): #expect(returned == round)
            case .failure(let error): #expect(error is CancellationError)
            }
        }
    }
}
