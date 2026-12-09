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
        _ = await withCheckedContinuation { done in
            DispatchQueue.global().async { done.resume(returning: entered.wait(timeout: .now() + 5)) }
        }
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
}
