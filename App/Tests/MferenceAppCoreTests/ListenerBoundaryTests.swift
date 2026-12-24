import Mference
@testable import MferenceAppCore
import MferenceEngine
import Synchronization
import Testing

/// Hold a detached snapshot like LiveMemoryBudget.deliverPressure does.
private final class ListenerBoundary: Sendable {
    typealias Callback = @Sendable (MemoryPressureLevel) -> Void
    private struct State {
        var callbacks: [Callback] = []
        var removed: [Int] = []
    }
    private let state = Mutex(State())
    var removed: [Int] { state.withLock { $0.removed } }

    func watch(_ callback: @escaping Callback) -> @Sendable () -> Void {
        let index = state.withLock { s in
            s.callbacks.append(callback)
            return s.callbacks.count - 1
        }
        callback(.normal)
        return { [self] in state.withLock { $0.removed.append(index) } }
    }

    func sample() -> Int32? {
        let callbacks = state.withLock { $0.callbacks }
        if callbacks.count == 2 {
            // The kernel read started normal, then the active listener fired.
            callbacks[1](.warning)
            callbacks[1](.critical)
            callbacks[1](.normal)
        } else if callbacks.count == 3 {
            // Old, already copied closures arrive while the retry is running.
            callbacks[0](.warning)
            callbacks[1](.critical)
        }
        return 1
    }
}

@Suite struct ListenerBoundaryTests {
    @Test func warningDuringHotSampleAndLateDeliveryDuringRetry() async throws {
        let boundary = ListenerBoundary()
        let journal = FakeEngineJournal()
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal, defaultScript: .init())
        let service = EngineService(discover: { AppServices.fakeCatalog([.swiftQwen4]) },
                                    makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: 32 << 30, swiftPressureSample: { boundary.sample() },
           watchPressure: { callback in boundary.watch(callback) })
        let id = AppModel.swiftQwen4.modelID
        func ask() -> GenerationStream {
            service.generate(model: .swiftQwen4, turns: hello, options: .init())
        }
        _ = try await collect(ask())
        var updates = 0
        do {
            for try await _ in ask() { updates += 1 }
            Issue.record("Missing interruption")
        } catch let error as EngineServiceError {
            #expect(error == .pressureInterruption)
        }
        #expect(updates == 0, "Cancelled before preparation, so there must be no prepared update")
        #expect(service.status.residentModel == .swiftQwen4)
        #expect(journal.entries.filter { $0 == .generationStarted(id) }.count == 1)
        let retry = try await collect(ask())
        guard case .completed? = retry.last else { Issue.record("Retry failed"); return }
        #expect(boundary.removed == [0, 1, 2])
        #expect(journal.entries.filter { $0 == .generationStarted(id) }.count == 2)
        #expect(journal.entries.filter { $0 == .loadStarted(id) }.count == 1)
        #expect(!journal.entries.contains(.unloaded(id)))
        await service.shutdown()
        #expect(journal.entries.filter { $0 == .unloaded(id) }.count == 1)
    }
}
