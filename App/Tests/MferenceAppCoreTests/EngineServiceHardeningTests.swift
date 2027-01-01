import Foundation
import Mference
import MferenceAppCore
import MferenceEngine
import Synchronization
import Testing

/// A sleeper the test releases: each call waits for the current latch.
final class TestSleeper: Sendable {
    private let state = Mutex<(latch: FakeEngineLatch, calls: Int)>((FakeEngineLatch(), 0))

    var calls: Int { state.withLock { $0.calls } }

    /// Ends every sleep running now; later sleeps wait for the next fire.
    func fire() {
        let latch = state.withLock { s -> FakeEngineLatch in
            defer { s.latch = FakeEngineLatch() }
            return s.latch
        }
        latch.open()
    }

    var sleep: IdleUnloadControl.Sleep {
        { [self] _ in
            let latch = state.withLock { s -> FakeEngineLatch in
                s.calls += 1
                return s.latch
            }
            try await latch.wait()
        }
    }
}

/// Mutable discovery for refresh tests.
final class TestDiscovery: Sendable {
    private let state: Mutex<(installed: [AppModel], runs: Int, hold: DispatchSemaphore?, started: DispatchSemaphore?)>

    init(_ installed: [AppModel]) { state = Mutex((installed, 0, nil, nil)) }

    var runs: Int { state.withLock { $0.runs } }
    func install(_ model: AppModel) { state.withLock { $0.installed.append(model) } }
    func remove(_ model: AppModel) { state.withLock { $0.installed.removeAll { $0 == model } } }

    /// The next run reads the installs, signals `started`, then blocks until
    /// `hold` is signalled before returning what it read.
    func holdNextRun(started: DispatchSemaphore, hold: DispatchSemaphore) {
        state.withLock { $0.hold = hold; $0.started = started }
    }

    func discover() -> EngineCatalog {
        let (installed, hold, started) = state.withLock { s -> ([AppModel], DispatchSemaphore?, DispatchSemaphore?) in
            s.runs += 1
            defer { s.hold = nil; s.started = nil }
            return (s.installed, s.hold, s.started)
        }
        started?.signal()
        hold?.wait()
        return AppServices.fakeCatalog(installed)
    }
}

struct Harness {
    let service: EngineService
    let journal: FakeEngineJournal
    let backend: FakeEngineBackend
    let counter: HostCounter

    init(installed: [AppModel] = AppModel.engineModels,
         scripts: [String: FakeEngineScript] = [:],
         discovery: TestDiscovery? = nil,
         idleUnload: IdleUnloadControl = IdleUnloadControl(delay: nil),
         maxQueuedRequests: Int? = nil,
         physicalMemory: UInt64 = 32 << 30) {
        let journal = FakeEngineJournal()
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal, scripts: scripts)
        let discovery = discovery ?? TestDiscovery(installed)
        let counter = HostCounter()
        self.service = EngineService(discover: { discovery.discover() }, makeHost: { catalog, observer in
            counter.increment()
            return EngineHost(catalog: catalog, backends: [backend],
                              idleUnloadAfter: EngineService.defaultIdleUnload,
                              maxQueuedRequests: maxQueuedRequests,
                              sleep: idleUnload.sleeper, observer: observer)
        }, physicalMemory: physicalMemory)
        self.journal = journal
        self.backend = backend
        self.counter = counter
    }
}

final class HostCounter: Sendable {
    private let value = Mutex(0)
    var count: Int { value.withLock { $0 } }
    func increment() { value.withLock { $0 += 1 } }
}

/// Waits (up to a few seconds) for a status matching `predicate` on a fresh
/// subscription; returns it, or nil on timeout.
func waitForStatus(_ service: EngineService,
                   _ predicate: @escaping @Sendable (EngineServiceStatus) -> Bool) async -> EngineServiceStatus? {
    await waitForStatus(in: service.statusUpdates(), predicate)
}

/// The same on a subscription the test already has.
func waitForStatus(in updates: AsyncStream<EngineServiceStatus>,
                   _ predicate: @escaping @Sendable (EngineServiceStatus) -> Bool) async -> EngineServiceStatus? {
    await withTaskGroup(of: EngineServiceStatus?.self) { group in
        group.addTask {
            for await status in updates where predicate(status) { return status }
            return nil
        }
        group.addTask {
            try? await Task.sleep(for: .seconds(5))
            return nil
        }
        let first = await group.next() ?? nil
        group.cancelAll()
        return first
    }
}

/// The status once a request waits its turn. The host tells subscribers of a
/// waiter just before it counts it and publishes nothing after, so one who
/// subscribes in between never hears of it. This reads the count itself, which
/// stays until the test lets the request ahead finish.
func statusOnceQueued(_ service: EngineService) async throws -> EngineServiceStatus {
    await waitUntil("a request to wait its turn") { service.status.queuedRequests == 1 }
    let status = service.status
    try #require(status.queuedRequests == 1)
    return status
}

func collect(_ stream: GenerationStream) async throws -> [GenerationUpdate] {
    var updates: [GenerationUpdate] = []
    for try await update in stream { updates.append(update) }
    return updates
}

let hello = [ChatTurn(role: .user, content: "hi")]

private extension EngineService {
    // Begin the switch on this actor up to its first suspension. The first
    // fake load still holds the old host, so replacement cannot commit yet.
    func startSwitchInTest() -> Task<Void, Error> {
        Task.immediate { try await self.load(.swiftQwen4) }
    }
}

@Suite struct EngineServiceHardeningTests {
    // MARK: Discovery

    @Test func discoveryWaitsForFirstUseAndRunsOnce() async {
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(discovery: discovery)
        #expect(discovery.runs == 0)
        #expect(harness.service.status == .empty)
        async let first = harness.service.models()
        async let second = harness.service.models()
        _ = await (first, second)
        #expect(discovery.runs == 1)
        #expect(harness.counter.count == 0, "listing models does not build a host")
    }

    // MARK: Status under swaps

    @Test func statusFollowsASwapReleasingFirst() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let harness = Harness(scripts: [AppModel.minicpm5_15b.modelID: FakeEngineScript(loadStarted: started,
                                                                                  loadGate: gate)])
        try await harness.service.load(.gemma4_12b)
        #expect(harness.service.status.residentModel == .gemma4_12b)
        let swap = Task { try await harness.service.load(.minicpm5_15b) }
        try await started.wait()
        let loading = await waitForStatus(harness.service) { $0.phase == .loading }
        #expect(loading?.targetModel == .minicpm5_15b)
        #expect(loading?.residentModel == nil)
        let rows = await harness.service.models()
        #expect(rows.first { $0.model == .gemma4_12b }?.availability == .ready)
        #expect(rows.first { $0.model == .minicpm5_15b }?.availability == .loading)
        gate.open()
        try await swap.value
        let ready = await waitForStatus(harness.service) { $0.phase == .ready }
        #expect(ready?.residentModel == .minicpm5_15b)
        // Never two models resident, and Gemma released before MiniCPM5 loaded.
        #expect(harness.journal.maxLiveModels == 1)
        let entries = harness.journal.entries
        let unloadGemma = entries.firstIndex(of: .unloaded(AppModel.gemma4_12b.modelID))
        let loadMiniCPM = entries.firstIndex(of: .loadStarted(AppModel.minicpm5_15b.modelID))
        #expect(unloadGemma != nil && loadMiniCPM != nil && unloadGemma! < loadMiniCPM!)
    }

    @Test func loadingIsVisibleAndNotCancellable() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let harness = Harness(scripts: [AppModel.swiftQwen4.modelID: FakeEngineScript(loadStarted: started, loadGate: gate)])
        let load = Task { try await harness.service.load(.swiftQwen4) }
        try await started.wait()
        let loading = await waitForStatus(harness.service) { $0.phase == .loading }
        #expect(loading?.targetModel == .swiftQwen4)
        #expect(await harness.service.models().first { $0.model == .swiftQwen4 }?.availability == .loading)
        // Cancelling the caller does not abandon the load.
        load.cancel()
        gate.open()
        _ = try? await load.value
        let ready = await waitForStatus(harness.service) { $0.phase == .ready }
        #expect(ready?.residentModel == .swiftQwen4)
    }

    // MARK: Idle unload

    @Test func idleUnloadUsesTheControlAndPublishesEmpty() async throws {
        let sleeper = TestSleeper()
        let control = IdleUnloadControl(delay: .seconds(600), sleep: sleeper.sleep)
        let harness = Harness(idleUnload: control)
        _ = try await collect(harness.service.generate(model: .gemma4_12b, turns: hello, options: GenerationOptions()))
        #expect(harness.service.status.residentModel == .gemma4_12b)
        // The timer is running; nothing unloads until it fires.
        while sleeper.calls == 0 { await Task.yield() }
        #expect(harness.journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)) == false)
        sleeper.fire()
        let empty = await waitForStatus(harness.service) { $0.phase == .empty }
        #expect(empty != nil)
        #expect(empty?.targetModel == nil)
        #expect(harness.journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)))
    }

    @Test func idleUnloadNeverKeepsTheModelUntilTheSettingChanges() async throws {
        let sleeper = TestSleeper()
        let control = IdleUnloadControl(delay: nil, sleep: sleeper.sleep)
        let harness = Harness(idleUnload: control)
        try await harness.service.load(.minicpm5_15b)
        // Firing the clock does nothing while the setting is "never".
        sleeper.fire()
        for _ in 0..<50 { await Task.yield() }
        #expect(sleeper.calls == 0)
        #expect(harness.service.status.residentModel == .minicpm5_15b)
        control.setDelay(.seconds(300))
        while sleeper.calls == 0 { await Task.yield() }
        sleeper.fire()
        #expect(await waitForStatus(harness.service) { $0.phase == .empty } != nil)
    }

    @Test func activityRestartsTheIdleTimer() async throws {
        let sleeper = TestSleeper()
        let control = IdleUnloadControl(delay: .seconds(600), sleep: sleeper.sleep)
        let harness = Harness(idleUnload: control)
        _ = try await collect(harness.service.generate(model: .gemma4_12b, turns: hello, options: GenerationOptions()))
        while sleeper.calls == 0 { await Task.yield() }
        // A second request cancels the first timer and starts a new one.
        _ = try await collect(harness.service.generate(model: .gemma4_12b, turns: hello, options: GenerationOptions()))
        while sleeper.calls < 2 { await Task.yield() }
        #expect(harness.service.status.residentModel == .gemma4_12b)
        #expect(harness.journal.entries.filter { $0 == .loadStarted(AppModel.gemma4_12b.modelID) }.count == 1)
    }

    // MARK: One generation at a time

    @Test func secondRequestQueuesAndRunsAfterTheFirst() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: gate)
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: held])
        defer { gate.open() }
        let first = Task { try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                                      options: GenerationOptions())) }
        try await reached.wait()
        let updates = harness.service.statusUpdates()
        let second = Task { try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                                       options: GenerationOptions())) }
        #expect(try await statusOnceQueued(harness.service).isGenerating)
        let told = await waitForStatus(in: updates) { $0.queuedRequests == 1 }
        #expect(told?.isGenerating == true, "a subscriber hears that a request waits")
        gate.open()
        let a = try await first.value
        let b = try await second.value
        #expect(a.last.map { if case .completed = $0 { true } else { false } } == true)
        #expect(b.last.map { if case .completed = $0 { true } else { false } } == true)
        #expect(harness.journal.maxConcurrentGenerations == 1)
        let idle = await waitForStatus(harness.service) { !$0.isGenerating && $0.queuedRequests == 0 }
        #expect(idle != nil)
    }

    @Test func fullQueueMapsToBusy() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let held = FakeEngineScript(holdAfterEvents: 0, holdReached: reached, holdGate: gate)
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: held], maxQueuedRequests: 0)
        let first = Task { try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                                      options: GenerationOptions())) }
        try await reached.wait()
        await #expect(throws: EngineServiceError.busy) {
            _ = try await collect(harness.service.generate(model: .gemma4_12b, turns: hello, options: GenerationOptions()))
        }
        gate.open()
        _ = try await first.value
    }

    // MARK: Cancellation

    @Test func cancelActiveGenerationStopsWithCancellationError() async throws {
        let reached = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: FakeEngineLatch())
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: held])
        let run = Task { try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                                    options: GenerationOptions())) }
        try await reached.wait()
        await harness.service.cancelActiveGeneration()
        await #expect(throws: CancellationError.self) { _ = try await run.value }
        #expect(harness.journal.entries.contains(.generationCancelled(AppModel.gemma4_12b.modelID)))
        // The model stays resident for the next message.
        #expect(harness.service.status.residentModel == .gemma4_12b)
    }

    @Test func cancellingTheConsumingTaskThrowsInsteadOfEndingQuietly() async throws {
        let reached = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: FakeEngineLatch())
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: held])
        let run = Task { try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                                    options: GenerationOptions())) }
        try await reached.wait()
        run.cancel()
        await #expect(throws: CancellationError.self) { _ = try await run.value }
    }

    // MARK: Refresh after a download

    @Test func refreshWhileEmptyPicksUpADownloadAtOnce() async throws {
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(discovery: discovery)
        try await harness.service.load(.gemma4_12b)
        try await harness.service.unload()
        guard case .notInstalled = await harness.service.models().first(where: { $0.model == .swiftQwen4 })?.availability
        else { Issue.record("Swift-Qwen4 should start missing"); return }
        discovery.install(.swiftQwen4)
        await harness.service.refreshCatalog()
        #expect(await harness.service.models().first { $0.model == .swiftQwen4 }?.availability == .ready)
        #expect(harness.counter.count == 2)
        try await harness.service.load(.swiftQwen4)
        #expect(harness.service.status.residentModel == .swiftQwen4)
    }

    @Test func refreshWhileLoadedSwapsHostsOnlyWhenNeeded() async throws {
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(discovery: discovery)
        try await harness.service.load(.gemma4_12b)
        discovery.install(.swiftQwen4)
        await harness.service.refreshCatalog()
        // The row shows at once; the loaded host is kept for now.
        #expect(await harness.service.models().first { $0.model == .swiftQwen4 }?.availability == .ready)
        #expect(await harness.service.models().first { $0.model == .gemma4_12b }?.availability == .loaded)
        #expect(harness.counter.count == 1)
        // Gemma is served by the old host without a reload.
        _ = try await collect(harness.service.generate(model: .gemma4_12b, turns: hello, options: GenerationOptions()))
        #expect(harness.journal.entries.filter { $0 == .loadStarted(AppModel.gemma4_12b.modelID) }.count == 1)
        // Swift-Qwen4 needs the new host: the old one releases Gemma first.
        let updates = try await collect(harness.service.generate(model: .swiftQwen4, turns: hello,
                                                                 options: GenerationOptions()))
        guard case .completed = updates.last else { Issue.record("Swift-Qwen4 did not complete"); return }
        #expect(harness.counter.count == 2)
        #expect(harness.journal.maxLiveModels == 1)
        #expect(harness.service.status.residentModel == .swiftQwen4)
        // Back to the old model: the new host swaps Swift-Qwen4 out for Gemma, and
        // no third host is built.
        let back = try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                              options: GenerationOptions()))
        guard case .completed = back.last else { Issue.record("Gemma did not complete"); return }
        #expect(harness.counter.count == 2)
        #expect(harness.service.status.residentModel == .gemma4_12b)
        // Never more than one model across the old and the new host.
        #expect(harness.journal.maxLiveModels == 1)
        #expect(harness.journal.liveModels == 1)
    }

    @Test func removedSwitchTargetDoesNotEvictAnotherModel() async throws {
        let discovery = TestDiscovery([.gemma4_12b, .swiftQwen4])
        let harness = Harness(discovery: discovery)
        try await harness.service.load(.gemma4_12b)
        discovery.remove(.swiftQwen4)
        await harness.service.refreshCatalog()
        await #expect(throws: EngineServiceError.unknownModel(AppModel.swiftQwen4.modelID)) {
            try await harness.service.load(.swiftQwen4)
        }
        #expect(harness.service.status.residentModel == .gemma4_12b)
        #expect(harness.counter.count == 1)
        #expect(harness.journal.liveModels == 1)
        #expect(!harness.journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)))
        await harness.service.shutdown()
    }

    @Test func cancelledSwitchCannotStartAHostReplacement() async throws {
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(discovery: discovery)
        try await harness.service.load(.gemma4_12b)
        discovery.install(.swiftQwen4)
        await harness.service.refreshCatalog()
        let attempt = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await harness.service.load(.swiftQwen4)
        }
        await #expect(throws: CancellationError.self) { try await attempt.value }
        #expect(harness.service.status.residentModel == .gemma4_12b)
        #expect(harness.counter.count == 1)
        #expect(harness.journal.liveModels == 1)
        await harness.service.shutdown()
    }

    @Test(arguments: [false, true])
    func pendingSwitchRechecksBeforeDroppingTheOldModel(_ removeTarget: Bool) async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let discovery = TestDiscovery([.gemma4_12b])
        let script = FakeEngineScript(loadStarted: started, loadGate: gate)
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: script], discovery: discovery)
        let first = Task { try await harness.service.load(.gemma4_12b) }
        try await started.wait()
        discovery.install(.swiftQwen4)
        await harness.service.refreshCatalog()
        let attempt = await harness.service.startSwitchInTest()
        if removeTarget {
            discovery.remove(.swiftQwen4)
            await harness.service.refreshCatalog()
        } else {
            attempt.cancel()
        }
        gate.open()
        try await first.value
        if removeTarget {
            await #expect(throws: EngineServiceError.unknownModel(AppModel.swiftQwen4.modelID)) {
                try await attempt.value
            }
        } else {
            await #expect(throws: CancellationError.self) { try await attempt.value }
        }
        #expect(harness.service.status.residentModel == .gemma4_12b)
        #expect(harness.counter.count == 1)
        #expect(harness.journal.liveModels == 1)
        #expect(!harness.journal.entries.contains(.loadStarted(AppModel.swiftQwen4.modelID)))
        if removeTarget {
            discovery.install(.swiftQwen4)
            await harness.service.refreshCatalog()
        }
        try await harness.service.load(.swiftQwen4)
        #expect(harness.service.status.residentModel == .swiftQwen4)
        #expect(harness.journal.maxLiveModels == 1)
        #expect(harness.counter.count == 2)
        await harness.service.shutdown()
        #expect(harness.journal.liveModels == 0)
    }

    // A request already handed to the old host can wait inside its FIFO
    // through a newer discovery. Exercise that route, not host replacement.
    @Test(arguments: [UInt64(16), 32], [false, true])
    func queuedSwitchRechecksTheTargetAtTheGate(_ gib: UInt64, _ removeTarget: Bool) async throws {
        let target: AppModel = gib == 16 ? .minicpm5_15b : .swiftQwen4
        let unrelated: AppModel = gib == 16 ? .swiftQwen4 : .minicpm5_15b
        let discovery = TestDiscovery([.gemma4_12b, target, unrelated])
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: gate)
        var scripts = [AppModel.gemma4_12b.modelID: held]
        if removeTarget {
            // This failure should never be reached once discovery rejects the file.
            scripts[target.modelID] = FakeEngineScript(loadError: LlamaBackendError.memoryUnavailable)
        }
        let harness = Harness(scripts: scripts, discovery: discovery, physicalMemory: gib << 30)
        defer { gate.open() }
        let current = Task {
            try await collect(harness.service.generate(model: .gemma4_12b, turns: hello, options: GenerationOptions()))
        }
        try await reached.wait()
        let next = Task {
            try await collect(harness.service.generate(model: target, turns: hello, options: GenerationOptions()))
        }
        #expect(try await statusOnceQueued(harness.service).residentModel == .gemma4_12b)
        discovery.remove(removeTarget ? target : unrelated)
        await harness.service.refreshCatalog()
        gate.open()
        _ = try await current.value
        if removeTarget {
            await #expect(throws: EngineServiceError.unknownModel(target.modelID)) { _ = try await next.value }
            #expect(harness.service.status.residentModel == .gemma4_12b)
            #expect(!harness.journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)))
            #expect(!harness.journal.entries.contains(.loadStarted(target.modelID)))
            #expect(harness.service.status.lastLoadFailure == nil)
            harness.backend.setScript(FakeEngineScript(), for: target.modelID)
            discovery.install(target)
            await harness.service.refreshCatalog()
            try await harness.service.load(target)
        } else {
            _ = try await next.value
        }
        #expect(harness.service.status.residentModel == target)
        #expect(harness.counter.count == 1)
        #expect(harness.journal.maxLiveModels == 1)
        #expect(harness.journal.liveModels == 1)
        await harness.service.shutdown()
        #expect(harness.journal.liveModels == 0)
    }

    @Test(arguments: [UInt64(16), 32])
    func aScriptedBackendDenialAfterReleaseNeverOverlapsOrRetriesAutomatically(_ gib: UInt64) async throws {
        let target: AppModel = gib == 16 ? .minicpm5_15b : .swiftQwen4
        let denial = LlamaBackendError.memoryUnavailable
        let harness = Harness(scripts: [target.modelID: FakeEngineScript(loadError: denial)], physicalMemory: gib << 30)
        try await harness.service.load(.gemma4_12b)
        await #expect(throws: EngineServiceError.loadFailed(denial.description)) {
            try await harness.service.load(target)
        }
        let entries = harness.journal.entries
        let released = try #require(entries.firstIndex(of: .unloaded(AppModel.gemma4_12b.modelID)))
        let started = try #require(entries.firstIndex(of: .loadStarted(target.modelID)))
        #expect(released < started)
        #expect(harness.journal.maxLiveModels == 1)
        #expect(harness.journal.liveModels == 0)
        #expect(harness.service.status.lastLoadFailureModel == target)
        #expect(harness.service.status.phase == .empty)
        try await harness.service.load(.gemma4_12b)
        #expect(harness.service.status.residentModel == .gemma4_12b)
        #expect(harness.service.status.lastLoadFailure == nil)
        await harness.service.shutdown()
    }

    @Test func replacementWaitsForARequestHoldingTheOldHost() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: gate)
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: held], discovery: discovery)
        // Gemma holds the old host mid-answer.
        let gemma = Task { try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                                      options: GenerationOptions())) }
        try await reached.wait()
        discovery.install(.swiftQwen4)
        await harness.service.refreshCatalog()
        // Swift-Qwen4 needs the new host; the replacement must wait for Gemma.
        let swiftQwen = Task { try await collect(harness.service.generate(model: .swiftQwen4, turns: hello,
                                                                     options: GenerationOptions())) }
        for _ in 0..<200 { await Task.yield() }
        #expect(harness.counter.count == 1, "no new host while Gemma still holds the old one")
        #expect(!harness.journal.entries.contains(.generationCancelled(AppModel.gemma4_12b.modelID)))
        gate.open()
        let firstResult = try await gemma.value
        let secondResult = try await swiftQwen.value
        guard case .completed = firstResult.last, case .completed = secondResult.last else {
            Issue.record("a request did not complete"); return
        }
        #expect(!harness.journal.entries.contains(.generationCancelled(AppModel.gemma4_12b.modelID)))
        #expect(harness.counter.count == 2)
        #expect(harness.journal.maxLiveModels == 1)
        #expect(harness.journal.maxConcurrentGenerations == 1)
    }

    @Test func shutdownIsNotBlockedByADrainingReplacement() async throws {
        let reached = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: FakeEngineLatch())
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: held], discovery: discovery)
        let gemma = Task { try await collect(harness.service.generate(model: .gemma4_12b, turns: hello,
                                                                      options: GenerationOptions())) }
        try await reached.wait()
        discovery.install(.swiftQwen4)
        await harness.service.refreshCatalog()
        let swiftQwen = Task { try await collect(harness.service.generate(model: .swiftQwen4, turns: hello,
                                                                     options: GenerationOptions())) }
        for _ in 0..<200 { await Task.yield() }
        // Gemma never resumes on its own; quitting must still finish.
        await harness.service.shutdown()
        await #expect(throws: CancellationError.self) { _ = try await gemma.value }
        await #expect(throws: (any Error).self) { _ = try await swiftQwen.value }
        #expect(harness.journal.liveModels == 0)
    }

    @Test func overlappingRefreshesKeepTheNewestCatalog() async throws {
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(discovery: discovery)
        _ = await harness.service.models()
        // The first refresh reads "Gemma only" and stalls.
        let started = DispatchSemaphore(value: 0)
        let hold = DispatchSemaphore(value: 0)
        discovery.holdNextRun(started: started, hold: hold)
        let first = Task { await harness.service.refreshCatalog() }
        await withCheckedContinuation { continuation in
            DispatchQueue.global().async { started.wait(); continuation.resume() }
        }
        // Swift-Qwen4 lands; a second refresh sees it and finishes first.
        discovery.install(.swiftQwen4)
        await harness.service.refreshCatalog()
        #expect(await harness.service.models().first { $0.model == .swiftQwen4 }?.availability == .ready)
        hold.signal()
        await first.value
        #expect(await harness.service.models().first { $0.model == .swiftQwen4 }?.availability == .ready)
    }

    @Test func catalogChangesBumpTheRevision() async throws {
        let discovery = TestDiscovery([.gemma4_12b])
        let harness = Harness(discovery: discovery)
        _ = await harness.service.models()
        let before = harness.service.status.catalogRevision
        await harness.service.refreshCatalog()
        #expect(harness.service.status.catalogRevision == before, "same catalog, same revision")
        discovery.install(.swiftQwen4)
        let bumped = Task { await waitForStatus(harness.service) { $0.catalogRevision > before } }
        await harness.service.refreshCatalog()
        #expect(await bumped.value != nil)
    }

    @Test func swiftQwenCannotRunOnSixteenGigabytes() async throws {
        let harness = Harness(physicalMemory: 16 << 30)
        guard case .notInstalled(let reason)? = await harness.service.models()
            .first(where: { $0.model == .swiftQwen4 })?.availability else {
            Issue.record("Swift-Qwen4 must not be offered on 16 GB"); return
        }
        #expect(reason.contains("32 GB"))
        await #expect(throws: EngineServiceError.self) { try await harness.service.load(.swiftQwen4) }
        await #expect(throws: EngineServiceError.self) {
            _ = try await collect(harness.service.generate(model: .swiftQwen4, turns: hello, options: GenerationOptions()))
        }
        #expect(!harness.journal.entries.contains(.loadStarted(AppModel.swiftQwen4.modelID)))
        // Gemma still runs.
        try await harness.service.load(.gemma4_12b)
    }

    @Test func historicalModelIDsCannotReserveTheHost() async {
        let oldModels = AppModel.allCases.filter { !$0.isCurrent }
        let harness = Harness(installed: oldModels, physicalMemory: 64 << 30)
        for model in oldModels {
            let error = EngineServiceError.unknownModel(model.modelID)
            await #expect(throws: error) { try await harness.service.load(model) }
            await #expect(throws: error) {
                _ = try await collect(harness.service.generate(model: model, turns: hello, options: GenerationOptions()))
            }
        }
        #expect(harness.counter.count == 0)
        #expect(harness.journal.entries.isEmpty)
        await harness.service.shutdown()
    }

    // MARK: Errors

    struct BackendBoom: Error, CustomStringConvertible {
        var description: String { "out of memory" }
    }

    @Test func backendLoadFailureMapsToLoadFailed() async {
        let harness = Harness(scripts: [AppModel.minicpm5_15b.modelID: FakeEngineScript(loadError: BackendBoom())])
        await #expect(throws: EngineServiceError.loadFailed("out of memory")) {
            try await harness.service.load(.minicpm5_15b)
        }
        #expect(harness.service.status.lastLoadFailure == "out of memory")
        #expect(harness.service.status.lastLoadFailureModel == .minicpm5_15b)
        #expect(harness.service.status.phase == .empty)
        await #expect(throws: EngineServiceError.loadFailed("out of memory")) {
            _ = try await collect(harness.service.generate(model: .minicpm5_15b, turns: hello, options: GenerationOptions()))
        }
    }

    @Test func contextOverflowMapsToRequestTooLarge() async {
        let tiny = FakeEngineScript(traits: EngineModelTraits(chatDialect: .chatml, maxContext: 3))
        let harness = Harness(scripts: [AppModel.gemma4_12b.modelID: tiny])
        let long = [ChatTurn(role: .user, content: "one two three four five")]
        await #expect(throws: EngineServiceError.requestTooLarge("prompt exceeds the configured context")) {
            _ = try await collect(harness.service.generate(model: .gemma4_12b, turns: long, options: GenerationOptions()))
        }
    }

    @Test func missingModelMapsToNotInstalledOrUnknown() async {
        let harness = Harness(installed: [.gemma4_12b])
        await #expect(throws: EngineServiceError.unknownModel(AppModel.swiftQwen4.modelID)) {
            try await harness.service.load(.swiftQwen4)
        }
    }

    @Test func errorMessagesAreSentences() {
        let all: [EngineServiceError] = [
            .unknownModel("x"), .notInstalled(model: "Swift-Qwen4", reason: "r"), .engineUnavailable,
            .requestTooLarge("m"), .busy, .shuttingDown, .modelUnloaded, .loadFailed("m"),
            .invalidRequest("m"), .generationFailed("m"),
        ]
        for error in all {
            #expect(!error.userMessage.isEmpty)
            #expect(error.userMessage.first?.isUppercase == true)
        }
    }

    // MARK: Shutdown

    @Test func shutdownReleasesAndRefusesWork() async throws {
        let harness = Harness()
        try await harness.service.load(.gemma4_12b)
        await harness.service.shutdown()
        #expect(harness.journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)))
        #expect(harness.service.status.phase == .empty)
        await #expect(throws: EngineServiceError.shuttingDown) { try await harness.service.load(.gemma4_12b) }
        // A subscription after shutdown yields the final status and ends.
        var count = 0
        for await _ in harness.service.statusUpdates() { count += 1 }
        #expect(count == 1)
    }
}
