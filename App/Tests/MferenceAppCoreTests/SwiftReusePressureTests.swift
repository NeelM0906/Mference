import Foundation
import Mference
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Synchronization
import Testing

/// Independent, scripted dispatch and kernel readings. No system probe.
private final class ReusePressureFixture: Sendable {
    private struct State {
        var kernel: Int32? = 1
        var dispatch = MemoryPressureLevel.normal
        var samples = 0
        var listening = false
        var outsideBody = false
    }
    private let state = Mutex(State())
    let journal = FakeEngineJournal()
    var samples: Int { state.withLock { $0.samples } }
    var clean: Bool { state.withLock { !$0.listening && !$0.outsideBody } }

    func set(_ kernel: Int32?, dispatch: MemoryPressureLevel = .normal) {
        state.withLock { s in s.kernel = kernel; s.dispatch = dispatch }
    }

    func service(gib: UInt64 = 32, script: FakeEngineScript = .init()) -> EngineService {
        let fake = FakeEngineBackend(engine: .llamaCpp, journal: journal, defaultScript: script)
        return EngineService(discover: { AppServices.fakeCatalog([.swiftQwen4, .gemma4_12b]) },
                             makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [fake], observer: observer)
        }, physicalMemory: gib << 30, swiftPressureSample: { [self] in
            state.withLock { s in
                s.samples += 1
                if !s.listening { s.outsideBody = true }
                return s.kernel
            }
        }, watchPressure: { [self] notify in
            let level = state.withLock { s in s.listening = true; return s.dispatch }
            notify(level)
            return { [self] in state.withLock { $0.listening = false } }
        })
    }

    func started(_ model: AppModel = .swiftQwen4) -> Int {
        journal.entries.filter { $0 == .generationStarted(model.modelID) }.count
    }
}

@Suite struct SwiftReusePressureTests {
    private func ask(_ service: EngineService, _ model: AppModel = .swiftQwen4) async throws {
        let result = try await collect(service.generate(model: model, turns: hello, options: GenerationOptions()))
        guard case .completed? = result.last else { Issue.record("Missing completion"); return }
    }

    @Test(arguments: [Int32(2), Int32(4)])
    func staleNormalDispatchStopsOnlyTheHotRequest(_ elevated: Int32) async throws {
        let probe = ReusePressureFixture()
        let service = probe.service()
        try await ask(service)
        #expect(probe.samples == 0)
        probe.set(elevated)
        var updates = 0
        do {
            for try await _ in service.generate(model: .swiftQwen4, turns: hello, options: GenerationOptions()) {
                updates += 1
            }
            Issue.record("A hot Swift request ignored fresh pressure")
        } catch let error as EngineServiceError {
            #expect(error == .pressureInterruption)
        }
        #expect(updates == 0)
        #expect(probe.started() == 1)
        #expect(service.status.residentModel == .swiftQwen4)
        #expect(probe.clean)
        probe.set(1)
        #expect(probe.started() == 1)
        try await ask(service)
        #expect(probe.started() == 2)
        #expect(probe.samples == 2)
        #expect(probe.journal.entries.filter { $0 == .loadFinished(AppModel.swiftQwen4.modelID) }.count == 1)
        #expect(probe.clean)
        await service.shutdown()
    }

    @Test @MainActor func recoveryRequiresAnExplicitRetryInChat() async throws {
        let probe = ReusePressureFixture()
        let service = probe.service()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let conversation = try store.createConversation(model: .swiftQwen4, isPrivate: true)
        let chat = ChatViewModel(service: service, store: store)
        chat.select(conversation.id)
        await ChatPipelineTests.ask(chat, "First question")
        try #require(probe.started() == 1)
        probe.set(2)
        chat.draft = "Second question"
        chat.send()
        chat.draft = "Keep this draft"
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        #expect(chat.canRetryAfterError)
        #expect(chat.messages.last?.content == "Second question")
        probe.set(1)
        #expect(probe.started() == 1)
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(probe.started() == 2)
        #expect(chat.errorMessage == nil)
        #expect(chat.draft == "Keep this draft")
        #expect(chat.messages.map(\.content) == ["First question", "Hello world", "Second question", "Hello world"])
        await service.shutdown()
    }

    @Test func unavailableOrUnknownSampleLeavesNormalReuseAlone() async throws {
        let probe = ReusePressureFixture()
        let service = probe.service()
        try await ask(service)
        probe.set(nil)
        try await ask(service)
        probe.set(99)
        try await ask(service)
        #expect(probe.started() == 3)
        probe.set(nil, dispatch: .warning)
        do {
            try await ask(service)
            Issue.record("Unknown kernel sample masked a warning")
        } catch let error as EngineServiceError {
            #expect(error == .pressureInterruption)
        }
        #expect(probe.started() == 3)
        #expect(probe.clean)
        await service.shutdown()
    }

    @Test func normalAtZeroGrowthRoomCanRepeatWithinTheSameWindow() async throws {
        let probe = ReusePressureFixture()
        let service = probe.service()
        try await ask(service)
        let snapshot = LiveMemorySnapshot(physical: 32 << 30, free: 0, inactive: 0,
            purgeable: 0, speculative: 0, gpuRecommendedMaxWorkingSet: 24 << 30,
            gpuCurrentAllocated: 24 << 30, pressure: .normal)
        #expect(snapshot.availableIncludingFileCache == 0)
        #expect(snapshot.gpuCurrentAllocated == snapshot.gpuRecommendedMaxWorkingSet)
        // Reuse consumes only the pressure signal, never a growth grant.
        probe.set(1, dispatch: snapshot.pressure)
        try await ask(service)
        #expect(probe.started() == 2)
        #expect(probe.samples == 1)
        #expect(probe.clean)
        await service.shutdown()
    }

    @Test func samplesAfterQueueHandoff() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        defer { gate.open() }
        let probe = ReusePressureFixture()
        let service = probe.service(script: .init(holdAfterEvents: 0, holdReached: reached, holdGate: gate))
        let first = Task { try await collect(service.generate(model: .swiftQwen4, turns: hello, options: .init())) }
        try await reached.wait()
        let second = Task { try await collect(service.generate(model: .swiftQwen4, turns: hello, options: .init())) }
        let queued = await waitForStatus(service) { $0.queuedRequests == 1 }
        #expect(queued?.isGenerating == true)
        #expect(probe.samples == 0)
        probe.set(2)
        gate.open()
        _ = try await first.value
        do {
            _ = try await second.value
            Issue.record("The waiter used an earlier pressure reading")
        } catch let error as EngineServiceError {
            #expect(error == .pressureInterruption)
        }
        #expect(probe.started() == 1)
        #expect(probe.clean)
        await service.shutdown()
    }

    @Test func resetOnSwapAndNoOtherTierOrModel() async throws {
        let probe = ReusePressureFixture()
        let service = probe.service()
        try await ask(service)
        probe.set(2)
        try await ask(service, .gemma4_12b)
        try await ask(service, .gemma4_12b)
        // Fake load and first prepare stand in for their own existing checks.
        try await ask(service)
        #expect(probe.samples == 0)
        await service.shutdown()
        let larger = probe.service(gib: 64)
        try await ask(larger)
        try await ask(larger)
        #expect(probe.samples == 0)
        await larger.shutdown()
    }
}
