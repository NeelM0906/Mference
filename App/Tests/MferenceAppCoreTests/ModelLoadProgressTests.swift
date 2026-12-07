import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

/// A clock the test moves by hand.
@MainActor final class TestClock {
    var now = Date(timeIntervalSince1970: 1_800_000_000)
    func advance(_ seconds: Double) { now = now.addingTimeInterval(seconds) }
}

/// Issue #9: a load shows the model, its size and a time estimate in the
/// chat, with "Use Quick instead"; a message sent meanwhile waits for it.
@MainActor
@Suite struct ModelLoadProgressTests {
    static let start = Date(timeIntervalSince1970: 1_800_000_000)

    @Test func theEstimateCountsDownAndNeverClaimsToBeDone() {
        let load = ModelLoadProgress(model: .qwen4, sizeBytes: 15_000_000_000, startedAt: Self.start,
                                     expectedSeconds: 45)
        #expect(load.fraction(at: Self.start) == 0)
        #expect(load.timeLeft(at: Self.start) == "about 45 s left")
        #expect(abs(load.fraction(at: Self.start + 22.5) - 0.5) < 0.001)
        #expect(load.timeLeft(at: Self.start + 30) == "about 15 s left")
        #expect(load.timeLeft(at: Self.start + 43) == "almost ready")
        #expect(load.fraction(at: Self.start + 90) < 1, "the bar fills only when the model is loaded")
        #expect(load.timeLeft(at: Self.start + 90) == "taking longer than usual")
        let slow = ModelLoadProgress(model: .deep, sizeBytes: 0, startedAt: Self.start, expectedSeconds: 130)
        #expect(slow.timeLeft(at: Self.start) == "about 2 min left")
    }

    @Test func anUnmeasuredModelIsEstimatedFromItsSize() {
        let quick = ModelLoadProgress.estimatedSeconds(sizeBytes: 2_900_000_000)
        let qwen4 = ModelLoadProgress.estimatedSeconds(sizeBytes: 15_000_000_000)
        #expect(quick > 0 && quick < qwen4)
        #expect(ModelLoadProgress.estimatedSeconds(sizeBytes: 0) > 0)
    }

    @Test func loadTimesAreMeasuredAndSaved() {
        let store = InMemorySettingsStore()
        let settings = AppSettings(store: store)
        #expect(settings.loadSeconds(for: .qwen4) == nil)
        settings.recordLoadSeconds(41.5, for: .qwen4)
        #expect(AppSettings(store: store).loadSeconds(for: .qwen4) == 41.5)
        settings.recordLoadSeconds(-1, for: .quick)
        #expect(settings.loadSeconds(for: .quick) == nil, "a nonsense reading is not kept")
    }

    @Test func theChatFollowsTheEnginesLoadAndRecordsHowLongItTook() async throws {
        let clock = TestClock()
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.recordLoadSeconds(40, for: .qwen4)
        let service = ScriptedEngineService(options: AppModel.engineModels.map {
            ModelOption(model: $0, availability: .ready, sizeBytes: $0 == .qwen4 ? 15_000_000_000 : 3_000_000_000)
        })
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 newChatDefaults: settings, loadTimes: settings)
        chat.now = { clock.now }
        chat.start()
        for _ in 0..<500 where chat.option(for: .qwen4)?.sizeBytes == 0 { await Task.yield() }
        chat.selectModel(.qwen4)
        #expect(chat.visibleLoad == nil)

        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .qwen4))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        let load = try #require(chat.visibleLoad)
        #expect(load.model == .qwen4)
        #expect(load.sizeBytes == 15_000_000_000)
        #expect(load.expectedSeconds == 40, "the last measured load on this Mac")
        #expect(chat.canUseQuickInstead)

        clock.advance(37)
        service.setStatus(EngineServiceStatus(phase: .ready, residentModel: .qwen4))
        for _ in 0..<500 where chat.visibleLoad != nil { await Task.yield() }
        #expect(chat.visibleLoad == nil)
        #expect(settings.loadSeconds(for: .qwen4) == 37)

        // Another chat's model loading is not this chat's card.
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .maple))
        for _ in 0..<50 { await Task.yield() }
        #expect(chat.visibleLoad == nil)
        chat.stopObserving()
    }

    @Test func quickLoadingOffersNoSwitch() async throws {
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .quick))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad?.model == .quick)
        #expect(!chat.canUseQuickInstead)
        chat.stopObserving()
    }

    /// The message waits for the load and is answered once it finishes;
    /// the card shows while it waits.
    @Test func aMessageSentDuringALoadWaitsForIt() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let engine = AppServices.fakeEngine(scripts: [AppModel.qwen4.modelID: FakeEngineScript(loadStarted: started,
                                                                                                loadGate: gate)])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .qwen4)?.availability != .ready { await Task.yield() }
        chat.selectModel(.qwen4)
        chat.draft = "Plan a week in Lisbon"
        chat.send()
        try await started.wait()
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad?.model == .qwen4)
        #expect(chat.isGenerating)
        #expect(chat.visibleStreaming?.content.isEmpty == true, "nothing is answered before the model is ready")

        gate.open()
        await chat.waitUntilIdle()
        #expect(chat.visibleLoad == nil)
        #expect(chat.messages.last?.content == "Hello world")
        #expect(chat.messages.last?.model == .qwen4)
        chat.stopObserving()
    }

    /// "Use Quick instead": the waiting message is answered by Quick, and the
    /// chat moves to Quick.
    @Test func useQuickInsteadAnswersWithQuick() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let journal = FakeEngineJournal()
        let engine = AppServices.fakeEngine(scripts: [AppModel.qwen4.modelID: FakeEngineScript(loadStarted: started,
                                                                                                loadGate: gate)],
                                            journal: journal)
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .qwen4)?.availability != .ready { await Task.yield() }
        chat.selectModel(.qwen4)
        chat.draft = "Plan a week in Lisbon"
        chat.send()
        try await started.wait()
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }

        chat.useQuickInstead()
        #expect(chat.model == .quick)
        // A load in progress cannot be interrupted; Quick answers once the
        // engine is free.
        gate.open()
        for _ in 0..<2_000 where chat.messages.last?.role != .assistant || chat.isGenerating { await Task.yield() }
        await chat.waitUntilIdle()
        let answers = chat.messages.filter { $0.role == .assistant }
        #expect(answers.count == 1)
        #expect(answers.first?.model == .quick)
        #expect(chat.selectedConversation?.model == .quick)
        #expect(chat.messages.filter { $0.role == .user }.map(\.content) == ["Plan a week in Lisbon"])
        chat.stopObserving()
    }
}

/// Board 7: every model in the picker says what it is for, in one line.
@Suite struct ModelPurposeTests {
    @Test(arguments: AppModel.allCases)
    func everyModelSaysWhatItIsFor(model: AppModel) {
        #expect(!model.purpose.isEmpty)
        #expect(model.purpose.count <= 90, "one line in the picker")
        #expect(!model.purpose.contains("Preview") || model == .maple)
    }

    @Test func purposesAreDistinct() {
        #expect(Set(AppModel.allCases.map(\.purpose)).count == AppModel.allCases.count)
    }

    @Test func theReviewedModelsSayWhatTheyAreGoodAt() {
        #expect(AppModel.quick.purpose.contains("Web"), "Quick needs Web for facts")
        #expect(AppModel.qwen4.purpose.contains("research"))
        #expect(AppModel.bonsai27b.purpose.contains("files"))
        #expect(AppModel.maple.purpose.contains("not for facts"))
    }

    /// Owner rule (2026-12-07): a line states what the review measured and
    /// never promises more, so no superlatives or rankings.
    @Test(arguments: AppModel.allCases)
    func noLinePromisesMoreThanWasMeasured(model: AppModel) {
        for word in ["best", "strongest", "most accurate", "always", "never wrong", "perfect"] {
            #expect(!model.purpose.lowercased().contains(word), "\(model): \(word)")
        }
    }
}

/// The UI harness shows a load without a model: a scripted engine with a
/// load time reports `.loading`, then `.ready`, before it answers.
@Suite struct ScriptedLoadDelayTests {
    @Test @MainActor func aSlowLoadShowsInTheChat() async throws {
        let service = ScriptedEngineService(loadDelays: [.qwen4: .milliseconds(300)])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .qwen4)?.availability != .ready { await Task.yield() }
        chat.selectModel(.qwen4)
        chat.draft = "Hello"
        chat.send()
        for _ in 0..<2_000 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad?.model == .qwen4)
        await chat.waitUntilIdle()
        #expect(chat.visibleLoad == nil)
        #expect(service.status.residentModel == .qwen4)
        #expect(chat.messages.last?.role == .assistant)
        chat.stopObserving()
    }

    @Test func theModelsFixtureDecodes() throws {
        let directory = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appending(path: "Fixtures/UIHarness/models-firstrun", directoryHint: .isDirectory)
        let fixture = try UIHarnessFixture.load(from: directory)
        #expect(fixture.settings.loadDelays()[.qwen4] == .seconds(30))
        #expect(fixture.settings.mail == .notSetUp)
        #expect(!fixture.settings.firstRunDone)
        let maple = try #require(fixture.settings.engineOptions().options.first { $0.model == .maple })
        guard case .notInstalled(let reason) = maple.availability else { Issue.record("\(maple)"); return }
        #expect(UnusableInstall.isUnusable(reason))
    }
}
