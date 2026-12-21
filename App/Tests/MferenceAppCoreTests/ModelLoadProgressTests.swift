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
/// chat, with "Use Gemma instead"; a message sent meanwhile waits for it.
@MainActor
@Suite struct ModelLoadProgressTests {
    static let start = Date(timeIntervalSince1970: 1_800_000_000)

    @Test func theEstimateCountsDownAndNeverClaimsToBeDone() {
        let load = ModelLoadProgress(model: .swiftQwen4, sizeBytes: 15_000_000_000, startedAt: Self.start,
                                     expectedSeconds: 45, isMeasured: true)
        #expect(load.fraction(at: Self.start) == 0)
        #expect(load.timeLeft(at: Self.start) == "about 45 s left")
        #expect(abs(load.fraction(at: Self.start + 22.5) - 0.5) < 0.001)
        #expect(load.timeLeft(at: Self.start + 30) == "about 15 s left")
        #expect(load.timeLeft(at: Self.start + 43) == "almost ready")
        #expect(load.fraction(at: Self.start + 90) < 1, "the bar fills only when the model is loaded")
        #expect(load.timeLeft(at: Self.start + 90) == "taking longer than usual")
        let slow = ModelLoadProgress(model: .minicpm5_15b, sizeBytes: 0, startedAt: Self.start, expectedSeconds: 130,
                                     isMeasured: true)
        #expect(slow.timeLeft(at: Self.start) == "about 2 min left")
    }

    @Test func anUnmeasuredModelIsEstimatedFromItsSize() {
        let quick = ModelLoadProgress.estimatedSeconds(sizeBytes: 2_900_000_000)
        let qwen4 = ModelLoadProgress.estimatedSeconds(sizeBytes: 15_000_000_000)
        #expect(quick > 0 && quick < qwen4)
        #expect(ModelLoadProgress.estimatedSeconds(sizeBytes: 0) > 0)
    }

    /// Model check 2026-12-08: a first-ever Qwen 4 load said "about 90 s
    /// left" from its size and took 21.6 s. A model never loaded on this Mac
    /// gives no figure; the size only moves the bar.
    @Test func aFirstLoadGivesNoTimeFigure() async throws {
        let first = ModelLoadProgress(model: .swiftQwen4, sizeBytes: 15_000_000_000, startedAt: Self.start,
                                      expectedSeconds: 90, isMeasured: false)
        #expect(first.timeLeft(at: Self.start) == "no time estimate yet")
        #expect(first.timeLeft(at: Self.start + 200) == "no time estimate yet", "never late against a guess")
        #expect(first.fraction(at: Self.start + 45) > 0)

        let settings = AppSettings(store: InMemorySettingsStore())
        let service = ScriptedEngineService(options: AppModel.engineModels.map {
            ModelOption(model: $0, availability: .ready, sizeBytes: 15_000_000_000)
        })
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 newChatDefaults: settings, loadTimes: settings)
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.sizeBytes != 15_000_000_000 { await Task.yield() }
        chat.selectModel(.swiftQwen4)
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .swiftQwen4))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        let load = try #require(chat.visibleLoad)
        #expect(!load.isMeasured)
        #expect(load.timeLeft(at: load.startedAt) == "no time estimate yet")
        service.setStatus(EngineServiceStatus(phase: .ready, residentModel: .swiftQwen4))
        for _ in 0..<500 where chat.visibleLoad != nil { await Task.yield() }

        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .swiftQwen4))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        let second = try #require(chat.visibleLoad)
        #expect(second.isMeasured, "the second load has the first one's time")
        service.setStatus(EngineServiceStatus(phase: .ready, residentModel: .swiftQwen4))
        chat.stopObserving()
    }

    @Test func loadTimesAreMeasuredAndSaved() {
        let store = InMemorySettingsStore()
        let settings = AppSettings(store: store)
        #expect(settings.loadSeconds(for: .swiftQwen4) == nil)
        settings.recordLoadSeconds(41.5, for: .swiftQwen4)
        #expect(AppSettings(store: store).loadSeconds(for: .swiftQwen4) == 41.5)
        settings.recordLoadSeconds(-1, for: .gemma4_12b)
        #expect(settings.loadSeconds(for: .gemma4_12b) == nil, "a nonsense reading is not kept")
    }

    @Test func theChatFollowsTheEnginesLoadAndRecordsHowLongItTook() async throws {
        let clock = TestClock()
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.recordLoadSeconds(40, for: .swiftQwen4)
        let service = ScriptedEngineService(options: AppModel.engineModels.map {
            ModelOption(model: $0, availability: .ready, sizeBytes: $0 == .swiftQwen4 ? 15_000_000_000 : 3_000_000_000)
        })
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 newChatDefaults: settings, loadTimes: settings)
        chat.now = { clock.now }
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.sizeBytes != 15_000_000_000 { await Task.yield() }
        #expect(chat.option(for: .swiftQwen4)?.sizeBytes == 15_000_000_000)
        chat.selectModel(.swiftQwen4)
        #expect(chat.visibleLoad == nil)

        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .swiftQwen4))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        let load = try #require(chat.visibleLoad)
        #expect(load.model == .swiftQwen4)
        #expect(load.sizeBytes == 15_000_000_000)
        #expect(load.expectedSeconds == 40, "the last measured load on this Mac")
        #expect(chat.canUseGemmaInstead)

        clock.advance(37)
        service.setStatus(EngineServiceStatus(phase: .ready, residentModel: .swiftQwen4))
        for _ in 0..<500 where chat.visibleLoad != nil { await Task.yield() }
        #expect(chat.visibleLoad == nil)
        #expect(settings.loadSeconds(for: .swiftQwen4) == 37)

        // Another chat's model loading is not this chat's card.
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .maple))
        for _ in 0..<500 where chat.loadProgress?.model != .maple { await Task.yield() }
        #expect(chat.loadProgress?.model == .maple, "the status was seen")
        #expect(chat.visibleLoad == nil)
        #expect(!chat.isWaitingForLoad)
        chat.stopObserving()
    }

    @Test func quickLoadingOffersNoSwitch() async throws {
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .gemma4_12b))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad?.model == .gemma4_12b)
        #expect(!chat.canUseGemmaInstead)
        chat.stopObserving()
    }

    /// The message waits for the load and is answered once it finishes;
    /// the card shows while it waits.
    @Test func aMessageSentDuringALoadWaitsForIt() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let engine = AppServices.fakeEngine(scripts: [AppModel.swiftQwen4.modelID: FakeEngineScript(loadStarted: started,
                                                                                                loadGate: gate)])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.availability != .ready { await Task.yield() }
        chat.selectModel(.swiftQwen4)
        chat.draft = "Plan a week in Lisbon"
        chat.send()
        try await started.wait()
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad?.model == .swiftQwen4)
        #expect(chat.isGenerating)
        #expect(chat.visibleStreaming?.content.isEmpty == true, "nothing is answered before the model is ready")

        #expect(chat.isWaitingForLoad)
        gate.open()
        await chat.waitUntilIdle()
        for _ in 0..<2_000 where chat.visibleLoad != nil { await Task.yield() }
        #expect(chat.visibleLoad == nil)
        #expect(!chat.isWaitingForLoad)
        #expect(chat.messages.last?.content == "Hello world")
        #expect(chat.messages.last?.model == .swiftQwen4)
        chat.stopObserving()
    }

    /// "Use Gemma instead": the waiting message is answered by Gemma, and the
    /// chat moves to Gemma.
    @Test func useGemmaInsteadAnswersWithGemma() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let journal = FakeEngineJournal()
        let engine = AppServices.fakeEngine(scripts: [AppModel.swiftQwen4.modelID: FakeEngineScript(loadStarted: started,
                                                                                                loadGate: gate)],
                                            journal: journal)
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.availability != .ready { await Task.yield() }
        chat.selectModel(.swiftQwen4)
        chat.draft = "Plan a week in Lisbon"
        chat.send()
        try await started.wait()
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }

        chat.useGemmaInstead()
        #expect(chat.model == .gemma4_12b)
        // A load in progress cannot be interrupted; Gemma answers once the
        // engine is free.
        gate.open()
        for _ in 0..<2_000 where chat.messages.last?.role != .assistant || chat.isGenerating { await Task.yield() }
        await chat.waitUntilIdle()
        let answers = chat.messages.filter { $0.role == .assistant }
        #expect(answers.count == 1)
        #expect(answers.first?.model == .gemma4_12b)
        #expect(chat.selectedConversation?.model == .gemma4_12b)
        #expect(chat.messages.filter { $0.role == .user }.map(\.content) == ["Plan a week in Lisbon"])
        chat.stopObserving()
    }

    /// Review R1-1: "Use Gemma instead" answers only the chat it was asked
    /// in, even when the person moves to another chat before Gemma starts.
    @Test func useGemmaInsteadNeverAnswersAnotherChat() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let journal = FakeEngineJournal()
        let engine = AppServices.fakeEngine(scripts: [AppModel.swiftQwen4.modelID: FakeEngineScript(loadStarted: started,
                                                                                                loadGate: gate)],
                                            journal: journal)
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.availability != .ready { await Task.yield() }
        chat.draft = "First chat"
        chat.send()
        await chat.waitUntilIdle()
        let first = try #require(chat.selectedID)
        let firstMessages = chat.messages.map(\.id)
        #expect(firstMessages.count == 2)

        chat.newChat()
        chat.selectModel(.swiftQwen4)
        chat.draft = "Second chat"
        chat.send()
        try await started.wait()
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        try #require(chat.canUseGemmaInstead)
        chat.useGemmaInstead()
        chat.select(first)
        gate.open()
        await chat.waitUntilIdle()
        for _ in 0..<500 { await Task.yield() }
        await chat.waitUntilIdle()
        #expect(chat.selectedID == first)
        #expect(chat.messages.map(\.id) == firstMessages, "the other chat's answer is left alone")
        chat.stopObserving()
    }
}

extension ModelLoadProgressTests {
    /// Review R4-2: an answer on Gemma waiting behind another model's load
    /// (after "Use Gemma instead") keeps that load's card, which says Gemma
    /// is waiting and offers no second switch.
    @Test func quickWaitingBehindALoadKeepsTheCard() async throws {
        let service = ScriptedEngineService(fallback: .init(content: "Hi there", delay: .milliseconds(300)))
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.availability != .ready { await Task.yield() }
        #expect(chat.model == .gemma4_12b)
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: .swiftQwen4))
        for _ in 0..<500 where chat.loadProgress == nil { await Task.yield() }
        #expect(chat.visibleLoad == nil, "nothing waits yet: another model's load is not this chat's")
        chat.draft = "Hello"
        chat.send()
        try #require(chat.isGenerating)
        #expect(chat.visibleLoad?.model == .swiftQwen4, "the load that holds the answer up")
        #expect(chat.modelWaitingBehindLoad == .gemma4_12b)
        #expect(!chat.canUseGemmaInstead)
        await chat.waitUntilIdle()
        #expect(chat.modelWaitingBehindLoad == nil)
        chat.stopObserving()
    }

    /// Review R2-1: the Gemma answer waiting behind a load is dropped when
    /// the chat stops (quit, or the view goes away); it never reaches an
    /// engine that is shutting down.
    @Test func useGemmaInsteadStopsWithTheChat() async throws {
        let started = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let engine = AppServices.fakeEngine(scripts: [AppModel.swiftQwen4.modelID: FakeEngineScript(loadStarted: started,
                                                                                                loadGate: gate)])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.availability != .ready { await Task.yield() }
        chat.selectModel(.swiftQwen4)
        chat.draft = "Hello"
        chat.send()
        try await started.wait()
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        try #require(chat.canUseGemmaInstead)
        chat.useGemmaInstead()
        chat.stopObserving()
        gate.open()
        await chat.waitUntilIdle()
        for _ in 0..<500 { await Task.yield() }
        await chat.waitUntilIdle()
        #expect(chat.messages.filter { $0.role == .assistant }.isEmpty, "no Gemma answer after the chat stopped")
        #expect(!chat.isGenerating)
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
        #expect(AppModel.gemma4_12b.purpose.contains("Web"), "Gemma needs Web for facts")
        #expect(AppModel.swiftQwen4.purpose.contains("research"))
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
        let service = ScriptedEngineService(loadDelays: [.swiftQwen4: .milliseconds(300)])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        for _ in 0..<500 where chat.option(for: .swiftQwen4)?.availability != .ready { await Task.yield() }
        chat.selectModel(.swiftQwen4)
        chat.draft = "Hello"
        chat.send()
        for _ in 0..<2_000 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad?.model == .swiftQwen4)
        await chat.waitUntilIdle()
        for _ in 0..<2_000 where chat.visibleLoad != nil { await Task.yield() }
        #expect(chat.visibleLoad == nil)
        #expect(service.status.residentModel == .swiftQwen4)
        #expect(chat.messages.last?.role == .assistant)
        chat.stopObserving()
    }

    /// Review R1-2: a load whose request is cancelled still finishes, like
    /// the real engine's, so the model can be used again afterwards.
    @Test func aCancelledSlowLoadStillFinishes() async throws {
        let service = ScriptedEngineService(loadDelays: [.swiftQwen4: .milliseconds(200)])
        let turns = [ChatTurn(role: .user, content: "hi")]
        let request = Task {
            for try await _ in service.generate(model: .swiftQwen4, turns: turns, options: GenerationOptions()) {}
        }
        for _ in 0..<150 where service.status.phase != .loading { try await Task.sleep(for: .milliseconds(10)) }
        #expect(service.status.phase == .loading)
        request.cancel()
        _ = await request.result
        for _ in 0..<150 where service.status.residentModel != .swiftQwen4 { try await Task.sleep(for: .milliseconds(20)) }
        try #require(service.status.residentModel == .swiftQwen4, "the load finished after the cancel")
        #expect(service.status.phase == .ready)

        let again = Task {
            var updates = 0
            for try await _ in service.generate(model: .swiftQwen4, turns: turns, options: GenerationOptions()) { updates += 1 }
            return updates
        }
        let timeout = Task { try await Task.sleep(for: .seconds(5)); again.cancel() }
        let updates = try await again.value
        timeout.cancel()
        #expect(updates > 0, "the next request is answered")
    }

    /// Codex review on PR 298: a load of another model waits for the one
    /// running, like the real engine's, and the earlier load's end never
    /// overwrites the later model's ready status.
    @Test func aLoadOfAnotherModelWaitsBehindTheRunningOne() async throws {
        let service = ScriptedEngineService(loadDelays: [.swiftQwen4: .milliseconds(400)])
        let slow = Task { try await service.load(.swiftQwen4) }
        for _ in 0..<150 where service.status.phase != .loading { try await Task.sleep(for: .milliseconds(10)) }
        try #require(service.status.phase == .loading && service.status.targetModel == .swiftQwen4)

        let clock = ContinuousClock()
        let started = clock.now
        try await service.load(.gemma4_12b)
        let waited = clock.now - started
        #expect(waited >= .milliseconds(200), "Gemma waited behind Qwen 4 (\(waited))")
        try await slow.value

        try await Task.sleep(for: .milliseconds(600))
        #expect(service.status.phase == .ready)
        #expect(service.status.residentModel == .gemma4_12b, "Qwen 4's load did not overwrite Gemma")
    }

    /// A load that was overtaken (here by an unload and a new load of the
    /// same model) does not end the newer one early.
    @Test func aStaleLoadDoesNotEndANewerOne() async throws {
        let service = ScriptedEngineService(loadDelays: [.swiftQwen4: .seconds(1)])
        let first = Task { try await service.load(.swiftQwen4) }
        for _ in 0..<150 where service.status.phase != .loading { try await Task.sleep(for: .milliseconds(10)) }
        try #require(service.status.phase == .loading)
        try await service.unload()
        _ = await first.result
        try await Task.sleep(for: .milliseconds(500))

        let second = Task { try await service.load(.swiftQwen4) }
        try await Task.sleep(for: .milliseconds(700))
        #expect(service.status.phase == .loading, "the first load's end left the second one loading")
        try await second.value
        #expect(service.status.residentModel == .swiftQwen4)
    }

    @Test func theModelsFixtureDecodes() throws {
        let directory = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appending(path: "Fixtures/UIHarness/models-firstrun", directoryHint: .isDirectory)
        let fixture = try UIHarnessFixture.load(from: directory)
        #expect(fixture.settings.loadDelays()[.swiftQwen4] == .seconds(30))
        #expect(fixture.settings.mail == .notSetUp)
        #expect(!fixture.settings.firstRunDone)
        let mini = try #require(fixture.settings.engineOptions().options.first { $0.model == .minicpm5_15b })
        guard case .notInstalled(let reason) = mini.availability else { Issue.record("\(mini)"); return }
        #expect(UnusableInstall.isUnusable(reason))
    }
}
