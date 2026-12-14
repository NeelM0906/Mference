import Foundation
import Synchronization
import Mference
@testable import MferenceAppCore
import MferenceEngine
import Testing

@Suite struct EngineServiceTests {
    static func service(scripts: [String: FakeEngineScript] = [:],
                        installed: [AppModel] = AppModel.allCases,
                        idleUnloadAfter: Duration? = nil) -> (EngineService, FakeEngineJournal) {
        let journal = FakeEngineJournal()
        let native = FakeEngineBackend(engine: .mference, journal: journal, scripts: scripts)
        let llama = FakeEngineBackend(engine: .llamaCpp, journal: journal, scripts: scripts)
        let catalog = EngineCatalog(models: installed.map { model in
            FakeEngineBackend.descriptor(id: model.modelID,
                                         engine: model.engineLabel == "llama.cpp" ? .llamaCpp : .mference,
                                         product: EngineProductSlot(modelID: model.modelID))
        })
        let service = EngineService(discover: { catalog }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [native, llama], idleUnloadAfter: idleUnloadAfter,
                       observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        return (service, journal)
    }

    /// Engine ask E2: the engine's cached prompt tokens, thinking tokens and
    /// draft counts reach the app's summary; what it leaves out stays nil.
    @Test func summaryCarriesTheEnginesUsageAndTimings() {
        let summary = EngineService.summary(EngineCompletion(
            content: "Hi.", finishReason: .stop,
            usage: EngineUsage(promptTokens: 900, completionTokens: 40, cachedPromptTokens: 850, reasoningTokens: 12),
            timings: EngineTimings(prefillSeconds: 0.1, decodeSeconds: 0.8,
                                   draftTokensProposed: 30, draftTokensAccepted: 21)))
        #expect(summary.finish == .stop)
        #expect(summary.promptTokens == 900)
        #expect(summary.completionTokens == 40)
        #expect(summary.cachedPromptTokens == 850)
        #expect(summary.reasoningTokens == 12)
        #expect(summary.prefillSeconds == 0.1)
        #expect(summary.decodeSeconds == 0.8)
        #expect(summary.draftTokensProposed == 30)
        #expect(summary.draftTokensAccepted == 21)

        let bare = EngineService.summary(EngineCompletion(
            content: "", finishReason: .length, usage: EngineUsage(promptTokens: 1, completionTokens: 1)))
        #expect(bare.cachedPromptTokens == nil)
        #expect(bare.draftTokensProposed == nil)
    }

    @Test func appModelsMatchEngineProductSlots() {
        // Apple's on-device model is chat-only and never an engine slot.
        #expect(EngineProductSlot(modelID: AppModel.apple.modelID) == nil)
        for model in AppModel.engineModels {
            let slot = EngineProductSlot(modelID: model.modelID)
            #expect(slot != nil, "\(model) has no engine product slot")
            let expected: EngineKind = model.engineLabel == "llama.cpp" ? .llamaCpp : .mference
            #expect(slot?.engine == expected)
        }
        // Every engine slot has an app model, except Qwen 3.6: Qwen 4 replaced
        // it in the app, and only the engine and `MferenceServer --library`
        // still serve it.
        let engineOnly: Set<EngineProductSlot> = [.qwen36]
        let offered = Set(AppModel.engineModels.compactMap { EngineProductSlot(modelID: $0.modelID) })
        #expect(offered == Set(EngineProductSlot.allCases).subtracting(engineOnly))
        #expect(AppModel.engineModels.count == offered.count)
    }

    /// The two MiniCPM5 sizes are separate models the picker tells apart.
    @Test func bothMiniCPM5SizesAreOfferedApart() {
        #expect(EngineProductSlot(modelID: AppModel.minicpm5_1b.modelID) == .minicpm5_1b)
        #expect(EngineProductSlot(modelID: AppModel.minicpm5.modelID) == .minicpm5)
        #expect(AppModel.minicpm5_1b.group == .alsoOnThisMac)
        #expect(AppModel.minicpm5_1b.engineLabel == "Mference")
        #expect(AppModel.minicpm5_1b.supportsThinking == AppModel.minicpm5.supportsThinking)
        #expect(AppModel.minicpm5_1b.shortName != AppModel.minicpm5.shortName)
        #expect(AppModel.minicpm5_1b.detail != AppModel.minicpm5.detail)
    }

    @Test func pickerRowsShowInstalledAndMissingModels() async {
        let (service, _) = Self.service(installed: [.quick, .maple])
        let rows = await service.models()
        #expect(rows.map(\.model) == AppModel.engineModels)
        #expect(rows.first { $0.model == .quick }?.availability == .ready)
        if case .notInstalled = rows.first(where: { $0.model == .deep })?.availability {} else {
            Issue.record("Deep should be not installed")
        }
    }

    @Test func answerReserveIsCheckedAfterPreparationBeforeAnyGeneration() async throws {
        let (service, journal) = Self.service()
        var options = GenerationOptions()
        options.reservedAnswerTokens = 4_096
        var prepared = false
        do {
            for try await event in service.generate(model: .quick, turns: [.init(role: .user, content: String(repeating: "x ", count: 3_500))],
                                                     options: options) {
                if case .prepared = event { prepared = true }
            }
            Issue.record("An oversized request was submitted.")
        } catch EngineServiceError.requestTooLarge {
            #expect(prepared)
            #expect(journal.maxConcurrentGenerations == 0)
        }
    }

    @Test func streamsContentReasoningAndCompletion() async throws {
        let script = FakeEngineScript(events: [.reasoning("think"), .content("Hello"), .content(" world")])
        let (service, _) = Self.service(scripts: [AppModel.quick.modelID: script])
        var updates: [GenerationUpdate] = []
        for try await update in service.generate(model: .quick, turns: [ChatTurn(role: .user, content: "hi")],
                                                 options: GenerationOptions()) {
            updates.append(update)
        }
        guard case .prepared = updates.first else { Issue.record("first update is not prepared"); return }
        #expect(updates.contains(.reasoning("think")))
        #expect(updates.contains(.content("Hello")))
        guard case .completed(let summary) = updates.last else { Issue.record("no completion"); return }
        #expect(summary.content == "Hello world")
        #expect(service.status.residentModel == .quick)
        #expect(service.status.phase == .ready)
    }

    @Test func loadReportsLoadedAndSwapReleasesFirst() async throws {
        let (service, journal) = Self.service()
        try await service.load(.quick)
        #expect(await service.models().first { $0.model == .quick }?.availability == .loaded)
        try await service.load(.maple)
        #expect(service.status.residentModel == .maple)
        #expect(journal.maxLiveModels == 1)
    }

    @Test func unknownModelMapsToUserMessage() async {
        let (service, _) = Self.service(installed: [.quick])
        await #expect(throws: EngineServiceError.self) {
            try await service.load(.deep)
        }
    }

    @Test func toolJSONRoundTripsThroughTheEngine() {
        let value: ToolJSON = .object(["q": .string("desk"), "n": .integer(3), "x": .number(1.5),
                                       "ok": .bool(true), "list": .array([.null])])
        #expect(EngineService.appJSON(EngineService.engineJSON(value)) == value)
        #expect(EngineService.appJSON(.unsignedInteger(7)) == .integer(7))
    }

    @Test func historyKeepsReasoningAndToolCalls() {
        let call = ToolCall(id: "c1", name: "web_search", arguments: .object(["query": .string("desk")]),
                            argumentsJSON: #"{"query":"desk"}"#)
        let message = EngineService.message(ChatTurn(role: .assistant, content: nil, reasoning: "plan",
                                                     toolCalls: [call]))
        #expect(message.role == .assistant)
        #expect(message.reasoningContent == "plan")
        #expect(message.toolCalls.first?.name == "web_search")
        let result = EngineService.message(ChatTurn(role: .tool, content: "[]", toolCallID: "c1", toolName: "web_search"))
        #expect(result.toolCallID == "c1")
        #expect(result.name == "web_search")
    }

    @Test func contextOverflowAndOtherInvalidRequestsMapApart() {
        let tooLong = EngineService.map(EngineError.invalidRequest(message: "m", param: nil, code: "context_length_exceeded"))
        let other = EngineService.map(EngineError.invalidRequest(message: "m", param: nil, code: "invalid_chat_template"))
        #expect(tooLong as? EngineServiceError == .requestTooLarge("m"))
        #expect(other as? EngineServiceError == .invalidRequest("m"))
    }

    /// A fake engine stands for a Mac with room for every product model, so a
    /// test's gating never depends on the memory of the host it runs on (CI
    /// runners have 16 GB, where the real gate refuses Deep and Bonsai).
    @Test func fakeEnginesDoNotDependOnTheHostsMemory() async {
        let options = await AppServices.fakeEngine().models()
        #expect(options.first { $0.model == .deep }?.availability == .ready)
        #expect(options.first { $0.model == .bonsai27b }?.availability == .ready)
        // The gate itself still applies when a test asks for a small Mac.
        let small = await AppServices.fakeEngine(physicalMemory: 16 << 30).models()
        #expect(small.first { $0.model == .deep }?.availability
            == .notInstalled(reason: "Needs a Mac with more than 16 GB of memory."))
    }

    @Test func refreshPicksUpANewInstallWhileAModelIsLoaded() async throws {
        let journal = FakeEngineJournal()
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal)
        let installed = Mutex<[AppModel]>([.quick])
        let service = EngineService(discover: {
            EngineCatalog(models: installed.withLock { $0 }.map {
                FakeEngineBackend.descriptor(id: $0.modelID, engine: .llamaCpp)
            })
        }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        try await service.load(.quick)
        installed.withLock { $0.append(.deep) }
        await service.refreshCatalog()
        #expect(await service.models().first { $0.model == .deep }?.availability == .ready)
        #expect(journal.maxLiveModels == 1)
        try await service.load(.deep)
        #expect(service.status.residentModel == .deep)
    }

    @Test func droppingTheIteratorCancelsAndFreesTheEngine() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: gate)
        let (service, journal) = Self.service(scripts: [AppModel.quick.modelID: held])
        let stream = service.generate(model: .quick, turns: [ChatTurn(role: .user, content: "hi")],
                                      options: GenerationOptions())
        // Iterate in a scope and break; `stream` itself stays alive.
        do {
            for try await update in stream {
                if case .content = update { break }
            }
        }
        try await reached.wait()
        // The request was cancelled, so a second one gets the engine.
        var finished = false
        for try await update in service.generate(model: .maple, turns: [ChatTurn(role: .user, content: "x")],
                                                 options: GenerationOptions()) {
            if case .completed = update { finished = true }
        }
        #expect(finished)
        #expect(journal.entries.contains(.generationCancelled(AppModel.quick.modelID)))
        withExtendedLifetime(stream) {}
    }

    /// Driven explicitly: the host's idle clock is a `TestSleeper` fired by
    /// the test, and only published statuses are asserted (the synchronous
    /// snapshot may lag a published `.empty` by one host step).
    @Test func idleUnloadPublishesEmpty() async throws {
        let sleeper = TestSleeper()
        let harness = Harness(idleUnload: IdleUnloadControl(delay: .seconds(600), sleep: sleeper.sleep))
        try await harness.service.load(.quick)
        #expect(await waitForStatus(harness.service) { $0.phase == .ready && $0.residentModel == .quick } != nil)
        // The idle timer is armed; nothing unloads until it fires.
        while sleeper.calls == 0 { await Task.yield() }
        #expect(!harness.journal.entries.contains(.unloaded(AppModel.quick.modelID)))
        sleeper.fire()
        let empty = await waitForStatus(harness.service) { $0.phase == .empty }
        #expect(empty?.residentModel == nil)
        #expect(empty?.targetModel == nil)
        #expect(harness.journal.entries.contains(.unloaded(AppModel.quick.modelID)))
    }
}
