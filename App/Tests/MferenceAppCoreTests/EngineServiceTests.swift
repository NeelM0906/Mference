import Foundation
import CryptoKit
import Synchronization
import Mference
@testable import MferenceAppCore
import MferenceEngine
import Testing

@Suite struct EngineServiceTests {
    static func service(scripts: [String: FakeEngineScript] = [:],
                        installed: [AppModel] = AppModel.allCases,
                        idleUnloadAfter: Duration? = nil,
                        contextLength: Int = 4_096) -> (EngineService, FakeEngineJournal) {
        let journal = FakeEngineJournal()
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal, scripts: scripts)
        let catalog = EngineCatalog(models: installed.map { model in
            FakeEngineBackend.descriptor(id: model.modelID,
                                         engine: .llamaCpp,
                                         contextLength: contextLength,
                                         product: EngineProductSlot(modelID: model.modelID))
        })
        let service = EngineService(discover: { catalog }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], idleUnloadAfter: idleUnloadAfter,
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
            #expect(model.engineLabel == "llama.cpp")
        }
        let offered = Set(AppModel.engineModels.compactMap { EngineProductSlot(modelID: $0.modelID) })
        #expect(offered == Set(EngineProductSlot.allCases))
        #expect(AppModel.engineModels.count == offered.count)
    }

    /// The two small MiniCPM5 sizes are told apart in old chats.
    @Test func bothRetiredMiniCPM5SizesRemainDistinctInHistory() {
        #expect(AppModel.minicpm5_1b.group == .alsoOnThisMac)
        #expect(AppModel.minicpm5_1b.engineLabel == "Mference")
        #expect(AppModel.minicpm5_1b.supportsThinking == AppModel.minicpm5.supportsThinking)
        #expect(AppModel.minicpm5_1b.shortName != AppModel.minicpm5.shortName)
        #expect(AppModel.minicpm5_1b.detail != AppModel.minicpm5.detail)
    }

    @Test func pickerRowsShowInstalledAndMissingModels() async {
        let (service, _) = Self.service(installed: [.gemma4_12b, .minicpm5_15b])
        let rows = await service.models()
        #expect(rows.map(\.model) == AppModel.engineModels)
        #expect(rows.first { $0.model == .gemma4_12b }?.availability == .ready)
        if case .notInstalled = rows.first(where: { $0.model == .swiftQwen4 })?.availability {} else {
            Issue.record("Swift-Qwen4 should be not installed")
        }
    }

    @Test func documentSlotIsUntouchedWhenPreparationCannotUseIt() async throws {
        func prompt(_ count: Int) -> EnginePreparedPrompt {
            var value = EnginePreparedPrompt(
                request: EngineRequest(messages: [.init(role: .user, content: "Dispatch")],
                                       maximumCompletionTokens: 4096, preserveThinking: true),
                promptTokens: (0..<count).map { Int32($0) }, needsToolTemplate: true)
            value.contextLimit = 4096
            return value
        }
        var opens = 0
        func checkpoint() -> EnginePrefixFile? { opens += 1; return nil }
        // A long UTF-8 input can still fit in one token batch.
        let short = prompt(LlamaBackend.logicalBatch)
        _ = try EngineService.admit(short, window: 4096, reserve: 1024, checkpoint: checkpoint)
        do {
            _ = try EngineService.admit(prompt(3073), window: 4096, reserve: 1024, checkpoint: checkpoint)
            Issue.record("Exceeded the prepared context's answer reserve.")
        } catch EngineServiceError.requestTooLarge {}
        #expect(opens == 0)
        let valid = prompt(3072)
        _ = try EngineService.admit(valid, window: 4096, reserve: 1024, checkpoint: checkpoint)
        #expect(opens == 1)
        let admitted = try EngineService.admit(valid, window: 4096, reserve: 1024) {
            EnginePrefixFile(directory: FileManager.default.temporaryDirectory, conversation: UUID(),
                             key: .init(size: .bits256), verifiedModelSHA256: Data(repeating: 7, count: 32),
                             byteLimit: 4096)
        }
        #expect(admitted.request.prefixFile != nil)
        #expect(admitted.promptTokens == valid.promptTokens)
        #expect(admitted.needsToolTemplate && admitted.contextLimit == 4096)
        #expect(admitted.request.preserveThinking && admitted.request.messages.count == 1)
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try EngineService.admit(valid, window: 4096, reserve: 1024) {
                Issue.record("A cancelled request opened the document cache.")
                return nil
            }
        }
        do {
            _ = try await cancelled.value
            Issue.record("A cancelled request was admitted.")
        } catch is CancellationError {}
    }

    @Test(arguments: [false, true])
    func stopWhileOpeningTheSlotCannotReachGeneration(_ returnedSlot: Bool) async throws {
        let original = EnginePreparedPrompt(
            request: EngineRequest(messages: [], maximumCompletionTokens: 32),
            promptTokens: Array(repeating: 7, count: LlamaBackend.logicalBatch + 1),
            needsToolTemplate: false)
        let inert = try #require(EnginePrefixFile(directory: FileManager.default.temporaryDirectory,
            conversation: UUID(), key: .init(size: .bits256),
            verifiedModelSHA256: Data(repeating: 9, count: 32), byteLimit: 4096))
        let operation = Task {
            try EngineService.admit(original, window: 4096, reserve: 1024) {
                // Stop can arrive during synchronous key lookup or directory work.
                withUnsafeCurrentTask { $0?.cancel() }
                return returnedSlot ? inert : nil
            }
        }
        do {
            _ = try await operation.value
            Issue.record("A request cancelled inside checkpoint() still reached the generation handoff.")
        } catch is CancellationError {}
    }

    @Test func answerReserveIsCheckedAfterPreparationBeforeAnyGeneration() async throws {
        let (service, journal) = Self.service()
        var options = GenerationOptions()
        options.reservedAnswerTokens = 4_096
        var prepared = false
        do {
            for try await event in service.generate(model: .gemma4_12b, turns: [.init(role: .user, content: String(repeating: "x ", count: 3_500))],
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
        let (service, _) = Self.service(scripts: [AppModel.gemma4_12b.modelID: script])
        var updates: [GenerationUpdate] = []
        for try await update in service.generate(model: .gemma4_12b, turns: [ChatTurn(role: .user, content: "hi")],
                                                 options: GenerationOptions()) {
            updates.append(update)
        }
        guard case .prepared = updates.first else { Issue.record("first update is not prepared"); return }
        #expect(updates.contains(.reasoning("think")))
        #expect(updates.contains(.content("Hello")))
        guard case .completed(let summary) = updates.last else { Issue.record("no completion"); return }
        #expect(summary.content == "Hello world")
        #expect(service.status.residentModel == .gemma4_12b)
        #expect(service.status.phase == .ready)
    }

    @Test func loadReportsLoadedAndSwapReleasesFirst() async throws {
        let (service, journal) = Self.service()
        try await service.load(.gemma4_12b)
        #expect(await service.models().first { $0.model == .gemma4_12b }?.availability == .loaded)
        try await service.load(.minicpm5_15b)
        #expect(service.status.residentModel == .minicpm5_15b)
        #expect(journal.maxLiveModels == 1)
    }

    @Test func unknownModelMapsToUserMessage() async {
        let (service, _) = Self.service(installed: [.gemma4_12b])
        await #expect(throws: EngineServiceError.self) {
            try await service.load(.swiftQwen4)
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
                                                     toolCalls: [call]), for: .gemma4_12b)
        #expect(message.role == .assistant)
        #expect(message.reasoningContent == "plan")
        #expect(message.toolCalls.first?.name == "web_search")
        let result = EngineService.message(ChatTurn(role: .tool, content: "[]", toolCallID: "c1", toolName: "web_search"), for: .gemma4_12b)
        #expect(result.toolCallID == "c1")
        #expect(result.name == "web_search")
    }

    /// Pico's template raises on an assistant turn with no reasoning field.
    @Test func picoAlwaysReceivesAReasoningFieldForEarlierAnswers() {
        let answer = ChatTurn(role: .assistant, content: "Hi.")
        #expect(EngineService.message(answer, for: .k2Horizon_3_7b).reasoningContent == "")
        #expect(EngineService.message(answer, for: .gemma4_12b).reasoningContent == nil)
        #expect(EngineService.message(ChatTurn(role: .user, content: "Hi"), for: .k2Horizon_3_7b).reasoningContent == nil)
        let reasoned = ChatTurn(role: .assistant, content: "Hi.", reasoning: "plan")
        #expect(EngineService.message(reasoned, for: .k2Horizon_3_7b).reasoningContent == "plan")
    }

    /// K2-Horizon's GGUF template reads `reasoning_effort` (so the engine sets
    /// `acceptsReasoningEffort = true`) but rejects `xhigh` and has no off
    /// setting. `EngineService` must never forward a thinking switch for Pico.
    @Test func picoNeverReceivesReasoningEffortEvenWhenTemplateAcceptsIt() {
        for thinking in [Bool?.some(true), .some(false), nil] {
            #expect(EngineService.reasoningEffort(for: .k2Horizon_3_7b, thinking: thinking,
                                                  acceptsReasoningEffort: true) == nil)
        }
        #expect(EngineService.reasoningEffort(for: .gemma4_12b, thinking: true, acceptsReasoningEffort: true) == .xhigh)
        #expect(EngineService.reasoningEffort(for: .gemma4_12b, thinking: false, acceptsReasoningEffort: true) == .off)
        #expect(EngineService.reasoningEffort(for: .gemma4_12b, thinking: nil, acceptsReasoningEffort: true) == .off)
        #expect(EngineService.reasoningEffort(for: .gemma4_12b, thinking: true, acceptsReasoningEffort: false) == nil)
    }

    @Test func contextOverflowAndOtherInvalidRequestsMapApart() {
        let tooLong = EngineService.map(EngineError.invalidRequest(message: "m", param: nil, code: "context_length_exceeded"))
        let other = EngineService.map(EngineError.invalidRequest(message: "m", param: nil, code: "invalid_chat_template"))
        #expect(tooLong as? EngineServiceError == .requestTooLarge("m"))
        #expect(other as? EngineServiceError == .invalidRequest("m"))
    }

    /// A fake engine stands for a Mac with room for every product model, so a
    /// test's gating never depends on the memory of the host it runs on (CI
    /// runners have 16 GB, where the real gate refuses Swift-Qwen4).
    @Test func fakeEnginesDoNotDependOnTheHostsMemory() async {
        let options = await AppServices.fakeEngine().models()
        #expect(options.first { $0.model == .swiftQwen4 }?.availability == .ready)
        #expect(options.first { $0.model == .minicpm5_15b }?.availability == .ready)
        // The gate itself still applies when a test asks for a small Mac.
        let small = await AppServices.fakeEngine(physicalMemory: 16 << 30).models()
        #expect(small.first { $0.model == .swiftQwen4 }?.availability
            == .notInstalled(reason: "Needs a Mac with 32 GB of memory or more."))
    }

    @MainActor @Test(arguments: AppModel.engineModels)
    func eightGiBExplainsSelectionDenialBeforeHostAccess(_ model: AppModel) async throws {
        let hosts = Mutex(0)
        let catalog = EngineCatalog(models: [
            FakeEngineBackend.descriptor(id: model.modelID, engine: .llamaCpp,
                                         product: EngineProductSlot(modelID: model.modelID))
        ])
        let engine = EngineService(discover: { catalog }, makeHost: { catalog, observer in
            hosts.withLock { $0 += 1 }
            return EngineHost(catalog: catalog, backends: [FakeEngineBackend(engine: .llamaCpp)], observer: observer)
        }, physicalMemory: (model == .k2Horizon_3_7b ? 4 : 8) << 30)
        let floor = [.swiftQwen4, .museGlimmer30B].contains(model) ? 32 : model == .k2Horizon_3_7b ? 8 : 16
        let expected = "\(model.shortName) is unavailable. Needs a Mac with \(floor) GB of memory or more."

        let review = SelectedReview(engine: engine, model: model,
                                    store: .init(url: URL.temporaryDirectory.appending(path: UUID().uuidString)))
        review.addText("North pier")
        let selected = review.sources
        review.question = "Which pier?"
        try #require(review.canAsk)
        await review.ask()
        #expect(review.message == expected)
        #expect(!review.running && review.answer.isEmpty && review.warnings.isEmpty)
        #expect(review.sources == selected && review.question == "Which pier?")
        review.close()
        await engine.shutdown()
        #expect(hosts.withLock { $0 } == 0)
    }

    @Test(arguments: [UInt64(8), 16, 32])
    func chatCanDistinguishMissingFilesFromLimitedMemory(_ gigabytes: UInt64) {
        let installed = EngineCatalog(models: AppModel.engineModels.map { model in
            FakeEngineBackend.descriptor(id: model.modelID, engine: .llamaCpp,
                                         product: EngineProductSlot(modelID: model.modelID))
        })
        for catalog in [EngineCatalog.empty, installed] {
            let rows = EngineService.options(catalog: catalog, status: EngineHostStatus(),
                                             physicalMemory: gigabytes << 30)
            #expect(rows.count == 5)
            for row in rows {
                let floor: UInt64 = [.swiftQwen4, .museGlimmer30B].contains(row.model) ? 32
                    : row.model == .k2Horizon_3_7b ? 8 : 16
                #expect(row.isMemoryLimited == (gigabytes < floor))
            }
        }
    }

    @MainActor @Test(arguments: [UInt64(8), 12, 16, 32])
    func firstDraftWaitsForTheOfferedModelToFinishInstalling(_ gib: UInt64) async throws {
        let primary: AppModel = gib < 16 ? .k2Horizon_3_7b : .gemma4_12b
        let installed = Mutex(false)
        let journal = FakeEngineJournal()
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal)
        let service = EngineService(discover: {
            guard installed.withLock({ $0 }) else { return .empty }
            return EngineCatalog(models: [
                FakeEngineBackend.descriptor(id: primary.modelID, engine: .llamaCpp,
                                             product: EngineProductSlot(modelID: primary.modelID)),
            ])
        }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: gib << 30)
        let store = try ConversationStore(container: AppModelContainer.inMemory())
        let chat = ChatViewModel(service: service, store: store)
        chat.start()
        defer { chat.stopObserving() }
        await waitUntil("initial model list") { !chat.isReadingFirstModelList }
        #expect(chat.needsFirstModel)
        #expect(chat.model == primary)
        chat.newChat()
        #expect(chat.model == primary)
        #expect(chat.option(for: chat.model)?.isMemoryLimited == false)
        chat.draft = "Help me plan my week"
        #expect(!chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.draft == "Help me plan my week")
        #expect(chat.selectedID == nil)
        #expect(try store.conversations().isEmpty)
        #expect(journal.entries.isEmpty)

        installed.withLock { $0 = true }
        await service.refreshCatalog()
        await waitUntil("first model to finish installing") { chat.option(for: primary)?.availability == .ready }
        #expect(chat.model == primary)
        #expect(chat.draft == "Help me plan my week")
        #expect(chat.canSend)
        #expect(chat.selectedID == nil, "installing a model never submits a draft")
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.errorMessage == nil)
        #expect(try store.conversations().count == 1)
        #expect(chat.messages.last?.role == .assistant)
        await service.shutdown()
    }

    @Test func refreshPicksUpANewInstallWhileAModelIsLoaded() async throws {
        let journal = FakeEngineJournal()
        let backend = FakeEngineBackend(engine: .llamaCpp, journal: journal)
        let installed = Mutex<[AppModel]>([.gemma4_12b])
        let service = EngineService(discover: {
            EngineCatalog(models: installed.withLock { $0 }.map {
                FakeEngineBackend.descriptor(id: $0.modelID, engine: .llamaCpp)
            })
        }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        try await service.load(.gemma4_12b)
        installed.withLock { $0.append(.swiftQwen4) }
        await service.refreshCatalog()
        #expect(await service.models().first { $0.model == .swiftQwen4 }?.availability == .ready)
        #expect(journal.maxLiveModels == 1)
        try await service.load(.swiftQwen4)
        #expect(service.status.residentModel == .swiftQwen4)
    }

    @Test func droppingTheIteratorCancelsAndFreesTheEngine() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let held = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                    holdReached: reached, holdGate: gate)
        let (service, journal) = Self.service(scripts: [AppModel.gemma4_12b.modelID: held])
        let stream = service.generate(model: .gemma4_12b, turns: [ChatTurn(role: .user, content: "hi")],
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
        for try await update in service.generate(model: .minicpm5_15b, turns: [ChatTurn(role: .user, content: "x")],
                                                 options: GenerationOptions()) {
            if case .completed = update { finished = true }
        }
        #expect(finished)
        #expect(journal.entries.contains(.generationCancelled(AppModel.gemma4_12b.modelID)))
        withExtendedLifetime(stream) {}
    }

    /// Driven explicitly: the host's idle clock is a `TestSleeper` fired by
    /// the test, and only published statuses are asserted (the synchronous
    /// snapshot may lag a published `.empty` by one host step).
    @Test func idleUnloadPublishesEmpty() async throws {
        let sleeper = TestSleeper()
        let harness = Harness(idleUnload: IdleUnloadControl(delay: .seconds(600), sleep: sleeper.sleep))
        try await harness.service.load(.gemma4_12b)
        #expect(await waitForStatus(harness.service) { $0.phase == .ready && $0.residentModel == .gemma4_12b } != nil)
        // The idle timer is armed; nothing unloads until it fires.
        while sleeper.calls == 0 { await Task.yield() }
        #expect(!harness.journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)))
        sleeper.fire()
        let empty = await waitForStatus(harness.service) { $0.phase == .empty }
        #expect(empty?.residentModel == nil)
        #expect(empty?.targetModel == nil)
        #expect(harness.journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)))
    }
}
