import Foundation
import Mference
@testable import MferenceAppCore
import MferenceEngine
import Synchronization
import Testing

/// Muse Glimmer 1.5 30B Exact-QAD as the app offers it: the pinned file, the
/// memory floor, thinking levels, and the approval a delete needs. Fake
/// engines and sample data only; nothing here loads a model.
@MainActor
@Suite struct MuseModelTests {
    static let floorReason = "Needs a Mac with 32 GB of memory or more."

    // MARK: Identity, file and memory

    @Test func itKeepsItsIdentityAndCreditsMuseGlimmer() async throws {
        let muse = AppModel.museGlimmer30B
        #expect(muse.modelID == "muse-glimmer-1.5-30b-exact-qad-2.5bpw")
        #expect(EngineProductSlot(modelID: muse.modelID) == .museGlimmer30B)
        #expect(AppModel.engineModels.last == muse && EngineProductSlot.allCases.last == .museGlimmer30B)
        #expect(muse.name == "Muse" && muse.shortName == "Muse 30B" && muse.detail == "Muse Glimmer 1.5 30B")
        #expect(muse.group == .alsoOnThisMac && !muse.isPreview && !muse.supportsImageUnderstanding)
        // The file's variant belongs in Details, not in everyday text.
        let row = ModelLibraryRow(model: muse, state: .installed, sizeBytes: 1, isDefault: false, fit: .fits)
        #expect(row.title == "Muse · 30B")
        for text in [muse.name, muse.shortName, muse.detail, muse.summary, muse.purpose, row.title] {
            #expect(!text.contains("QAD") && !text.contains("bpw"))
        }
        // Chats and a default saved under this name keep it.
        #expect(muse.rawValue == "museGlimmer30B")
        #expect(AppSettings(store: InMemorySettingsStore(["defaultModel": "museGlimmer30B"])).defaultModel == muse)
        // Mail and calendar results name the model that wrote them.
        let (engine, _) = EngineServiceTests.service(installed: [muse])
        #expect(try await AppleModelService.live(engine: engine).activeModel().get().label == "Muse 30B")
        await engine.shutdown()
    }

    @Test func itsDownloadIsOnePinnedFile() throws {
        let source = try #require(DownloadSource.product[.museGlimmer30B])
        #expect(source.localFileName == "Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf")
        #expect(source.totalBytes == 8_932_520_992 && source.parts.isEmpty)
        #expect(source.sha256 == "75661a83ca8b5f466451957d69255d402f60f49ba0eec6c62f29532e22808b38")
        #expect(source.licence == "Apache 2.0")
        #expect(source.url.absoluteString == "https://huggingface.co/LordNeel/Muse-Glimmer-1.5-30B-Exact-QAD-GGUF/resolve/"
            + "e1acb714c8a8d504c0c7b0c8d11457086208e3d2/Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf")
        #expect(DownloadSource.imageUnderstanding[.museGlimmer30B] == nil)
    }

    @Test func itIsOfferedFromThirtyTwoGigabytes() {
        let size = DownloadSource.museGlimmer30B.totalBytes
        for gigabytes: UInt64 in [8, 16, 24] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            #expect(fit.notOfferedReason(.museGlimmer30B) == Self.floorReason)
            #expect(fit.verdict(for: .museGlimmer30B, sizeBytes: size) == .tooLarge)
        }
        for gigabytes: UInt64 in [32, 48, 64] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            #expect(fit.notOfferedReason(.museGlimmer30B) == nil)
            #expect(fit.verdict(for: .museGlimmer30B, sizeBytes: size) == .fits)
        }
        let row = ModelPickerRow(ModelOption(model: .museGlimmer30B, availability: .ready), selected: nil,
                                 physicalMemory: 24 << 30)
        #expect(row.statusText == "Needs 32 GB or more" && !row.isSelectable)
    }

    /// A Muse file already in a model folder is checked against its pin once
    /// and listed, so nothing is downloaded again. Changed bytes are refused.
    @Test func aFileAlreadyOnThisMacIsCheckedAndReused() async throws {
        let folder = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: folder) }
        let product = DownloadSource.museGlimmer30B
        let bytes = fakeModelBytes(512)
        let pin = DownloadSource(model: .museGlimmer30B, repository: product.repository, revision: product.revision,
                                 fileName: product.fileName, sizeBytes: UInt64(bytes.count), sha256: sha256Hex(bytes),
                                 licence: product.licence)
        let file = folder.appending(path: product.fileName)
        try bytes.write(to: file)
        func discover(_ gigabytes: UInt64) -> EngineCatalog {
            var files = AppCatalog(sources: [pin], managed: folder) { _ in
                EngineGGUFMetadata(architecture: "muse-glimmer", contextLength: 1_048_576, tensorCount: 731,
                                   nextNTensorCount: 0)
            }.fileSystem
            // The engine also compares the size with the real file's.
            files.size = { _ in product.sizeBytes }
            return EngineCatalogDiscovery.discover(ggufDirectories: [folder], fileSystem: files,
                                                   physicalMemory: gigabytes << 30)
        }
        #expect(discover(32).models.map(\.product) == [.museGlimmer30B])
        let downloads = manager([pin], destination: folder, offline: true)
        #expect(await downloads.state(of: .museGlimmer30B) == .installed(file))
        // Too little memory keeps the file and says why it is not offered.
        #expect(discover(24).models.isEmpty && discover(24).skipped.map(\.reason) == [Self.floorReason])
        try fakeModelBytes(bytes.count, seed: 3).write(to: file, options: .atomic)
        #expect(discover(32).models.isEmpty)
    }

    @Test func corruptExistingFileIsRefusedWithoutOverwriting() async throws {
        let (validData, pin) = ModelsImportTests.fixture(.museGlimmer30B)
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let original = picked.appending(path: "muse.gguf")
        try validData.write(to: original)
        let corrupt = Data("GGUF".utf8) + fakeModelBytes(validData.count - 4, seed: 9)
        let installed = destination.appending(path: pin.localFileName)
        try corrupt.write(to: installed)

        let downloads = manager([pin], destination: destination, offline: true)
        let existingError = DownloadError.existingFile(pin.localFileName)
        #expect(await downloads.state(of: .museGlimmer30B)
            == .failed("The existing files need verification. Choose Retry to check them without replacing them."))
        await #expect(throws: existingError) {
            try await downloads.download(DownloadApproval(confirming: pin))
        }
        #expect(await downloads.state(of: .museGlimmer30B) == .failed(existingError.userMessage))
        #expect(try Data(contentsOf: installed) == corrupt)

        let importer = ModelFileImporter(destination: destination, sources: [pin], availableBytes: { _ in 1 << 40 })
        await #expect(throws: ModelImportError.nameTaken(existing: installed)) {
            try await importer.importFile(at: original)
        }
        #expect(try Data(contentsOf: installed) == corrupt)
    }

    @Test func importRespectsMuseMemoryTiers() async throws {
        let (validData, pin) = ModelsImportTests.fixture(.museGlimmer30B)
        let picked = temporaryDirectory()
        let destination = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: picked)
            try? FileManager.default.removeItem(at: destination)
        }
        let original = picked.appending(path: "muse.gguf")
        try validData.write(to: original)

        for gigabytes: UInt64 in [8, 16, 24] {
            let fit = MemoryFit(physicalMemory: gigabytes << 30)
            let downloads = DownloadManager(destination: destination, sources: [.museGlimmer30B: pin],
                                            allowedHosts: [], policy: .init(memoryFit: fit),
                                            availableBytes: { _ in 1 << 40 })
            let engine = AppServices.fakeEngine(installed: [.gemma4_12b], physicalMemory: fit.physicalMemory)
            let library = ModelLibrary(engine: engine, downloads: downloads,
                                       settings: AppSettings(store: InMemorySettingsStore()),
                                       memoryFit: fit, chipName: nil)
            await #expect(throws: ModelImportError.notOfferedHere(model: "Muse", reason: Self.floorReason)) {
                try await library.importModelFile(at: original)
            }
            #expect(ModelsImportTests.visibleFiles(destination).isEmpty)
            await engine.shutdown()
        }

        let fit32 = MemoryFit(physicalMemory: 32 << 30)
        let downloads32 = DownloadManager(destination: destination, sources: [.museGlimmer30B: pin],
                                          allowedHosts: [], policy: .init(memoryFit: fit32),
                                          availableBytes: { _ in 1 << 40 })
        let engine32 = AppServices.fakeEngine(installed: [.gemma4_12b], physicalMemory: fit32.physicalMemory)
        let library32 = ModelLibrary(engine: engine32, downloads: downloads32,
                                     settings: AppSettings(store: InMemorySettingsStore()),
                                     memoryFit: fit32, chipName: nil)
        #expect(try await library32.importModelFile(at: original) == .museGlimmer30B)
        #expect(ModelsImportTests.visibleFiles(destination) == [pin.localFileName])
        await engine32.shutdown()
    }

    // MARK: Thinking

    /// The template takes low, medium, high and xhigh, defaults to xhigh and
    /// raises on anything else. There is no off.
    @Test func itKeepsTheTemplatesDefaultAndNeverAsksForOff() {
        func effort(_ thinking: Bool?, accepts: Bool = true) -> QwenReasoningEffort? {
            EngineService.reasoningEffort(for: .museGlimmer30B, thinking: thinking, acceptsReasoningEffort: accepts)
        }
        #expect(effort(nil) == nil && effort(true) == nil, "the template's own default")
        #expect(effort(false) == .low)
        #expect(effort(false, accepts: false) == nil)
        #expect(!AppModel.museGlimmer30B.supportsThinking && AppModel.museGlimmer30B.canThinkLess)
        // Only explicit answer-only short jobs on Muse get extra thinking room.
        let hardCap = GenerationOptions(thinking: false, maximumCompletionTokens: 40)
        var shortJob = hardCap
        shortJob.allowsReasoningHeadroom = true
        var maxShortJob = GenerationOptions(thinking: false, maximumCompletionTokens: .max)
        maxShortJob.allowsReasoningHeadroom = true
        var zeroShortJob = GenerationOptions(thinking: false, maximumCompletionTokens: 0)
        zeroShortJob.allowsReasoningHeadroom = true
        for model in AppModel.engineModels {
            #expect(EngineService.completionLimit(for: model, hardCap) == 40)
            #expect(EngineService.completionLimit(for: model, shortJob) == (model == .museGlimmer30B ? 1_064 : 40))
            #expect(EngineService.completionLimit(for: model, GenerationOptions()) == 4_096)
            #expect(EngineService.completionLimit(for: model, maxShortJob) == .max)
            #expect(EngineService.completionLimit(for: model, zeroShortJob) == 0)
            #expect(EngineService.admissionReserve(for: model, options: hardCap, window: 4_096, isSelection: false) == 0)
            #expect(EngineService.admissionReserve(for: model, options: shortJob, window: 4_096, isSelection: false)
                == (model == .museGlimmer30B ? 1_064 : 0))
        }
        // Safe arithmetic in tight contexts and chunk planning.
        #expect(MeetingSummarizer.chunkBudget(model: .museGlimmer30B, contextLength: 4_096,
                                              maximumCompletionTokens: 1_280) == 1_920)
        #expect(MeetingSummarizer.chunkBudget(model: .gemma4_12b, contextLength: 4_096,
                                              maximumCompletionTokens: 1_280) == 4_480)
        #expect(MeetingSummarizer.chunkBudget(model: .museGlimmer30B, contextLength: 4_096,
                                              maximumCompletionTokens: .max) == MeetingSummarizer.smallestChunk)
        #expect(MeetingSummarizer.chunkBudget(model: .gemma4_12b, contextLength: 4_096,
                                              maximumCompletionTokens: .max) == 4_000)
        // Exact boundary admission for 40 + 1,024 in a 4,096 window and underflow safety.
        func preparedPrompt(_ tokens: Int) -> EnginePreparedPrompt {
            EnginePreparedPrompt(
                request: EngineRequest(messages: [.init(role: .user, content: "Subject")],
                                       maximumCompletionTokens: 1_064),
                promptTokens: Array(repeating: 1, count: tokens), needsToolTemplate: false)
        }
        let mailReserve = EngineService.admissionReserve(for: .museGlimmer30B, options: shortJob,
                                                         window: 4_096, isSelection: false)
        #expect(mailReserve == 1_064)
        #expect((try? EngineService.admit(preparedPrompt(3_032), window: 4_096, reserve: mailReserve) { nil }) != nil)
        #expect((try? EngineService.admit(preparedPrompt(3_033), window: 4_096, reserve: mailReserve) { nil }) == nil)
        #expect((try? EngineService.admit(preparedPrompt(10), window: 0, reserve: mailReserve) { nil }) == nil)
        #expect((try? EngineService.admit(preparedPrompt(10), window: 1_024, reserve: .max) { nil }) == nil)
    }

    /// Through the real engine service: a subject line has a cap of 40 tokens
    /// and must end on its own, and Muse thinks for longer than that first.
    @Test func aShortMailJobFinishesAtTheLowestLevel() async throws {
        let thinking = Array(repeating: EngineEvent.reasoning("so "), count: 300)
        let log = RequestLog(FakeEngineScript(
            traits: EngineModelTraits(chatDialect: .chatml, maxContext: 4_096, acceptsReasoningEffort: true),
            events: thinking + [.content("Budget review moved")]))
        let service = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [log], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        let writer = MailComposeWriter(engine: service, model: .museGlimmer30B)
        #expect(try await writer.subject(for: "The budget review is now on Thursday at 2.") == "Budget review moved")
        // An ordinary chat request says nothing about the level.
        _ = try await collect(service.generate(model: .museGlimmer30B, turns: hello, options: GenerationOptions()))
        await service.shutdown()
        let sent = log.sent.withLock { $0 }
        #expect(sent == [RequestLog.Sent(effort: .low, cap: 1_064), RequestLog.Sent(effort: nil, cap: 4_096)])
    }

    /// Answer now and a summary ask for less where the model has less to
    /// give. Pico has one level, so its requests stay as they were.
    @Test func answerNowAndSummariesAskForLessThinking() async throws {
        let expected: [(model: AppModel, thinking: Bool?)] = [(.museGlimmer30B, false), (.k2Horizon_3_7b, nil)]
        for (model, thinking) in expected {
            let started = FakeEngineLatch()
            let service = ScriptedEngineService(replies: [
                .init(content: "", toolCalls: [ChatProgressTests.searchCall]),
                .init(content: "Briefly, from what it found."),
            ], chooser: ChatBudgetTests.summarizer)
            let container = try AppModelContainer.inMemory()
            let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                     tools: CancellableToolbox(started: started), defaultModel: { model })
            chat.setWebEnabled(true)
            chat.draft = "Search"
            chat.send()
            try await started.wait()
            try await ChatProgressTests.eventually { chat.answerProgress?.offersAnswerNow == true }
            chat.stopToolsAndAnswer()
            await chat.waitUntilIdle()
            try #require(service.requests.count == 2)
            #expect(service.requests[0].options.thinking == nil)
            #expect(service.requests[1].options.thinking == thinking, "\(model)")

            await ChatPipelineTests.ask(chat, "And after that?")
            chat.summarizeNow()
            await chat.waitUntilIdle()
            let summary = try #require(service.requests.last)
            #expect(ChatBudgetTests.isSummaryRequest(summary.turns))
            #expect(summary.options.thinking == thinking, "\(model)")
            #expect(service.requests.allSatisfy { $0.model == model })
        }
    }

    /// Smoke warmup, smoke --max-tokens, full chat, Answer now and cutoff
    /// retries keep their exact hard caps instead of adding 1,024 tokens.
    @Test func hardCapsStayExactForSmokeChatAnswerNowAndCutoffRetry() async throws {
        let traits = EngineModelTraits(chatDialect: .chatml, maxContext: 4_096, acceptsReasoningEffort: true)
        let log = RequestLog(FakeEngineScript(traits: traits, events: [.content("Paris.")]))
        let service = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [log], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        _ = try await collect(service.generate(model: .museGlimmer30B, turns: hello,
                                               options: GenerationOptions(thinking: false, maximumCompletionTokens: 16)))
        _ = try await collect(service.generate(model: .museGlimmer30B, turns: hello,
                                               options: GenerationOptions(thinking: false, maximumCompletionTokens: 64)))
        _ = try await collect(service.generate(model: .museGlimmer30B, turns: hello,
                                               options: GenerationOptions()))
        _ = try await collect(service.generate(model: .museGlimmer30B, turns: hello,
                                               options: GenerationOptions(thinking: false, maximumCompletionTokens: 4_096)))
        _ = try await collect(service.generate(model: .museGlimmer30B, turns: hello,
                                               options: ChatThinkingCutoff.answerOptions(after: GenerationOptions())))
        await service.shutdown()

        #expect(log.sent.withLock { $0 } == [
            RequestLog.Sent(effort: .low, cap: 16),
            RequestLog.Sent(effort: .low, cap: 64),
            RequestLog.Sent(effort: nil, cap: 4_096),
            RequestLog.Sent(effort: .low, cap: 4_096),
            RequestLog.Sent(effort: .low, cap: 4_096),
        ])

        // Answer now keeps the 4,096 cap; chat compaction gets explicit headroom.
        let started = FakeEngineLatch()
        let call = ParsedToolCall(id: "call-1", name: "web_search",
                                  arguments: .object(["query": .string("q")]), argumentsJSON: #"{"query":"q"}"#)
        let chatLog = RequestLog(traits: traits, scripts: [
            FakeEngineScript(traits: traits, events: [.toolCall(call)]),
            FakeEngineScript(traits: traits, events: [.content("Briefly, from what it found.")]),
            FakeEngineScript(traits: traits, events: [.content("Follow-up reply.")]),
            FakeEngineScript(traits: traits, events: [.content(ChatBudgetTests.summaryText)]),
        ])
        let chatService = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) },
                                        makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [chatLog], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: chatService, store: ConversationStore(container: container),
                                 tools: CancellableToolbox(started: started), defaultModel: { .museGlimmer30B })
        chat.setWebEnabled(true)
        chat.draft = "Search"
        chat.send()
        try await started.wait()
        try await ChatProgressTests.eventually { chat.answerProgress?.offersAnswerNow == true }
        chat.stopToolsAndAnswer()
        await chat.waitUntilIdle()
        await ChatPipelineTests.ask(chat, "And after that?")
        chat.summarizeNow()
        await chat.waitUntilIdle()
        await chatService.shutdown()

        #expect(chat.errorMessage == nil)
        #expect(chatLog.sent.withLock { $0 } == [
            RequestLog.Sent(effort: nil, cap: 4_096),
            RequestLog.Sent(effort: .low, cap: 4_096),
            RequestLog.Sent(effort: nil, cap: 4_096),
            RequestLog.Sent(effort: .low, cap: ChatRunner.summaryTokens + 1_024),
        ])
    }

    /// Short utility jobs (assistant text, mail reply/subject, week ask) ask
    /// explicitly for Muse reasoning headroom and reserve that full cap at
    /// prepared admission; other models keep existing behavior.
    @Test func shortUtilityJobsReserveReasoningSpaceAndAlignAdmission() async throws {
        let traits = EngineModelTraits(chatDialect: .chatml, maxContext: 4_096, acceptsReasoningEffort: true)
        let log = RequestLog(FakeEngineScript(traits: traits, events: [.content("OK")]))
        let service = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [log], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)

        _ = try await EngineTextModel(engine: service, model: .museGlimmer30B)
            .complete(AssistantRequest(instructions: "Write a title.", prompt: "Budget notes", maximumTokens: 32))
        let message = MailMessageSummary(rowID: 1, messageID: "<m@example.com>", senderName: "Ana",
                                         senderAddress: "ana@example.com", subject: "Schedule", snippet: "",
                                         date: .now, isRead: false, mailbox: MailboxRef(url: "imap://A/INBOX"))
        _ = try await MailReplyDrafter(engine: service, model: .museGlimmer30B)
            .draft(replyTo: message, body: "See you Tuesday.")
        _ = try await EngineWeekLanguageModel(engine: service, model: .museGlimmer30B)
            .respond(turns: hello, maximumTokens: WeekAnswerer.maximumTokens)
        _ = try await MailComposeWriter(engine: service, model: .museGlimmer30B)
            .subject(for: "The budget review is now on Thursday at 2.")
        await service.shutdown()

        #expect(log.sent.withLock { $0 } == [
            RequestLog.Sent(effort: .low, cap: 32 + 1_024),
            RequestLog.Sent(effort: .low, cap: 400 + 1_024),
            RequestLog.Sent(effort: .low, cap: WeekAnswerer.maximumTokens + 1_024),
            RequestLog.Sent(effort: .low, cap: 40 + 1_024),
        ])

        // Prepared admission reserves 40 + 1,024 = 1,064 tokens for the short mail job.
        let body = Array(repeating: "a", count: 950).joined(separator: " ")
        let tightTraits = EngineModelTraits(chatDialect: .chatml, maxContext: 2_048, acceptsReasoningEffort: true)
        let tightMuseLog = RequestLog(FakeEngineScript(traits: tightTraits, events: [.content("Subject")]))
        let tightMuse = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) },
                                      makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [tightMuseLog], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        do {
            _ = try await MailComposeWriter(engine: tightMuse, model: .museGlimmer30B).subject(for: body)
            Issue.record("Muse short mail subject should fail admission without 40 + 1,024 tokens free.")
        } catch EngineServiceError.requestTooLarge {}
        #expect(tightMuseLog.generations.withLock { $0 } == 0)
        await tightMuse.shutdown()

        // Enough room for 40 + 1,024 succeeds on Muse.
        let roomyTraits = EngineModelTraits(chatDialect: .chatml, maxContext: 2_200, acceptsReasoningEffort: true)
        let roomyMuseLog = RequestLog(FakeEngineScript(traits: roomyTraits, events: [.content("Subject")]))
        let roomyMuse = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) },
                                      makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [roomyMuseLog], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        #expect(try await MailComposeWriter(engine: roomyMuse, model: .museGlimmer30B).subject(for: body) == "Subject")
        await roomyMuse.shutdown()

        // Gemma does not add Muse headroom and keeps existing admission behavior.
        let tightGemmaLog = RequestLog(FakeEngineScript(traits: tightTraits, events: [.content("Subject")]))
        let tightGemma = EngineService(discover: { AppServices.fakeCatalog([.gemma4_12b]) },
                                       makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [tightGemmaLog], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        #expect(try await MailComposeWriter(engine: tightGemma, model: .gemma4_12b).subject(for: body) == "Subject")
        #expect(tightGemmaLog.sent.withLock { $0 } == [RequestLog.Sent(effort: .off, cap: 40)])
        await tightGemma.shutdown()
    }

    /// MeetingSummarizer shrinks chunk budgets for Muse's extra reasoning room,
    /// including tight 4K contexts, while leaving other models unchanged.
    @Test func meetingSummarizerAccountsForMuseReasoningHeadroomInChunkPlanning() async throws {
        let prompt = try MeetingSummaryPrompt.load()
        func makeSegments(_ count: Int) -> [TranscriptSegment] {
            (0..<count).map { index in
                TranscriptSegment(track: .microphone, start: Double(index) * 10, end: Double(index) * 10 + 5,
                                  speakerID: "you", text: "Discussed item \(index) for the quarterly budget review.",
                                  isFinal: true)
            }
        }

        // Tight 4K context: ~3,150 chars fits in one pass on Gemma (4,480 budget)
        // but splits into map-reduce on Muse (1,920 budget after 1,280 + 1,024).
        let tightSegments = makeSegments(50)
        let gemma4k = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 4_096)],
            fallback: .init(content: MeetingSummaryTests.good))
        _ = try await MeetingSummarizer(engine: gemma4k, prompt: prompt)
            .summarize(segments: tightSegments, speakers: [], kind: .meeting)
        #expect(gemma4k.requests.count == 1)

        let muse4k = ScriptedEngineService(
            options: [ModelOption(model: .museGlimmer30B, availability: .ready, contextLength: 4_096)],
            fallback: .init(content: MeetingSummaryTests.good))
        _ = try await MeetingSummarizer(engine: muse4k, prompt: prompt)
            .summarize(segments: tightSegments, speakers: [], kind: .meeting)
        #expect(muse4k.requests.count >= 3)

        // 8K context: ~13,545 chars fits in one pass on Gemma (14,720 budget)
        // but splits into map-reduce on Muse (12,160 budget).
        let mediumSegments = makeSegments(215)
        let gemma8k = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 8_192)],
            fallback: .init(content: MeetingSummaryTests.good))
        _ = try await MeetingSummarizer(engine: gemma8k, prompt: prompt)
            .summarize(segments: mediumSegments, speakers: [], kind: .meeting)
        #expect(gemma8k.requests.count == 1)

        let muse8k = ScriptedEngineService(
            options: [ModelOption(model: .museGlimmer30B, availability: .ready, contextLength: 8_192)],
            fallback: .init(content: MeetingSummaryTests.good))
        _ = try await MeetingSummarizer(engine: muse8k, prompt: prompt)
            .summarize(segments: mediumSegments, speakers: [], kind: .meeting)
        #expect(muse8k.requests.count >= 3)

        // End-to-end through EngineService: Muse meeting summary chunks pass
        // admission and send effort .low with effective cap 1,280 + 1,024.
        let traits = EngineModelTraits(chatDialect: .chatml, maxContext: 4_096, acceptsReasoningEffort: true)
        let log = RequestLog(FakeEngineScript(traits: traits, events: [.content(MeetingSummaryTests.good)]))
        let service = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) },
                                    makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [log], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        _ = try await MeetingSummarizer(engine: service, prompt: prompt)
            .summarize(segments: tightSegments, speakers: [], kind: .meeting)
        await service.shutdown()
        let sent = log.sent.withLock { $0 }
        #expect(sent.count >= 3)
        #expect(sent.allSatisfy { $0 == RequestLog.Sent(effort: .low, cap: 1_280 + 1_024) })
    }

    /// When a Muse cutoff retry emits further low-effort reasoning, prior and
    /// retry reasoning are separated once in both streaming and saved replies.
    @Test func cutoffRetrySeparatesAdditionalLowEffortReasoningOnceInStreamAndSavedReply() async throws {
        let traits = EngineModelTraits(chatDialect: .chatml, maxContext: 4_096, acceptsReasoningEffort: true)
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        defer { gate.open() }
        let log = RequestLog(traits: traits, scripts: [
            FakeEngineScript(traits: traits, events: [.reasoning("First "), .reasoning("pass.")],
                             finishReason: .length),
            FakeEngineScript(traits: traits,
                             events: [.reasoning("Low "), .reasoning("check."), .content("Final answer.")],
                             finishReason: .stop, holdAfterEvents: 2, holdReached: reached, holdGate: gate),
        ])
        let service = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) },
                                    makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [log], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 defaultModel: { .museGlimmer30B })
        chat.flushInterval = .milliseconds(1)
        chat.draft = "Solve this"
        chat.send()
        try await reached.wait()
        try await ChatProgressTests.eventually { chat.streaming?.reasoning?.hasSuffix("check.") == true }
        #expect(chat.streaming?.reasoning == "First pass.\n\nLow check.")
        gate.open()
        await chat.waitUntilIdle()
        await service.shutdown()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "Final answer.")
        #expect(chat.messages.last?.reasoning == "First pass.\n\nLow check.")
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.last?.content == "Final answer.")
        #expect(stored.last?.reasoning == "First pass.\n\nLow check.")
        #expect(log.sent.withLock { $0 } == [
            RequestLog.Sent(effort: nil, cap: 4_096),
            RequestLog.Sent(effort: .low, cap: 4_096),
        ])
    }

    /// A cutoff retry that emits no additional thinking keeps the original
    /// reasoning untouched, with no trailing separator.
    @Test func cutoffRetryWithoutAdditionalThinkingKeepsOriginalReasoningUnchanged() async throws {
        let traits = EngineModelTraits(chatDialect: .chatml, maxContext: 4_096, acceptsReasoningEffort: true)
        let log = RequestLog(traits: traits, scripts: [
            FakeEngineScript(traits: traits, events: [.reasoning("First pass.")], finishReason: .length),
            FakeEngineScript(traits: traits, events: [.content("Final answer.")], finishReason: .stop),
        ])
        let service = EngineService(discover: { AppServices.fakeCatalog([.museGlimmer30B]) },
                                    makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [log], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 defaultModel: { .museGlimmer30B })
        chat.draft = "Solve this"
        chat.send()
        await chat.waitUntilIdle()
        await service.shutdown()

        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.content == "Final answer.")
        #expect(chat.messages.last?.reasoning == "First pass.")
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.last?.reasoning == "First pass.")
        #expect(log.sent.withLock { $0 } == [
            RequestLog.Sent(effort: nil, cap: 4_096),
            RequestLog.Sent(effort: .low, cap: 4_096),
        ])
    }

    /// Cutoff retries without thinking notes ask Muse for brief reasoning and
    /// a direct answer, while other models keep their existing wording.
    @Test(arguments: AppModel.engineModels)
    func cutoffRetryWithoutNotesUsesBriefReasoningWordingOnlyForMuse(_ model: AppModel) async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", finish: .length),
            .init(content: "Direct answer."),
        ])
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 defaultModel: { model })
        await ChatPipelineTests.ask(chat, "Solve this")

        #expect(chat.errorMessage == nil)
        try #require(service.requests.count == 2)
        let question = try #require(service.requests[0].turns.last?.content)
        try #require(question.hasPrefix("Solve this"))
        #expect(service.requests[1].model == model)
        #expect(service.requests[1].options.thinking == false)
        let expected = model == .museGlimmer30B
            ? "\(question)\n\n(Your earlier try at this ended without an answer. "
                + "Keep your reasoning brief and write the answer directly now.)"
            : "\(question)\n\n(Your earlier try at this ended without an answer. "
                + "Write the answer now, without thinking.)"
        #expect(service.requests[1].turns.last?.content == expected)
    }

    // MARK: Approvals, on the harness fixture

    static let declined = "You declined the change. It didn’t run."

    /// The fixture's services and a chat on them, without its pauses.
    static func harnessChat() throws -> (ChatViewModel, AppServices) {
        var fixture = try museFixture()
        fixture.script.tokenDelayMs = 0
        fixture.settings.models = fixture.settings.models?.map { entry in
            var entry = entry
            entry.loadSeconds = nil
            return entry
        }
        let services = try AppServices.uiHarness(fixture: fixture).services
        let chat = ChatViewModel(service: services.chatEngine, store: ConversationStore(container: services.modelContainer),
                                 defaultModel: { services.settings.defaultModel },
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        return (chat, services)
    }

    static func museFixture() throws -> UIHarnessFixture {
        try UIHarnessFixture.load(from: UIHarnessTests.appDirectory.appending(path: "Fixtures/UIHarness/muse"))
    }

    /// Sends `text` and returns the card it leads to, if any.
    static func ask(_ text: String, in chat: ChatViewModel) async throws -> ToolApprovalRequest? {
        chat.draft = text
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        return chat.selectedID.flatMap { chat.toolApprovals.current(for: $0) }
    }

    static func hasEvent(_ id: String, in services: AppServices) async -> Bool {
        await services.apple?.calendar.eventWithoutAsking(EventReference(id: id)) != nil
    }

    @Test func theFixtureOpensOnMuseAtItsMemoryFloor() throws {
        let fixture = try Self.museFixture()
        #expect(fixture.settings.defaultModel == .museGlimmer30B)
        #expect(fixture.settings.memoryFit.physicalMemory == 32 << 30)
        let ready = fixture.settings.engineOptions().options.filter { $0.availability == .ready }
        #expect(ready.map(\.model) == [.gemma4_12b, .museGlimmer30B])
        #expect(ready.last?.sizeBytes == DownloadSource.museGlimmer30B.totalBytes && ready.last?.seesImages == false)
        // A scripted delete names a sample event by its ID and title.
        let events = UIHarnessSamples.events(around: .now)
        let deletes = fixture.script.rules.flatMap(\.rounds).flatMap(\.toolCalls).filter { $0.name == "delete_event" }
        #expect(deletes.count == 2)
        for call in deletes {
            let id = call.arguments[string: "id"], title = call.arguments[string: "current_title"]
            #expect(events.contains { $0.id == id && $0.title == title }, "\(call)")
        }
    }

    /// Allow changes covers changes on this Mac, never a delete. The scripted
    /// model says it deleted the event either way; the chat must not.
    @Test(arguments: [ToolPermissionMode.askFirst, .allowChanges])
    func decliningACalendarDeleteKeepsTheEvent(_ mode: ToolPermissionMode) async throws {
        let (chat, services) = try Self.harnessChat()
        chat.setPermissionMode(mode)
        let card = try #require(try await Self.ask("Cancel the dentist appointment", in: chat))
        #expect(card.toolName == "delete_event" && card.effect == .deletes && !card.mayAllowForChat)
        #expect(card.presentation.summary.contains("“Dentist”"))
        #expect(await Self.hasEvent("harness-dentist", in: services), "nothing changes while the card waits")
        #expect(chat.toolApprovals.answer(card.id, with: .decline))
        await chat.waitUntilIdle()

        #expect(await Self.hasEvent("harness-dentist", in: services))
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.declined])
        let answer = try #require(chat.messages.last)
        #expect(answer.content == Self.declined && answer.model == .museGlimmer30B)
        #expect(chat.errorMessage == nil && chat.toolApprovals.pending.isEmpty)
    }

    /// The same request approved, so the test above cannot pass by never deleting.
    @Test func approvingTheDeleteRemovesOnlyThatEvent() async throws {
        let (chat, services) = try Self.harnessChat()
        let card = try #require(try await Self.ask("Cancel the dentist appointment", in: chat))
        #expect(chat.toolApprovals.answer(card.id, with: .approveOnce))
        await chat.waitUntilIdle()
        #expect(await Self.hasEvent("harness-dentist", in: services) == false)
        #expect(await Self.hasEvent("harness-crit", in: services))
        #expect(chat.messages.last?.content == "I removed the event from Calendar.")
    }

    @Test func readOnlyRefusesTheDeleteWithoutAsking() async throws {
        let (chat, services) = try Self.harnessChat()
        chat.setPermissionMode(.readOnly)
        #expect(try await Self.ask("Cancel the dentist appointment", in: chat) == nil)
        #expect(await Self.hasEvent("harness-dentist", in: services))
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.failed])
        #expect(chat.messages.last?.content.contains("deleted") == false)
    }

    /// Muse may ask in its own words first. A typed yes answers Muse; only
    /// the card answers the app.
    @Test func aTypedYesStillNeedsTheCard() async throws {
        let (chat, services) = try Self.harnessChat()
        #expect(try await Self.ask("Cancel my meeting", in: chat) == nil)
        #expect(chat.messages.last?.content.hasPrefix("Which meeting do you mean?") == true)
        #expect(try await Self.ask("The design crit", in: chat) == nil)
        #expect(chat.messages.last?.content.hasPrefix("Do you want me to cancel Design crit?") == true)
        let card = try #require(try await Self.ask("Yes, cancel it", in: chat))
        #expect(card.toolName == "delete_event" && card.presentation.summary.contains("“Design crit”"))
        #expect(chat.toolApprovals.answer(card.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(await Self.hasEvent("harness-crit", in: services))
        #expect(chat.messages.last?.content == Self.declined)
    }

    /// A call the engine cannot read is tried once more, then dropped with
    /// the words that led up to it. It never reaches a card.
    @Test func anUnreadableCallRunsNothing() async throws {
        let (chat, services) = try Self.harnessChat()
        #expect(try await Self.ask("Cancel lunch with Ana", in: chat) == nil)
        #expect(await Self.hasEvent("harness-lunch", in: services))
        #expect(chat.messages.last?.content == "I couldn’t read the proposed tool call, so that step wasn’t run.")
        #expect(chat.errorMessage == nil)
    }
}

/// The thinking level and token cap of each request that reached the engine.
private final class RequestLog: EngineBackend {
    struct Sent: Sendable, Equatable {
        var effort: QwenReasoningEffort?
        var cap: Int
    }

    let fake: FakeEngineBackend
    let sent = Mutex<[Sent]>([])
    let generations = Mutex(0)
    private let queued: Mutex<[FakeEngineScript]>
    var engine: EngineKind { fake.engine }

    init(_ script: FakeEngineScript) {
        fake = FakeEngineBackend(engine: .llamaCpp, defaultScript: script)
        queued = Mutex([])
    }

    init(traits: EngineModelTraits, scripts: [FakeEngineScript]) {
        fake = FakeEngineBackend(engine: .llamaCpp, defaultScript: FakeEngineScript(traits: traits))
        queued = Mutex(scripts)
    }

    func nextScript() -> FakeEngineScript? {
        queued.withLock { scripts in
            scripts.isEmpty ? nil : scripts.removeFirst()
        }
    }

    func load(_ descriptor: EngineModelDescriptor, options: EngineLoadOptions) async throws -> any EngineModel {
        let model = try await fake.load(descriptor, options: options)
        return LoggedModel(base: model, log: self)
    }
}

private struct LoggedModel: EngineModel {
    let base: any EngineModel
    let log: RequestLog
    var descriptor: EngineModelDescriptor { base.descriptor }
    var traits: EngineModelTraits { base.traits }

    func prepare(_ request: EngineRequest) async throws -> EnginePreparedPrompt {
        log.sent.withLock { $0.append(.init(effort: request.reasoningEffort, cap: request.maximumCompletionTokens)) }
        return try await base.prepare(request)
    }

    func generate(_ prepared: EnginePreparedPrompt,
                  onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineCompletion {
        log.generations.withLock { $0 += 1 }
        guard let script = log.nextScript() else {
            return try await base.generate(prepared, onEvent: onEvent)
        }
        let budget = max(0, min(prepared.request.maximumCompletionTokens,
                                traits.maxContext - prepared.promptTokens.count))
        var content = ""
        var reasoning = ""
        var calls: [ParsedToolCall] = []
        var emitted = 0
        for event in script.events.prefix(budget) {
            if emitted == script.holdAfterEvents {
                script.holdReached?.open()
                try await script.holdGate?.wait()
            }
            try Task.checkCancellation()
            switch event {
            case .content(let text): content += text
            case .reasoning(let text): reasoning += text
            case .toolCall(let call): calls.append(call)
            }
            onEvent(event)
            emitted += 1
            await Task.yield()
        }
        try Task.checkCancellation()
        let finish: EngineFinishReason = emitted < script.events.count ? .length
            : (calls.isEmpty ? script.finishReason : .toolCalls)
        return EngineCompletion(
            content: content,
            reasoningContent: reasoning.isEmpty ? nil : reasoning,
            toolCalls: calls,
            finishReason: finish,
            usage: EngineUsage(promptTokens: prepared.promptTokens.count, completionTokens: emitted))
    }

    func unload() async { await base.unload() }
}
