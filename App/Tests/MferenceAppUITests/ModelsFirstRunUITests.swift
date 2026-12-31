import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// Issue #9 in the views: picker rows say what each model is for and its
/// size, a load shows a card in the chat, and an install the app cannot use
/// says why in Settings › Models and offers Reinstall.
@MainActor
@Suite struct ModelsFirstRunUITests {
    /// A notification stream that ends immediately must not leave Send disabled.
    private struct QuietEngine: EngineServicing {
        let available: Bool
        var status: EngineServiceStatus { .empty }
        func statusUpdates() -> AsyncStream<EngineServiceStatus> { AsyncStream { $0.finish() } }
        func models() async -> [ModelOption] {
            await Task.yield()
            return [ModelOption(model: .gemma4_12b,
                                availability: available ? .ready : .notInstalled(reason: "Incomplete installation"))]
        }
        func refreshCatalog() async {}
        func load(_ model: AppModel) async throws { Issue.record("First run unexpectedly loaded a model") }
        func unload() async throws {}
        func cancelActiveGeneration() async {}
        func shutdown() async {}
        func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
            GenerationStream { channel in Task { channel.finish() } }
        }
    }

    @Test(arguments: [UInt64(8), 16, 32])
    func pickerWaitsForPhysicalEligibility(_ gib: UInt64) async throws {
        let engine = AppServices.fakeEngine(physicalMemory: gib << 30)
        let chat = ChatViewModel(service: engine,
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        let seat = LiveChatHarness(chat: chat)
        chat.start()
        defer { chat.stopObserving() }
        // Before yielding the main actor, every row is still a placeholder.
        #expect(chat.isReadingFirstModelList)
        #expect(seat.offeredModels == AppModel.engineModels)
        for model in seat.offeredModels {
            let fact = seat.fact(for: model)
            #expect(!fact.opensLibrary && !fact.isPickable)
        }
        await waitUntil { !chat.isReadingFirstModelList }
        for model in seat.offeredModels {
            let floor: UInt64 = [.swiftQwen4, .museGlimmer30B].contains(model) ? 32 : model == .k2Horizon_3_7b ? 8 : 16
            let fact = seat.fact(for: model)
            #expect(fact.isPickable == (gib >= floor))
            #expect(!fact.opensLibrary)
        }
        await engine.shutdown()
    }

    @Test(arguments: [true, false])
    func aQuietEngineStillEndsTheFirstCatalogCheck(available: Bool) async throws {
        let chat = ChatViewModel(service: QuietEngine(available: available),
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        defer { chat.stopObserving() }
        chat.draft = "Draft while checking"
        #expect(chat.isReadingFirstModelList && !chat.canSend)
        await waitUntil { !chat.isReadingFirstModelList }
        #expect(chat.needsFirstModel == !available)
        #expect(chat.canSend == available)
        #expect(chat.draft == "Draft while checking")
    }

    @Test func criticalPressureDoesNotTriggerASecondInstall() async throws {
        let issue = "Memory pressure while loading /Users/example/private"
        let status = EngineServiceStatus(lastLoadFailure: issue, lastLoadFailureModel: .gemma4_12b)
        let service = ScriptedEngineService(options: [ModelOption(model: .gemma4_12b, availability: .ready)],
                                            status: status)
        let settings = AppSettings(store: InMemorySettingsStore())
        let library = ModelLibrary(engine: service, downloads: nil, settings: settings,
                                   memoryFit: MemoryFit(physicalMemory: 16 << 30))
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: settings, downloads: nil)
        let firstRun = OnboardingView(library: model, onFinish: {})
        #expect(firstRun.status.retryID == AppModel.gemma4_12b.modelID)
        #expect(firstRun.status.detail.contains("memory"))
        #expect(!firstRun.status.detail.contains("/Users/"))
        #expect(firstRun.status.readyID == nil)
        #expect(service.requests.isEmpty)
    }

    @Test func firstChatShowsTheDownloadAndRecoveryOptions() async throws {
        let progress = TransferProgress(completedBytes: 1, totalBytes: 4)
        let pico = ModelOption(model: .k2Horizon_3_7b, availability: .notInstalled(reason: "Not installed."))
        #expect(ChatGreetingView.setupText(for: pico.model, state: .notInstalled, option: pico).contains("Download Pico in Models"))
        #expect(ChatGreetingView.setupText(for: .k2Horizon_3_7b, state: .downloading(progress)).contains("Downloading Pico"))
        #expect(ChatGreetingView.setupText(for: .minicpm5_15b, state: .downloading(progress)).contains("25%"))
        #expect(ChatGreetingView.setupText(for: .minicpm5_15b, state: .paused(progress)).contains("Resume"))
        #expect(ChatGreetingView.setupText(for: .minicpm5_15b, state: .downloadFailed("Network")).contains("Retry"))
        let complete = TransferProgress(completedBytes: 4, totalBytes: 4)
        #expect(ChatGreetingView.setupText(for: .minicpm5_15b, state: .downloading(complete)).contains("Checking"))

        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .notInstalled(reason: "Not installed. Download it in Settings > Models.")),
            ModelOption(model: .apple, availability: .ready),
        ])
        let chat = ChatViewModel(service: service,
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        defer { chat.stopObserving() }
        #expect(chat.isReadingFirstModelList)
        await waitUntil { chat.needsFirstModel }
        #expect(!chat.isReadingFirstModelList)
        let library = FixtureModelLibrary()
        let missing = "Not installed. Download it in Settings > Models."
        let gemma = ModelLibraryRow(model: .gemma4_12b, state: .notInstalled(reason: missing),
                                     sizeBytes: 7_381_377_792, isDefault: true, fit: .fits,
                                     availability: .notInstalled(reason: missing))
        library.entries = [LiveModelLibraryModel.entry(gemma)]
        library.defaultModelID = AppModel.gemma4_12b.modelID
        chat.draft = "Help me plan my week"
        let view = ChatView(model: chat).environment(ScreenModels(library: library))
        try HarnessSnapshotTests.render(view, name: "first-chat-recovery",
                                        size: CGSize(width: 760, height: 640))
        #expect(!chat.canSend)
        #expect(chat.model == .gemma4_12b)
        let prompt = ChatGreetingView.setupText(for: chat.model, state: .notInstalled, option: chat.option(for: chat.model))
        #expect(prompt.contains("Download Mezzo in Models"))
        #expect(library.downloads.isEmpty && service.requests.isEmpty)
    }

    @Test func aMacBelowTheMinimumSeesTheLowestMemoryRequirement() async throws {
        let service = AppServices.fakeEngine(installed: [], physicalMemory: 4 << 30)
        let chat = ChatViewModel(service: service,
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        defer { chat.stopObserving() }
        await waitUntil { !chat.isReadingFirstModelList }
        let text = ChatGreetingView.setupText(for: chat.model, state: .notInstalled, option: chat.option(for: chat.model))
        #expect(chat.needsFirstModel && text.contains("8 GB") && !text.contains("Download"))
        await service.shutdown()
    }

    @Test func firstChatPreservesMemoryAndLocalRepairAdvice() {
        let unknown = ChatGreetingView.setupText(for: .gemma4_12b, state: .notInstalled, option: nil)
        #expect(unknown.contains("Models") && !unknown.contains("Download") && !unknown.contains("Mezzo"))

        let limited = ModelOption(model: .gemma4_12b,
                                  availability: .notInstalled(reason: "Needs a Mac with 16 GB of memory or more."),
                                  isMemoryLimited: true)
        let text = ChatGreetingView.setupText(for: .gemma4_12b, state: .notInstalled, option: limited)
        #expect(text.contains("16 GB"))
        #expect(!text.contains("Install Mference"))
        #expect(!text.contains("ownload"))
        let bad = ModelOption(model: .gemma4_12b,
                              availability: .notInstalled(reason: UnusableInstall.prefix + "/Users/example/file"))
        let recovery = ChatGreetingView.setupText(for: .gemma4_12b, state: .notInstalled, option: bad)
        #expect(recovery.contains("Models"))
        #expect(!recovery.contains("/Users/"))
        let interrupted = TransferProgress(completedBytes: 1, totalBytes: 4)
        for state in [ModelEntryState.downloadFailed("/Users/example/file"), .paused(interrupted)] {
            let message = ChatGreetingView.setupText(for: .gemma4_12b, state: state)
            #expect(message.contains("Models") && !message.contains("/Users/"))
        }
    }

    @Test func pickerRowsCarryTheSize() {
        #expect(ModelRow.detailLine(.gemma4_12b, sizeBytes: 0) == AppModel.gemma4_12b.detail)
        let line = ModelRow.detailLine(.swiftQwen4, sizeBytes: 15_000_000_000)
        #expect(line.hasPrefix(AppModel.swiftQwen4.detail + " · "))
        #expect(line.contains("GB"))
        #expect(ModelPicker.footnote.contains("picked last"))
    }

    @Test func theLoadCardNamesTheModelAndSize() {
        let load = ModelLoadProgress(model: .swiftQwen4, sizeBytes: 15_000_000_000, startedAt: .now, expectedSeconds: 45, isMeasured: true)
        let title = ModelLoadCard.title(load)
        #expect(title.hasPrefix("Loading Swift-Qwen4 35B · "))
        let unsized = ModelLoadProgress(model: .gemma4_12b, sizeBytes: 0, startedAt: .now, expectedSeconds: 40, isMeasured: true)
        #expect(ModelLoadCard.title(unsized) == "Loading \(AppModel.gemma4_12b.shortName)")
        #expect(ModelLoadCard.detail(waiting: true).contains("sends as soon as it is ready"))
        #expect(ModelLoadCard.detail(waiting: false).contains("You can write now"))
    }

    /// Model check 2026-12-08: the load card covered the last answer's
    /// Copy/Regenerate row. Review R7-1: anchoring every size change to the
    /// bottom moved what a person scrolled up to read. So the list follows
    /// its bottom only when something appears above the composer, and only
    /// if it was at the bottom already.
    @Test func theListFollowsItsBottomOnlyWhenItWasThere() async throws {
        #expect(MessageList.isAtBottom(offsetY: 600, visibleHeight: 400, contentHeight: 1000))
        #expect(MessageList.isAtBottom(offsetY: 590, visibleHeight: 400, contentHeight: 1000), "a few points short counts")
        // Review R8-1: scrollTo(.bottom) rests with the list's bottom padding
        // below the fold, and an error line or a rewrap can add a row.
        #expect(MessageList.isAtBottom(offsetY: 576, visibleHeight: 400, contentHeight: 1000), "the resting position")
        #expect(MessageList.isAtBottom(offsetY: 540, visibleHeight: 400, contentHeight: 1000), "one row added since")
        #expect(!MessageList.isAtBottom(offsetY: 480, visibleHeight: 400, contentHeight: 1000), "scrolled up past the last row")
        #expect(!MessageList.isAtBottom(offsetY: 200, visibleHeight: 400, contentHeight: 1000), "scrolled up to read")
        #expect(MessageList.isAtBottom(offsetY: 0, visibleHeight: 400, contentHeight: 300), "content shorter than the view")
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service,
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        let none = MessageList.aboveComposer(chat)
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: chat.model))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad != nil)
        #expect(MessageList.aboveComposer(chat) != none, "the load card appearing is a change the list follows")
        service.setStatus(EngineServiceStatus(phase: .ready, residentModel: chat.model))
        chat.stopObserving()
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func theLoadCardRenders(colorScheme: ColorScheme) throws {
        let load = ModelLoadProgress(model: .swiftQwen4, sizeBytes: 15_000_000_000, startedAt: .now, expectedSeconds: 45, isMeasured: true)
        let chat = ChatViewModel(service: ScriptedEngineService(),
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        try Snapshot.render(ModelLoadCard(model: chat, load: load).padding(MFSpacing.l),
                            name: "chat-model-load-card", framing: .centered(width: 720), colorScheme: colorScheme)
    }

    /// Review R4-1: new chats start on the model picked last, so Settings
    /// no longer says the default is "used for new chats".
    @Test func theDefaultModelRowSaysWhatItIsUsedFor() {
        let subtitle = ModelLibraryView.defaultModelSubtitle
        #expect(!subtitle.hasPrefix("Used for new chats"))
        #expect(subtitle.contains("mail drafts") && subtitle.contains("picked last"))
    }

    @Test func theCardSaysGemmaIsWaitingBehindTheLoad() {
        #expect(ModelLoadCard.detail(waiting: true, behind: .gemma4_12b).contains("\(AppModel.gemma4_12b.shortName) answers once this load ends"))
        #expect(ModelLoadCard.detail(waiting: true, behind: nil).contains("Your message sends"))
    }

    @Test func anUnusableFileKeepsItsReason() {
        let reason = UnusableInstall.prefix + "Gemma could not be verified."
        let row = ModelLibraryRow(model: .gemma4_12b, state: .notInstalled(reason: reason), sizeBytes: 0, isDefault: false,
                                  fit: .fits, availability: .notInstalled(reason: reason))
        let entry = LiveModelLibraryModel.entry(row)
        #expect(entry.unusableReason == reason)
        let plain = ModelLibraryRow(model: .gemma4_12b, state: .notInstalled(reason: "Not installed."), sizeBytes: 0,
                                    isDefault: false, fit: .fits, availability: .notInstalled(reason: "Not installed."))
        #expect(LiveModelLibraryModel.entry(plain).unusableReason == nil)
    }
}
