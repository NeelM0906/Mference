import Foundation
import MferenceAppCore
import Observation
import SwiftData
import Testing

/// Files on or off per chat, kept in memory (Find's role in the app).
@MainActor final class MemoryFiles: ChatFilesProviding {
    var unavailableReason: String?
    private(set) var enabled: [UUID: Bool] = [:]

    var filesUnavailableReason: String? { unavailableReason }
    func filesEnabled(for conversation: UUID) -> Bool { enabled[conversation] ?? false }
    func setFilesEnabled(_ enabled: Bool, for conversation: UUID) { self.enabled[conversation] = enabled }
    func makeFilesToolbox() -> (any ChatToolbox)? { nil }
}

/// Files whose availability changes like Find's (it opens after launch).
@MainActor @Observable final class ObservableFiles: ChatFilesProviding {
    var unavailableReason: String?
    var filesUnavailableReason: String? { unavailableReason }
    func filesEnabled(for conversation: UUID) -> Bool { false }
    func setFilesEnabled(_ enabled: Bool, for conversation: UUID) {}
    func makeFilesToolbox() -> (any ChatToolbox)? { nil }
}

/// An engine whose status stream delivers `statuses` and then ends, and
/// whose model list is `rows`; everything else is a scripted engine's.
final class EndingStatusService: EngineServicing {
    let rows: [ModelOption]
    let statuses: [EngineServiceStatus]
    let inner: ScriptedEngineService

    init(rows: [ModelOption], statuses: [EngineServiceStatus]) {
        self.rows = rows
        self.statuses = statuses
        inner = ScriptedEngineService(options: rows)
    }

    func models() async -> [ModelOption] { rows }
    func refreshCatalog() async {}
    var status: EngineServiceStatus { statuses.last ?? .empty }
    func statusUpdates() -> AsyncStream<EngineServiceStatus> {
        let (stream, continuation) = AsyncStream<EngineServiceStatus>.makeStream()
        for status in statuses { continuation.yield(status) }
        continuation.finish()
        return stream
    }
    func load(_ model: AppModel) async throws { try await inner.load(model) }
    func unload() async throws { try await inner.unload() }
    func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
        inner.generate(model: model, turns: turns, options: options)
    }
    func cancelActiveGeneration() async { await inner.cancelActiveGeneration() }
    func shutdown() async { await inner.shutdown() }
}

/// Issue #6 (owner decision 2026-12-06): a new chat keeps the model last
/// picked and the Files setting; Web stays per chat. Both are saved in
/// settings, and a remembered model that is gone falls back to the default
/// with a note.
@MainActor
@Suite struct NewChatDefaultsTests {
    static func chat(_ service: any EngineServicing, settings: AppSettings,
                     files: MemoryFiles? = MemoryFiles(),
                     tools: (any ChatToolboxProvider)? = StubToolbox()) throws -> ChatViewModel {
        let container = try AppModelContainer.inMemory()
        return ChatViewModel(service: service, store: ConversationStore(container: container),
                             tools: tools, files: files,
                             defaultModel: { settings.defaultModel }, newChatDefaults: settings)
    }

    static func waitForOptions(_ chat: ChatViewModel) async {
        for _ in 0..<500 where chat.option(for: .gemma4_12b)?.availability == .notInstalled(reason: "Looking for models…") {
            await Task.yield()
        }
    }

    @Test func aNewChatKeepsTheLastModelAndFilesButNotWeb() async throws {
        let settings = AppSettings(store: InMemorySettingsStore())
        let service = ScriptedEngineService()
        let chat = try Self.chat(service, settings: settings)
        chat.start()
        await Self.waitForOptions(chat)

        chat.selectModel(.swiftQwen4)
        chat.setFilesEnabled(true)
        chat.setWebEnabled(true)
        chat.draft = "Plan a week in Lisbon"
        chat.send()
        await chat.waitUntilIdle()

        chat.newChat()
        #expect(chat.model == .swiftQwen4, "the model picked last carries over")
        #expect(chat.filesEnabled, "Files carries over")
        #expect(!chat.webEnabled, "Web stays per chat (L7)")
        #expect(chat.modelNote == nil)

        chat.draft = "And Porto?"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.last?.model == .swiftQwen4, "the next send does not swap models")

        chat.setFilesEnabled(false)
        chat.newChat()
        #expect(!chat.filesEnabled, "turning Files off carries over too")
        chat.stopObserving()
    }

    @Test func theChoicesAreSavedInSettings() async throws {
        let store = InMemorySettingsStore()
        let settings = AppSettings(store: store)
        let chat = try Self.chat(ScriptedEngineService(), settings: settings)
        chat.start()
        await Self.waitForOptions(chat)
        chat.selectModel(.minicpm5_15b)
        chat.setFilesEnabled(true)
        chat.stopObserving()

        let reopened = AppSettings(store: store)
        #expect(reopened.lastChatModel == .minicpm5_15b)
        #expect(reopened.filesInNewChats)
        let next = try Self.chat(ScriptedEngineService(), settings: reopened)
        #expect(next.model == .minicpm5_15b, "a relaunch starts on the last model")
        #expect(next.filesEnabled)
    }

    @Test func filesStayOffWhileFindCannotServeThem() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.filesInNewChats: true]))
        let files = MemoryFiles()
        files.unavailableReason = "Turn on Find first"
        let chat = try Self.chat(ScriptedEngineService(), settings: settings, files: files)
        chat.newChat()
        #expect(!chat.filesEnabled)
        #expect(settings.filesInNewChats, "the saved choice is kept for when Find is back")
    }

    @Test func aRememberedModelThatIsGoneFallsBackWithANote() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.lastChatModel: AppModel.swiftQwen4.rawValue]))
        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .swiftQwen4, availability: .notInstalled(reason: "Not installed.")),
        ])
        let chat = try Self.chat(service, settings: settings)
        chat.start()
        for _ in 0..<500 where chat.model != .gemma4_12b { await Task.yield() }
        #expect(chat.model == .gemma4_12b, "falls back to the default once the list says Swift-Qwen4 is gone")
        let note = try #require(chat.modelNote)
        #expect(note.contains("Swift-Qwen4") && note.contains("Gemma"))

        chat.newChat()
        #expect(chat.model == .gemma4_12b)
        #expect(chat.modelNote != nil, "each new chat says why it is not on Swift-Qwen4")

        chat.selectModel(.gemma4_12b)
        #expect(chat.modelNote == nil, "picking a model clears the note")
        chat.newChat()
        #expect(chat.modelNote == nil)
        chat.stopObserving()
    }

    @Test func retiredApplePreferenceMigratesAndPreservesFiles() throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.filesInNewChats: true,
                                                                 AppSettings.Key.lastChatModel: AppModel.apple.rawValue]))
        let chat = try Self.chat(ScriptedEngineService(), settings: settings)
        chat.newChat()
        #expect(chat.model == .gemma4_12b)
        #expect(chat.filesEnabled)
        #expect(settings.filesInNewChats)
    }

    /// Review R1-5: the note says why the model is not used: Apple's model
    /// is not "installed", and an install that cannot be used is still there.
    @Test func theNoteSaysWhyTheModelIsNotUsed() async throws {
        let apple = ChatViewModel.modelGoneNote(.apple, fallback: .gemma4_12b)
        #expect(!apple.contains("installed"))
        #expect(apple.contains("Gemma"))
        #expect(ChatViewModel.modelGoneNote(.swiftQwen4, fallback: .gemma4_12b).contains("isn’t installed"))

        let reason = UnusableInstall.prefix + "it was installed at /a/maple.gturbo, then moved to /b/maple.gturbo."
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.lastChatModel: AppModel.minicpm5_15b.rawValue]))
        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .minicpm5_15b, availability: .notInstalled(reason: reason)),
        ])
        let chat = try Self.chat(service, settings: settings)
        chat.start()
        for _ in 0..<500 where chat.model != .gemma4_12b { await Task.yield() }
        let note = try #require(chat.modelNote)
        #expect(!note.contains("isn’t installed"), "\(note)")
        #expect(note.contains("Settings › Models"), "\(note)")
        chat.stopObserving()
    }

    /// Review R3-6: Find opens after the chat screen is built, so a saved
    /// Files choice takes effect in the new chat once Find is ready.
    @Test func filesComeOnWhenFindOpensAfterLaunch() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.filesInNewChats: true]))
        let files = ObservableFiles()
        files.unavailableReason = "Turn on Find first"
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                 files: files, defaultModel: { settings.defaultModel }, newChatDefaults: settings)
        chat.start()
        #expect(!chat.filesEnabled)
        files.unavailableReason = nil
        for _ in 0..<500 where !chat.filesEnabled { await Task.yield() }
        #expect(chat.filesEnabled, "the saved choice applies once Find is open")
        chat.stopObserving()
    }

    /// Model check 2026-12-08: after a relaunch, Find was on but its index
    /// opened after the chat screen; Files stayed off in the first new chat.
    /// The real Find service, not a double: its index must be observable.
    @Test func filesComeOnWhenTheRealFindOpensAfterLaunch() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.filesInNewChats: true]))
        let folder = try FindTempFolder()
        let findSettings = FindSettings(store: InMemorySettingsStore())
        findSettings.learnOnlyOnPower = false
        findSettings.roots = [folder.url]
        findSettings.enabled = true
        let find = FindService.preview(settings: findSettings)
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                 files: find, defaultModel: { settings.defaultModel }, newChatDefaults: settings)
        chat.start()
        #expect(!chat.filesEnabled, "Find has not opened its index yet")
        await find.start()
        #expect(find.filesUnavailableReason == nil)
        for _ in 0..<500 where !chat.filesEnabled { await Task.yield() }
        #expect(chat.filesEnabled, "the saved choice applies once Find is open")
        chat.stopObserving()
        await find.turnOff()
    }

    /// Review R8-2: Find may open before the chat screen starts following
    /// it; the chat checks again when it starts.
    @Test func filesComeOnWhenFindOpenedBeforeTheChatStarted() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.filesInNewChats: true]))
        let folder = try FindTempFolder()
        let findSettings = FindSettings(store: InMemorySettingsStore())
        findSettings.learnOnlyOnPower = false
        findSettings.roots = [folder.url]
        findSettings.enabled = true
        let find = FindService.preview(settings: findSettings)
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                 files: find, defaultModel: { settings.defaultModel }, newChatDefaults: settings)
        #expect(!chat.filesEnabled, "Find has not opened its index yet")
        await find.start()
        chat.start()
        #expect(chat.filesEnabled, "the saved choice applies once the chat starts")
        chat.stopObserving()
        await find.turnOff()
    }

    /// Review R3-7: a new chat moved off a model it cannot use takes the
    /// Files choice again for the model it lands on.
    @Test func filesFollowTheFallbackModel() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.filesInNewChats: true,
                                                                 AppSettings.Key.lastChatModel: AppModel.apple.rawValue]))
        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .apple, availability: .notInstalled(reason: "Turned off")),
        ])
        let chat = try Self.chat(service, settings: settings)
        #expect(chat.filesEnabled, "Files are available on the replacement model")
        chat.start()
        for _ in 0..<500 where chat.model != .gemma4_12b { await Task.yield() }
        #expect(chat.model == .gemma4_12b)
        #expect(chat.filesEnabled)
        chat.stopObserving()
    }

    @Test func aDefaultChangedInSettingsIsTheNextModel() async throws {
        let settings = AppSettings(store: InMemorySettingsStore())
        let chat = try Self.chat(ScriptedEngineService(), settings: settings)
        chat.start()
        await Self.waitForOptions(chat)
        chat.selectModel(.swiftQwen4)
        settings.defaultModel = .minicpm5_15b
        chat.newChat()
        #expect(chat.model == .minicpm5_15b, "choosing a default in Settings is the latest pick")
        chat.stopObserving()
    }

    /// Codex review on PR 298: before the first model list is read, the
    /// model picked last may be gone; Send waits for the list, so a chat is
    /// never stored on a model that cannot answer.
    @Test func sendWaitsForTheModelList() async throws {
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.lastChatModel: AppModel.swiftQwen4.rawValue]))
        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .swiftQwen4, availability: .notInstalled(reason: "Not installed.")),
        ])
        let chat = try Self.chat(service, settings: settings)
        chat.draft = "Hello"
        chat.start()
        #expect(chat.model == .swiftQwen4, "the list is not read yet")
        #expect(!chat.canSend, "Send waits for the model list")
        chat.send()
        #expect(chat.selectedID == nil, "no chat stored on a model that is gone")
        await chat.waitUntilIdle()
        #expect(service.requests.isEmpty)

        for _ in 0..<500 where chat.model != .gemma4_12b { await Task.yield() }
        #expect(chat.model == .gemma4_12b)
        #expect(chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.last?.model == .gemma4_12b)
        chat.stopObserving()
    }

    /// An empty list or a finished status stream must never lose a draft.
    @Test(arguments: [
        (rows: [ModelOption](), statuses: [EngineServiceStatus.empty]),
        (rows: [ModelOption](), statuses: [EngineServiceStatus(lastLoadFailure: "The model could not be loaded.",
                                                               lastLoadFailureModel: .gemma4_12b)]),
        (rows: [ModelOption(model: .gemma4_12b, availability: .ready)], statuses: [EngineServiceStatus]()),
    ])
    func sendRequiresAnInstalledModelAndKeepsTheDraft(rows: [ModelOption], statuses: [EngineServiceStatus]) async throws {
        let settings = AppSettings(store: InMemorySettingsStore())
        let chat = try Self.chat(EndingStatusService(rows: rows, statuses: statuses), settings: settings)
        chat.draft = "Hello"
        chat.start()
        #expect(!chat.canSend, "the list is not read yet")
        for _ in 0..<2_000 where !chat.canSend { await Task.yield() }
        #expect(chat.canSend == !rows.isEmpty)
        if rows.isEmpty {
            chat.send()
            #expect(chat.draft == "Hello")
            #expect(chat.selectedID == nil)
        }
        chat.stopObserving()
    }

    /// Codex review on PR 298: with the model picked last and the default
    /// both gone, a new chat goes to an installed model (Deep, then Gemma,
    /// then any other), never to a Gemma that is not installed.
    @Test func theFallbackIsAnInstalledModel() async throws {
        func fallback(installed: [AppModel]) async throws -> AppModel {
            let settings = AppSettings(store: InMemorySettingsStore([
                AppSettings.Key.lastChatModel: AppModel.swiftQwen4.rawValue,
                AppSettings.Key.defaultModel: AppModel.gemma4_12b.rawValue,
            ]))
            let rows = AppModel.engineModels.map { model in
                ModelOption(model: model, availability: installed.contains(model)
                            ? .ready : .notInstalled(reason: "Not installed."))
            }
            let chat = try Self.chat(ScriptedEngineService(options: rows), settings: settings)
            chat.start()
            for _ in 0..<500 where chat.model == .swiftQwen4 { await Task.yield() }
            chat.newChat()
            defer { chat.stopObserving() }
            return chat.model
        }
        #expect(try await fallback(installed: [.swiftQwen4, .minicpm5_15b]) == .swiftQwen4, "keep the selected model when available")
        #expect(try await fallback(installed: [.minicpm5_15b]) == .minicpm5_15b, "Gemma is not installed")
        #expect(try await fallback(installed: [.gemma4_12b, .minicpm5_15b]) == .gemma4_12b, "the default first")
        #expect(try await fallback(installed: []) == .gemma4_12b, "nothing usable: as before")
    }

    @Test func withoutSavedDefaultsNewChatsUseTheDefaultModel() async throws {
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                 defaultModel: { .minicpm5_15b })
        chat.start()
        await Self.waitForOptions(chat)
        chat.selectModel(.swiftQwen4)
        chat.newChat()
        #expect(chat.model == .minicpm5_15b)
        chat.stopObserving()
    }
}
