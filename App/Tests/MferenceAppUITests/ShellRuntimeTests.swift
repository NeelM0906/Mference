import Foundation
@testable import MferenceAppCore
import SwiftData
import MferenceEngine
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

/// The app builds exactly one engine (one composition root): two engine
/// hosts could each hold a model and break the one-model rule.
@Suite struct ShellRuntimeTests {
    @Test func chatAndScreensShareTheOneEngine() {
        let services = AppServices.preview()
        let runtime = AppRuntime(services: services, web: WebAnswers(settings: services.settings, runtime: nil, legacyStore: InMemorySettingsStore()))
        #expect(runtime.services === services)
        // `ObjectIdentifier`s, not `===` on two `AnyObject`s: Swift 6.3's
        // SILGen crashes on the reabstraction thunk `#expect` builds for that.
        // Both sides stay bound while compared, so neither box can be freed
        // and its address reused by the other.
        let chatEngine = runtime.chat.service as AnyObject
        let servicesEngine = services.engine as AnyObject
        #expect(ObjectIdentifier(chatEngine) == ObjectIdentifier(servicesEngine))
        #expect(runtime.screenModels.library != nil && runtime.screenModels.memory != nil
                && runtime.screenModels.settings != nil)
    }

    /// The app's chat offers the change tools (harness D1) from launch.
    @MainActor
    @Test func theChatOffersTheChangeTools() {
        let services = AppServices.preview()
        let runtime = AppRuntime(services: services, web: WebAnswers(settings: services.settings, runtime: nil, legacyStore: InMemorySettingsStore()))
        let names = Set(runtime.chat.settingsRegistry().plugins.flatMap(\.tools).map(\.name))
        #expect(names.isSuperset(of: ["create_event", "add_reminder", "create_note", "draft_mail"]))
    }

    /// Quitting while an update's relaunch waits for an answer: the quit
    /// steps stop the answer, and that must not set the relaunch off.
    @MainActor
    @Test func quitDropsAWaitingUpdateRelaunch() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let script = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                      holdReached: reached, holdGate: gate)
        let services = AppServices.preview(scripts: [AppModel.gemma4_12b.modelID: script], updater: FakeUpdaterDriver())
        let runtime = AppRuntime(services: services, web: WebAnswers(settings: services.settings, runtime: nil, legacyStore: InMemorySettingsStore()))
        let engine = services.engine
        let answer = Task {
            for try await _ in engine.generate(model: .gemma4_12b, turns: [ChatTurn(role: .user, content: "hi")],
                                               options: GenerationOptions()) {}
        }
        try await reached.wait()
        var installed = false
        #expect(services.updates.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })

        await runtime.shutdown()
        gate.open()
        _ = try? await answer.value
        services.updates.recheckPendingInstall()
        services.updates.installNow()
        #expect(!installed && services.updates.pendingInstall == nil)
    }

    /// Quitting during an answer stops it, and waits for it to end, before
    /// the web tools and the engine shut down: a tool call cannot restart
    /// SearXNG, nor the answer keep writing, mid-quit (review R5-2).
    @MainActor
    @Test func quitStopsTheAnswerBeforeWebAndEngine() async throws {
        @MainActor final class Probe {
            var chat: ChatViewModel?
            var generatingWhenWebStopped: Bool?
        }
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let script = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                      holdReached: reached, holdGate: gate)
        let services = AppServices.preview(scripts: [AppModel.gemma4_12b.modelID: script])
        let probe = Probe()
        let runtime = AppRuntime(services: services,
                                 web: WebAnswers(settings: services.settings, runtime: nil,
                                                 legacyStore: InMemorySettingsStore()),
                                 shutDownWeb: { probe.generatingWhenWebStopped = probe.chat?.isGenerating })
        probe.chat = runtime.chat
        runtime.chat.draft = "hi"
        runtime.chat.send()
        try await reached.wait()
        #expect(runtime.chat.isGenerating)

        await runtime.shutdown()
        gate.open()
        #expect(probe.generatingWhenWebStopped == false)
        #expect(!runtime.chat.isGenerating)
    }

    /// A previous install had Web and scheduled checks enabled, then went
    /// offline. Its last optional model is no longer on this Mac.
    @MainActor
    @Test func offlineUpgradeCanContinueAnOldChatOnBundledGemma() async throws {
        let saved = InMemorySettingsStore([
            AppSettings.Key.offlineMode: true,
            AppSettings.Key.webSearchEnabled: true,
            AppSettings.Key.automaticUpdateChecks: true,
            AppSettings.Key.automaticUpdateDownloads: true,
            AppSettings.Key.defaultModel: AppModel.swiftQwen4.rawValue,
            AppSettings.Key.lastChatModel: AppModel.swiftQwen4.rawValue,
        ])
        let settings = AppSettings(store: saved)
        let driver = FakeUpdaterDriver()
        let engine = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .swiftQwen4, availability: .notInstalled(reason: "Missing table.")),
        ])
        // Both releases use V5. Reopen the same store with the app's launch migration.
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: "Mference.store")
        let oldID: UUID
        do {
            let store = ConversationStore(container: try AppModelContainer.make(at: file))
            let old = try store.createConversation(model: .swiftQwen4, webEnabled: true)
            oldID = old.id
            try store.append(to: old, role: .user, content: "What colour is the folder?")
            try store.append(to: old, role: .assistant, content: "Blue.", model: .swiftQwen4)
            var record = ChatRecord()
            record.prepare(base: "Base", tools: nil, memory: "Former fact", context: [], date: "Today", anchor: 0)
            record.summarize("Obsolete summary", through: 1)
            try store.update(old) { $0.recordJSON = record.saved }
        }
        let container = try AppServices.openStore(at: file)
        let reopened = ConversationStore(context: ModelContext(container))
        let old = try #require(try reopened.conversation(id: oldID))
        #expect(old.model == .swiftQwen4 && old.webEnabled)
        let data = try #require(old.recordJSON)
        let record = try JSONDecoder().decode(ChatRecord.self, from: data)
        #expect(record.summary == nil && record.rewrites.contains(ChatRecord.memoryChanged))
        let services = AppServices(engine: engine, settings: settings, permissions: FakePermissionBroker(),
                                   modelContainer: container, updater: driver)
        let web = WebAnswers(settings: settings, runtime: nil, legacyStore: InMemorySettingsStore())
        let runtime = AppRuntime(services: services, web: web)
        #expect(driver.startCount == 1 && driver.checkCount == 0)
        #expect(driver.events?.updaterMayCheck(userInitiated: false) == false)
        services.updates.checkNow()
        #expect(driver.checkCount == 0)

        let chat = runtime.chat
        chat.start()
        await waitUntil("the first offline catalog") { !chat.isReadingFirstModelList }
        #expect(chat.model == .gemma4_12b && !chat.webEnabled)
        chat.select(old.id)
        chat.draft = "Repeat the colour."
        chat.send()
        #expect(!chat.canSend && chat.draft == "Repeat the colour.")
        #expect(engine.requests.isEmpty)
        #expect(chat.webEnabled && chat.webBlockedReason != nil)
        let seat = LiveChatHarness(chat: chat)
        seat.selectModel(.gemma4_12b)
        #expect(chat.canSend && chat.draft == "Repeat the colour.")
        chat.send()
        await chat.waitUntilIdle()
        #expect(engine.requests.last?.model == .gemma4_12b)
        let names = engine.requests.flatMap { $0.options.tools.map(\.name) }
        #expect(!names.contains("web_search") && !names.contains("open_page"))
        #expect(chat.messages.first { $0.role == .assistant }?.model == .swiftQwen4)
        #expect(chat.messages.last?.model == .gemma4_12b)
        #expect(AppSettings(store: saved).lastChatModel == .gemma4_12b)
        #expect(driver.checkCount == 0)
        await runtime.shutdown()
        let savedChat = ConversationStore(context: ModelContext(container))
        let continued = try #require(try savedChat.conversation(id: oldID))
        #expect(continued.model == .gemma4_12b)
        #expect(continued.orderedMessages.filter { $0.role == .assistant }.compactMap(\.model) == [.swiftQwen4, .gemma4_12b])
    }

    /// The app target builds its engine only through `AppServices.live()`.
    @Test func appSourcesCreateNoOtherEngine() throws {
        let macSources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/MferenceMac")
        let files = try FileManager.default.contentsOfDirectory(at: macSources, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "swift" }
        let text = try files.map { try String(contentsOf: $0, encoding: .utf8) }.joined(separator: "\n")
        #expect(!text.contains("EngineService.live("), "the app must not build a second EngineService")
        #expect(!text.contains("EngineHost("), "the app must not build an engine host of its own")
        // One `AppServices.live(presentPermissionReason:)` call.
        #expect(text.components(separatedBy: "live(presentPermissionReason:").count - 1 == 1)
    }
}
