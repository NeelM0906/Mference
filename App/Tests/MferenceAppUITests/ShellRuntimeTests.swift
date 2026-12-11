import Foundation
import MferenceAppCore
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
        let services = AppServices.preview(scripts: [AppModel.quick.modelID: script], updater: FakeUpdaterDriver())
        let runtime = AppRuntime(services: services, web: WebAnswers(settings: services.settings, runtime: nil, legacyStore: InMemorySettingsStore()))
        let engine = services.engine
        let answer = Task {
            for try await _ in engine.generate(model: .quick, turns: [ChatTurn(role: .user, content: "hi")],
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
        let services = AppServices.preview(scripts: [AppModel.quick.modelID: script])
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
        // One `AppServices.live(presentPermissionReason:)` call (written
        // `.live(` as AppRuntime's default argument).
        #expect(text.components(separatedBy: "live(presentPermissionReason:").count - 1 == 1)
    }
}
