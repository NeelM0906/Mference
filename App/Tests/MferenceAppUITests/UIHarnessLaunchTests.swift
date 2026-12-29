import Foundation
import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

/// The app's launch switch: the UI harness runtime is built only from the
/// harness mode, over the scripted engine, and sets the shell's first run
/// from its fixture.
@Suite struct UIHarnessLaunchTests {
    static let defaultFixture = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "Fixtures/UIHarness/default")

    static let harnessBundle = UIHarness.bundleIdentifier + ".0123abcd"

    @Test(arguments: ["models-firstrun", "models-missing", "models-limited", "empty"])
    func firstRunReflectsTheFixtureWithoutTransferringWeights(name: String) async throws {
        let directory = Self.defaultFixture.deletingLastPathComponent().appending(path: name)
        let runtime = try AppRuntime.harness(fixture: directory)
        let services = runtime.services
        let screens = try #require(runtime.screenModels.library)
        let expectedMemory = UInt64(name == "models-limited" ? 8 : 64) << 30
        #expect(screens.machine.physicalMemoryBytes == expectedMemory)
        let options = await services.engine.models()
        #expect(options.map(\.model) == AppModel.engineModels)
        if name == "models-limited" {
            for option in options {
                let limited = option.model != .k2Horizon_3_7b
                #expect(option.isMemoryLimited == limited)
                #expect(LiveChatMapping.fact(option).opensLibrary == !limited)
            }
        } else {
            #expect(!options.contains { $0.isMemoryLimited })
        }
        let library = ModelLibrary(engine: services.engine, downloads: services.downloads,
                                   imageDownloads: services.imageDownloads,
                                   settings: services.settings, memoryFit: MemoryFit(physicalMemory: expectedMemory))
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: services.settings, downloads: services.downloads,
                                          freeDisk: { 500_000_000_000 })
        let view = OnboardingView(library: model, onFinish: {})
        #expect(model.defaultModelID == AppModel.gemma4_12b.modelID)
        if name == "models-firstrun" {
            #expect(view.finishTitle == "Start chatting")
            #expect(view.status.readyID == AppModel.gemma4_12b.modelID)
            #expect(!view.status.detail.contains("restore"))
        } else {
            #expect(view.finishTitle == "Open Mference")
            #expect(view.status.readyID == nil)
            #expect(view.status.detail.contains("downloads once"))
            if name == "models-limited" {
                #expect(view.status.downloadID == AppModel.k2Horizon_3_7b.modelID)
            }
        }
        view.finish()
        for current in AppModel.engineModels {
            let state = await services.downloads?.state(of: current)
            #expect(state == .notStarted)
        }
        #expect(services.engine.status.residentModel == nil)
        await runtime.shutdown()
    }

    @Test func harnessModeBuildsTheRuntimeOverFakeServices() async throws {
        let runtime = try AppRuntime.harness(fixture: Self.defaultFixture)
        #expect(runtime.services.engine is ScriptedEngineService)
        #expect(runtime.web is UIHarnessWebAnswers)
        // Chat and every screen share the one scripted engine.
        let chatEngine = runtime.chat.service as AnyObject
        let servicesEngine = runtime.services.engine as AnyObject
        #expect(ObjectIdentifier(chatEngine) == ObjectIdentifier(servicesEngine))
        await runtime.shutdown()
    }

    /// A chat in the Muse fixture starts on Muse, with no Thinking choice to
    /// make and Web search still waiting for consent.
    @Test func theMuseFixtureOpensOnMuse() async throws {
        let directory = Self.defaultFixture.deletingLastPathComponent().appending(path: "muse")
        let runtime = try AppRuntime.harness(fixture: directory)
        let chat = runtime.chat
        chat.start()
        #expect(await eventually { !chat.isReadingFirstModelList })
        let seat = LiveChatHarness(chat: chat)
        #expect(seat.currentModel == .museGlimmer30B && seat.thinkingChoices.isEmpty)
        #expect(seat.offeredModels == AppModel.engineModels)
        #expect(seat.fact(for: .museGlimmer30B) == .onThisMac)
        #expect(runtime.web.needsWebConsent)
        await runtime.shutdown()
    }

    @Test func harnessDefaultsFollowTheFixture() throws {
        #expect(AppRuntime.shellOnboardingKey == ShellModel.onboardingKey)
        let suite = "ui-harness-launch-test-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        AppRuntime.prepareHarnessDefaults(mode: .live, defaults: defaults, bundleIdentifier: Self.harnessBundle)
        #expect(defaults.object(forKey: AppRuntime.shellOnboardingKey) == nil, "live launches write nothing")
        AppRuntime.prepareHarnessDefaults(mode: .uiHarness(fixture: Self.defaultFixture), defaults: defaults,
                                          bundleIdentifier: "ai.mference.app")
        #expect(defaults.object(forKey: AppRuntime.shellOnboardingKey) == nil, "only a harness bundle writes")
        AppRuntime.prepareHarnessDefaults(mode: .uiHarness(fixture: Self.defaultFixture), defaults: defaults,
                                          bundleIdentifier: Self.harnessBundle)
        #expect(defaults.object(forKey: AppRuntime.shellOnboardingKey) as? Bool == true)
        #expect(ShellModel(defaults: defaults).needsOnboarding(hasLibrary: true) == false)

        // A fixture with first run left to do sets the flag back.
        let fixture = FileManager.default.temporaryDirectory.appending(path: "ui-harness-first-run-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: fixture) }
        try Data(#"{"firstRunDone": false}"#.utf8).write(to: fixture.appending(path: "harness.json"))
        AppRuntime.prepareHarnessDefaults(mode: .uiHarness(fixture: fixture), defaults: defaults,
                                          bundleIdentifier: Self.harnessBundle)
        #expect(defaults.object(forKey: AppRuntime.shellOnboardingKey) as? Bool == false)
        #expect(ShellModel(defaults: defaults).needsOnboarding(hasLibrary: true))
    }

    /// R1-1, R2-2: the harness bundle never runs live, and harness mode
    /// runs only in a harness bundle.
    @Test func theHarnessBundleRefusesALiveLaunch() {
        #expect(AppRuntime.launchRefusal(mode: .live, bundleIdentifier: UIHarness.bundleIdentifier) != nil)
        #expect(AppRuntime.launchRefusal(mode: .uiHarness(fixture: Self.defaultFixture),
                                         bundleIdentifier: UIHarness.bundleIdentifier) == nil)
        // Harness mode only in a harness bundle.
        #expect(AppRuntime.launchRefusal(mode: .uiHarness(fixture: Self.defaultFixture),
                                         bundleIdentifier: "ai.mference.app") != nil)
        #expect(AppRuntime.launchRefusal(mode: .uiHarness(fixture: Self.defaultFixture),
                                         bundleIdentifier: nil) != nil)
        #expect(AppRuntime.launchRefusal(mode: .live, bundleIdentifier: UIHarness.bundleIdentifier + ".1a2b3c4d") != nil)
        #expect(AppRuntime.launchRefusal(mode: .live, bundleIdentifier: "ai.mference.app") == nil)
        #expect(AppRuntime.launchRefusal(mode: .live, bundleIdentifier: "ai.mference.app.uiharnessx") == nil)
        #expect(AppRuntime.launchRefusal(mode: .live, bundleIdentifier: nil) == nil)
    }

    /// R3-6: the harness never takes the owner's ⌥Space from the real app.
    @Test func theHarnessTakesNoGlobalShortcuts() {
        #expect(AppRuntime.installsGlobalShortcuts(mode: .live))
        #expect(!AppRuntime.installsGlobalShortcuts(mode: .uiHarness(fixture: Self.defaultFixture)))
    }

    /// A fixture that does not load is an error the caller sees.
    @Test func aBrokenFixtureIsAnError() {
        #expect(throws: UIHarness.FixtureError.self) {
            try AppRuntime.harness(fixture: URL(filePath: "/nonexistent/ui-harness-fixture"))
        }
    }
}
