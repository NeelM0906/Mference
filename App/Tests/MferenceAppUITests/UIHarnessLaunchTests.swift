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

    @Test func harnessModeBuildsTheRuntimeOverFakeServices() {
        let runtime = AppRuntime.launch(mode: .uiHarness(fixture: Self.defaultFixture))
        #expect(runtime.services.engine is ScriptedEngineService)
        #expect(runtime.web is UIHarnessWebAnswers)
        // Chat and every screen share the one scripted engine.
        let chatEngine = runtime.chat.service as AnyObject
        let servicesEngine = runtime.services.engine as AnyObject
        #expect(ObjectIdentifier(chatEngine) == ObjectIdentifier(servicesEngine))
    }

    @Test func harnessDefaultsFollowTheFixture() throws {
        #expect(AppRuntime.shellOnboardingKey == ShellModel.onboardingKey)
        let defaults = try #require(UserDefaults(suiteName: "ui-harness-launch-test-\(UUID().uuidString)"))
        AppRuntime.prepareHarnessDefaults(mode: .live, defaults: defaults)
        #expect(defaults.object(forKey: AppRuntime.shellOnboardingKey) == nil, "live launches write nothing")
        AppRuntime.prepareHarnessDefaults(mode: .uiHarness(fixture: Self.defaultFixture), defaults: defaults)
        #expect(defaults.bool(forKey: AppRuntime.shellOnboardingKey))
        #expect(ShellModel(defaults: defaults).needsOnboarding(hasLibrary: true) == false)
    }
}
