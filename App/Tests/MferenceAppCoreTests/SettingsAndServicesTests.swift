import AVFoundation
import EventKit
import Foundation
import Mference
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Synchronization
import Testing

@Suite struct SettingsTests {
    @Test @MainActor func defaultsFollowTheLockedDecisions() {
        let settings = AppSettings(store: InMemorySettingsStore())
        #expect(settings.idleUnloadMinutes == 10)
        #expect(settings.idleUnloadDelay == .seconds(600))
        #expect(settings.webSearchEnabled == false)
        #expect(settings.offlineMode == false)
        #expect(settings.remindersSyncEnabled == false)
        #expect(settings.defaultModel == .gemma4_12b)
        #expect(settings.thinkingByDefault == true)
        #expect(settings.blockRemoteMailContent == true)
        #expect(settings.hasCompletedFirstRun == false)
    }

    @Test @MainActor func changesPersistToTheStore() {
        let store = InMemorySettingsStore()
        let settings = AppSettings(store: store)
        settings.idleUnloadMinutes = 30
        settings.webSearchEnabled = true
        settings.offlineMode = true
        settings.remindersSyncEnabled = true
        settings.defaultModel = .swiftQwen4
        settings.thinkingByDefault = false
        settings.blockRemoteMailContent = false
        settings.hasCompletedFirstRun = true

        let reopened = AppSettings(store: store)
        #expect(reopened.idleUnloadMinutes == 30)
        #expect(reopened.webSearchEnabled)
        #expect(reopened.offlineMode)
        #expect(reopened.remindersSyncEnabled)
        #expect(reopened.defaultModel == .swiftQwen4)
        #expect(reopened.thinkingByDefault == false)
        #expect(reopened.blockRemoteMailContent == false)
        #expect(reopened.hasCompletedFirstRun)
    }

    @Test @MainActor func unknownStoredValuesFallBackToDefaults() {
        let store = InMemorySettingsStore([AppSettings.Key.defaultModel: "gpt", AppSettings.Key.idleUnloadMinutes: -4])
        let settings = AppSettings(store: store)
        #expect(settings.defaultModel == .gemma4_12b)
        #expect(settings.idleUnloadMinutes == 0)
    }

    @Test @MainActor func offlineModeTurnsWebSearchOff() {
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.webSearchEnabled = true
        #expect(settings.isWebSearchActive)
        settings.offlineMode = true
        #expect(settings.isWebSearchActive == false)
        #expect(settings.allowsNetwork == false)
        // The person's choice is kept for when they go back online.
        #expect(settings.webSearchEnabled)
    }

    @Test @MainActor func offlineChangesAreReportedOnce() {
        let settings = AppSettings(store: InMemorySettingsStore())
        var seen: [Bool] = []
        settings.onOfflineModeChange = { seen.append($0) }
        settings.offlineMode = true
        settings.offlineMode = true
        settings.offlineMode = false
        #expect(seen == [true, false])
    }

    @Test @MainActor func neverMeansNoIdleDelay() {
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.idleUnloadMinutes = 0
        #expect(settings.idleUnloadDelay == nil)
        #expect(AppSettings.idleUnloadChoices.contains(0))
        #expect(AppSettings.idleUnloadChoices.contains(AppSettings.defaultIdleUnloadMinutes))
    }

    @Test @MainActor func thinkingAppliesOnlyToModelsThatThink() {
        let settings = AppSettings(store: InMemorySettingsStore())
        #expect(settings.thinking(for: .gemma4_12b) == false)
        #expect(settings.thinking(for: .swiftQwen4) == true)
        settings.thinkingByDefault = true
        #expect(settings.thinking(for: .gemma4_12b) == true)
        #expect(settings.thinking(for: .maple) == nil)
        settings.thinkingByDefault = false
        #expect(settings.thinking(for: .swiftQwen4) == false)
    }
}

@Suite struct IdleUnloadControlTests {
    @Test func changingTheDelayRestartsARunningWait() async throws {
        let sleeper = TestSleeper()
        let control = IdleUnloadControl(delay: .seconds(600), sleep: sleeper.sleep)
        let wait = Task { try await control.waitForIdleDelay() }
        while sleeper.calls == 0 { await Task.yield() }
        control.setDelay(.seconds(60))
        // The first sleep is abandoned and a new one starts.
        while sleeper.calls < 2 { await Task.yield() }
        sleeper.fire()
        try await wait.value
    }

    @Test func cancellingTheWaitThrows() async {
        let control = IdleUnloadControl(delay: nil)
        let wait = Task { try await control.waitForIdleDelay() }
        wait.cancel()
        await #expect(throws: CancellationError.self) { try await wait.value }
    }

    @Test func settingTheSameDelayDoesNotRestart() async throws {
        let sleeper = TestSleeper()
        let control = IdleUnloadControl(delay: .seconds(600), sleep: sleeper.sleep)
        let wait = Task { try await control.waitForIdleDelay() }
        while sleeper.calls == 0 { await Task.yield() }
        control.setDelay(.seconds(600))
        for _ in 0..<50 { await Task.yield() }
        #expect(sleeper.calls == 1)
        sleeper.fire()
        try await wait.value
    }
}

@Suite struct PermissionsTests {
    @Test func eventKitStatesMap() {
        #expect(LivePermissionBroker.state(EKAuthorizationStatus.notDetermined) == .notDetermined)
        #expect(LivePermissionBroker.state(EKAuthorizationStatus.fullAccess) == .granted)
        #expect(LivePermissionBroker.state(EKAuthorizationStatus.writeOnly) == .needsSystemSettings)
        #expect(LivePermissionBroker.state(EKAuthorizationStatus.denied) == .needsSystemSettings)
        #expect(LivePermissionBroker.state(EKAuthorizationStatus.restricted) == .denied)
    }

    @Test func captureStatesMap() {
        #expect(LivePermissionBroker.state(AVAuthorizationStatus.notDetermined) == .notDetermined)
        #expect(LivePermissionBroker.state(AVAuthorizationStatus.authorized) == .granted)
        #expect(LivePermissionBroker.state(AVAuthorizationStatus.denied) == .needsSystemSettings)
        #expect(LivePermissionBroker.state(AVAuthorizationStatus.restricted) == .denied)
    }

    @Test func automationStatesMap() {
        #expect(LivePermissionBroker.automationState(OSStatus(noErr)) == .granted)
        #expect(LivePermissionBroker.automationState(OSStatus(errAEEventWouldRequireUserConsent)) == .notDetermined)
        #expect(LivePermissionBroker.automationState(OSStatus(procNotFound)) == .notDetermined)
        #expect(LivePermissionBroker.automationState(OSStatus(errAEEventNotPermitted)) == .needsSystemSettings)
    }

    @Test func everyPermissionHasASettingsPaneAndAReason() {
        for permission in AppPermission.allCases {
            let url = LivePermissionBroker.settingsURL(for: permission)
            #expect(url.scheme == "x-apple.systempreferences")
            #expect(url.query?.hasPrefix("Privacy_") == true)
            #expect(!permission.reason.isEmpty)
        }
    }

    @Test func fullDiskAccessProbeReadsAFileOnlyItAllows() throws {
        // A home without the TCC database reads as "not granted", never a prompt.
        let home = FileManager.default.temporaryDirectory.appending(path: "fda-\(UUID().uuidString)")
        #expect(LivePermissionBroker.fullDiskAccessState(homeDirectory: home) == .needsSystemSettings)
        let tcc = home.appending(path: "Library/Application Support/com.apple.TCC")
        try FileManager.default.createDirectory(at: tcc, withIntermediateDirectories: true)
        try Data().write(to: tcc.appending(path: "TCC.db"))
        defer { try? FileManager.default.removeItem(at: home) }
        #expect(LivePermissionBroker.fullDiskAccessState(homeDirectory: home) == .granted)
    }

    /// Records the order of reason, prompt and settings-pane calls.
    final class CallLog: Sendable {
        private let log = Mutex<[String]>([])
        private let states = Mutex<[AppPermission: PermissionState]>([:])
        var calls: [String] { log.withLock { $0 } }
        func record(_ call: String) { log.withLock { $0.append(call) } }
        func set(_ state: PermissionState, _ permission: AppPermission) { states.withLock { $0[permission] = state } }
        func state(_ permission: AppPermission) -> PermissionState { states.withLock { $0[permission] ?? .notDetermined } }

        struct PromptFailed: Error {}

        /// `grant` is what the system prompt leaves; `fails` makes it throw
        /// (the error a temporary or broken store would report).
        func broker(goOn: Bool, grant: PermissionState = .granted, fails: Bool = false) -> LivePermissionBroker {
            LivePermissionBroker(
                presentReason: { permission in
                    self.record("reason:\(permission.rawValue)")
                    return goOn
                },
                system: .init(
                    state: { self.state($0) },
                    prompt: { permission in
                        self.record("prompt:\(permission.rawValue)")
                        if fails { throw PromptFailed() }
                        self.set(grant, permission)
                    },
                    openURL: { url in self.record("open:\(url.query ?? "")") }))
        }
    }

    @Test func aPromptThatChangesNothingNeverLoops() async {
        // The maintainer's Calendar bug: the system prompt neither showed nor
        // settled the state, and the app asked with its reason again and again.
        let log = CallLog()
        let broker = log.broker(goOn: true, grant: .notDetermined)
        #expect(await broker.request(.calendar) == .needsSystemSettings)
        #expect(await broker.request(.calendar) == .needsSystemSettings)
        #expect(await broker.request(.calendar) == .needsSystemSettings)
        #expect(log.calls == ["reason:calendar", "prompt:calendar"], "the reason is shown once per session")
    }

    @Test func aFailingPromptIsReportedNotSwallowed() async {
        let log = CallLog()
        let broker = log.broker(goOn: true, fails: true)
        #expect(await broker.request(.reminders) == .needsSystemSettings)
        #expect(await broker.request(.reminders) == .needsSystemSettings)
        #expect(log.calls == ["reason:reminders", "prompt:reminders"])
    }

    @Test func mailAutomationRecoversAfterMailQuits() async {
        // Granted earlier; Mail quit, so the probe reads undetermined again.
        // The broker must not show the reason again, but must still launch
        // Mail and re-check rather than answer System Settings for good.
        let log = CallLog()
        let broker = log.broker(goOn: true, grant: .granted)
        #expect(await broker.request(.mailAutomation) == .granted)
        log.set(.notDetermined, .mailAutomation)
        #expect(await broker.request(.mailAutomation) == .granted)
        #expect(log.calls == ["reason:mailAutomation", "prompt:mailAutomation", "prompt:mailAutomation"])
    }

    @Test func aDeclinedReasonCanBeAskedAgainLater() async {
        // Declining our own reason is the person's choice, not a failed
        // prompt: a later request may show the reason again.
        let log = CallLog()
        let broker = log.broker(goOn: false)
        #expect(await broker.request(.camera) == .notDetermined)
        #expect(await broker.request(.camera) == .notDetermined)
        #expect(log.calls == ["reason:camera", "reason:camera"])
    }

    @Test func requestsUseOneRetainedEventStore() {
        let box = EventStoreBox()
        let broker = LivePermissionBroker(presentReason: { _ in false }, eventStore: box)
        #expect(broker.eventStore === box.store)
        #expect(broker.eventStore === broker.eventStore)
    }

    @Test func reasonComesBeforeThePrompt() async {
        let log = CallLog()
        let broker = log.broker(goOn: true)
        #expect(await broker.request(.calendar) == .granted)
        #expect(log.calls == ["reason:calendar", "prompt:calendar"])
    }

    @Test func declinedReasonMeansNoPrompt() async {
        let log = CallLog()
        let broker = log.broker(goOn: false)
        #expect(await broker.request(.camera) == .notDetermined)
        #expect(log.calls == ["reason:camera"])
    }

    @Test func decidedPermissionsAreNotAskedAgain() async {
        let log = CallLog()
        log.set(.needsSystemSettings, .calendar)
        let broker = log.broker(goOn: true)
        #expect(await broker.request(.calendar) == .needsSystemSettings)
        #expect(log.calls.isEmpty)
        #expect(await broker.state(of: .reminders) == .notDetermined)
        #expect(log.calls.isEmpty, "reading never shows a reason or a prompt")
    }

    @Test func fullDiskAccessShowsTheReasonThenTheSettingsPane() async {
        let log = CallLog()
        log.set(.needsSystemSettings, .fullDiskAccess)
        let broker = log.broker(goOn: true)
        #expect(await broker.request(.fullDiskAccess) == .needsSystemSettings)
        #expect(log.calls == ["reason:fullDiskAccess", "open:Privacy_AllFiles"])
    }

    @Test func systemAudioGoesThroughTheSpeechSuppliedAccess() async {
        // The live system calls route call audio to SystemAudioAccess and
        // nothing else (no TCC in tests).
        let log = CallLog()
        let access = SystemAudioAccess(state: { log.state(.systemAudio) },
                                       request: {
                                           log.record("tap:systemAudio")
                                           log.set(.granted, .systemAudio)
                                       })
        let broker = LivePermissionBroker(presentReason: { permission in
            log.record("reason:\(permission.rawValue)")
            return true
        }, systemAudio: access)
        #expect(await broker.state(of: .systemAudio) == .notDetermined)
        #expect(await broker.request(.systemAudio) == .granted)
        #expect(log.calls == ["reason:systemAudio", "tap:systemAudio"])
    }

    @Test func unwiredSystemAudioNeverRecordsByAccident() async {
        let broker = LivePermissionBroker(presentReason: { _ in true }, systemAudio: .unavailable)
        #expect(await broker.request(.systemAudio) == .needsSystemSettings)
        #expect(await LivePermissionBroker(presentReason: { _ in true }, systemAudio: .fixed(.granted))
            .state(of: .systemAudio) == .granted)
    }

    @Test func meetingPermissionReasons() {
        #expect(AppPermission.microphone.reason == "To hear you when you dictate or record a meeting.")
        #expect(AppPermission.systemAudio.reason == "To hear the other side of a call while you record a meeting.")
        #expect(LivePermissionBroker.settingsURL(for: .systemAudio).query == "Privacy_ScreenCapture")
    }

    @Test func fakeBrokerAnswersOnlyUndeterminedRequests() async {
        let broker = FakePermissionBroker(states: [.camera: .needsSystemSettings], answers: [.calendar: .denied])
        #expect(await broker.state(of: .calendar) == .notDetermined)
        #expect(await broker.request(.calendar) == .denied)
        #expect(await broker.request(.camera) == .needsSystemSettings)
        #expect(await broker.request(.reminders) == .granted)
        await broker.openSystemSettings(for: .camera)
        #expect(broker.calls.contains(.openSystemSettings(.camera)))
    }
}

@Suite struct AppServicesTests {
    @Test @MainActor func previewWiresFakesAndAnInMemoryStore() async throws {
        let services = AppServices.preview(installed: [.gemma4_12b, .minicpm5_15b])
        let rows = await services.engine.models()
        #expect(rows.count == AppModel.engineModels.count)
        // Previews have no Apple model: chat sees the engine alone.
        #expect(await services.chatEngine.models().contains { $0.model == .apple } == false)
        #expect(rows.first { $0.model == .gemma4_12b }?.availability == .ready)
        #expect(rows.first { $0.model == .gemma4_12b }?.sizeBytes ?? 0 > 0)
        #expect(services.modelContainer.configurations.first?.isStoredInMemoryOnly == true)
        let context = services.modelContainer.mainContext
        context.insert(Conversation(title: "Preview"))
        try context.save()
        #expect(try context.fetchCount(FetchDescriptor<Conversation>()) == 1)
        #expect(services.settings.webSearchEnabled == false)
        _ = try await collect(services.engine.generate(model: .gemma4_12b, turns: hello, options: GenerationOptions()))
    }

    @Test @MainActor func idleSettingDrivesTheEngineControl() async throws {
        let sleeper = TestSleeper()
        let control = IdleUnloadControl(delay: nil, sleep: sleeper.sleep)
        let settings = AppSettings(store: InMemorySettingsStore([AppSettings.Key.idleUnloadMinutes: 0]))
        let journal = FakeEngineJournal()
        let services = AppServices.preview(journal: journal, settings: settings, idleUnload: control)
        #expect(control.delay == nil)
        try await services.engine.load(.gemma4_12b)
        settings.idleUnloadMinutes = 5
        #expect(control.delay == .seconds(300))
        while sleeper.calls == 0 { await Task.yield() }
        sleeper.fire()
        let engine = try #require(services.engine as? EngineService)
        #expect(await waitForStatus(engine) { $0.phase == .empty } != nil)
        #expect(journal.entries.contains(.unloaded(AppModel.gemma4_12b.modelID)))
    }
}
