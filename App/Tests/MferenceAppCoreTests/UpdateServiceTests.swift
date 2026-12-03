import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// App/docs/UPDATES.md section 7: `UpdateService` over a fake Sparkle
/// driver. Nothing starts Sparkle or reaches the network.
@MainActor
@Suite struct UpdateServiceTests {
    /// A service whose busy check returns `holds`, polling off (tests re-ask).
    @MainActor
    final class Harness {
        let store = InMemorySettingsStore()
        let settings: AppSettings
        let driver = FakeUpdaterDriver()
        var holds: [UpdateHold] = []
        var service: UpdateService!

        init(pollInterval: Duration? = nil, configure: (AppSettings) -> Void = { _ in }) {
            settings = AppSettings(store: store)
            configure(settings)
            service = UpdateService(driver: driver, settings: settings,
                                    activity: { [unowned self] in self.holds }, pollInterval: pollInterval)
            service.start()
        }
    }

    @Test func startsOnceWithThePersonsChoicesAndChecksNothing() {
        let off = Harness()
        #expect(off.driver.startCount == 1 && off.driver.checkCount == 0)
        #expect(!off.driver.automaticallyChecksForUpdates && !off.driver.automaticallyDownloadsUpdates,
                "automatic checks stay off until the person chooses")
        #expect(!off.service.hasAnsweredAutomaticChecks)
        off.service.start()
        #expect(off.driver.startCount == 1, "started once")

        let on = Harness { $0.automaticUpdateChecks = true; $0.automaticUpdateDownloads = true }
        #expect(on.driver.automaticallyChecksForUpdates && on.driver.automaticallyDownloadsUpdates)
        #expect(on.service.status == .idle)
    }

    @Test func firstRunChoicePersists() {
        let harness = Harness()
        harness.service.answerAutomaticChecks(true)
        #expect(harness.driver.automaticallyChecksForUpdates)
        let reopened = AppSettings(store: harness.store)
        #expect(reopened.automaticUpdateChecks && reopened.hasAnsweredUpdateChecks)
        // The next launch hands the stored choice to the updater.
        let driver = FakeUpdaterDriver()
        let next = UpdateService(driver: driver, settings: reopened, pollInterval: nil)
        next.start()
        #expect(driver.automaticallyChecksForUpdates && next.hasAnsweredAutomaticChecks)

        harness.service.answerAutomaticChecks(false)
        #expect(!harness.driver.automaticallyChecksForUpdates)
        #expect(!AppSettings(store: harness.store).automaticUpdateChecks)
        #expect(AppSettings(store: harness.store).hasAnsweredUpdateChecks, "a no is an answer too")
    }

    @Test func offlineModeBlocksChecks() {
        let harness = Harness { $0.automaticUpdateChecks = true }
        harness.settings.offlineMode = true
        #expect(harness.service.checkBlockedReason == UpdateService.offlineReason)
        harness.service.checkNow()
        #expect(harness.driver.checkCount == 0, "Check Now does nothing offline")
        #expect(!harness.service.updaterMayCheck(userInitiated: false), "scheduled checks are refused")
        #expect(!harness.service.updaterMayCheck(userInitiated: true))

        harness.settings.offlineMode = false
        #expect(harness.service.checkBlockedReason == nil)
        #expect(harness.service.updaterMayCheck(userInitiated: false))
        harness.service.checkNow()
        #expect(harness.driver.checkCount == 1 && harness.service.status == .checking)
    }

    @Test func aCopyThatCannotUpdateSaysWhy() {
        let settings = AppSettings(store: InMemorySettingsStore())
        let service = UpdateService(driver: UnavailableUpdaterDriver(), settings: settings, pollInterval: nil)
        service.start()
        let reason = UpdaterUnavailable.notASignedRelease.reason
        #expect(service.status == .unavailable(reason))
        #expect(service.checkBlockedReason == reason)

        let driver = FakeUpdaterDriver(startError: UpdaterUnavailable(reason: "No key."))
        let failing = UpdateService(driver: driver, settings: settings, pollInterval: nil)
        failing.start()
        failing.checkNow()
        #expect(failing.status == .unavailable("No key.") && driver.checkCount == 0)
    }

    @Test func channelsFollowTheBetaToggle() {
        let harness = Harness()
        #expect(harness.service.updaterAllowedChannels().isEmpty)
        harness.service.includesBetaUpdates = true
        #expect(harness.service.updaterAllowedChannels() == ["beta"])
        #expect(AppSettings(store: harness.store).betaUpdates)
        harness.service.includesBetaUpdates = false
        #expect(harness.service.updaterAllowedChannels().isEmpty)
    }

    @Test func checkResultsReachTheStatus() {
        let harness = Harness()
        harness.service.checkNow()
        harness.service.updaterDidNotFindUpdate()
        #expect(harness.service.status == .upToDate)
        let checked = Date(timeIntervalSince1970: 1_800_000_000)
        harness.driver.lastUpdateCheckDate = checked
        harness.service.updaterDidFinishCycle()
        #expect(harness.service.lastCheck == checked)
        harness.service.updaterDidFindUpdate(version: "0.3.1")
        #expect(harness.service.status == .available(version: "0.3.1"))
        harness.service.updaterDidFail("The appcast could not be read.")
        #expect(harness.service.status == .failed("The appcast could not be read."))
        harness.service.checkNow()
        harness.service.updaterDidFinishCycle()
        #expect(harness.service.status == .idle, "a check that ended quietly leaves Checking")
    }

    @Test func relaunchWaitsForRunningWorkAndProceedsAfter() {
        let harness = Harness()
        var installed = 0
        harness.holds = [.generating, .installingModel]
        #expect(harness.service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed += 1 })
        #expect(harness.service.pendingInstall == PendingUpdate(version: "0.3.1",
                                                                 waitingFor: [.generating, .installingModel]))
        #expect(harness.service.pendingInstall?.message
                == "Mference 0.3.1 installs when an answer and a model download finish.")

        harness.holds = [.recording]
        harness.service.recheckPendingInstall()
        #expect(installed == 0)
        #expect(harness.service.pendingInstall?.waitingFor == [.recording])
        #expect(harness.service.pendingInstall?.message == "Mference 0.3.1 installs when a recording finishes.")

        harness.holds = []
        harness.service.recheckPendingInstall()
        #expect(installed == 1 && harness.service.pendingInstall == nil)
        harness.service.recheckPendingInstall()
        harness.service.installNow()
        #expect(installed == 1, "the relaunch runs once")
    }

    @Test func nothingRunningRelaunchesAtOnce() {
        let harness = Harness()
        var installed = false
        #expect(!harness.service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        #expect(!installed, "Sparkle relaunches itself when not postponed")
        #expect(harness.service.pendingInstall == nil)
    }

    @Test func installNowAndLater() {
        let harness = Harness()
        harness.holds = [.generating]
        var installed = 0
        _ = harness.service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed += 1 }
        // Later only hides the notice: the relaunch still waits for the
        // answer, and nothing promises an install at quit.
        harness.service.installLater()
        #expect(harness.service.pendingInstall?.noticeDismissed == true)
        #expect(harness.service.pendingInstall?.installsAtQuit == false)
        #expect(harness.service.pendingInstall?.message == "Mference 0.3.1 installs when an answer finishes.")
        #expect(installed == 0)
        harness.holds = []
        harness.service.recheckPendingInstall()
        #expect(installed == 1 && harness.service.pendingInstall == nil, "Later still relaunches once work ends")

        harness.holds = [.recording]
        _ = harness.service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed += 1 }
        harness.service.installNow()
        #expect(installed == 2 && harness.service.pendingInstall == nil)

        // An automatically downloaded update installs at quit; Install Now
        // asks Sparkle to show it, ready to install, in its own window.
        harness.service.updaterWillInstallOnQuit(version: "0.3.2")
        #expect(harness.service.pendingInstall == PendingUpdate(version: "0.3.2", waitingFor: [], installsAtQuit: true))
        let checks = harness.driver.checkCount
        harness.service.installNow()
        #expect(harness.driver.checkCount == checks + 1)
        #expect(harness.service.pendingInstall?.installsAtQuit == true, "still installs at quit until Sparkle does")
    }

    /// Quitting while a relaunch waits never relaunches: the first quit step
    /// drops the wait, so the engine stopping cannot look like work ending.
    @Test func quitDropsAWaitingRelaunch() async throws {
        let harness = Harness(pollInterval: .milliseconds(5))
        harness.holds = [.generating]
        let service = harness.service!
        var installed = false
        #expect(service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        service.shutdown()
        #expect(service.pendingInstall == nil)
        harness.holds = []
        try await Task.sleep(for: .milliseconds(50))
        service.recheckPendingInstall()
        service.installNow()
        #expect(!installed)
        // Nothing is postponed or recorded after the quit began.
        harness.holds = [.generating]
        #expect(service.updaterShouldPostponeRelaunch(version: "0.3.2") { installed = true }, "held, never run")
        service.updaterWillInstallOnQuit(version: "0.3.2")
        #expect(service.pendingInstall == nil)
    }

    /// While Sparkle's session is open (a found update in its window, a
    /// postponed relaunch), a check only brings its window forward and no
    /// cycle ends (SPUUpdater.h: `canCheckForUpdates` stays true then; the
    /// session is what tells): the status must not stick at "checking".
    @Test func checkDuringAnOpenSessionDoesNotStick() {
        let harness = Harness()
        harness.service.updaterDidFindUpdate(version: "0.3.1")
        harness.driver.sessionInProgress = true
        harness.service.checkNow()
        #expect(harness.driver.checkCount == 1, "Sparkle's window comes forward")
        #expect(harness.service.status == .available(version: "0.3.1"))

        harness.driver.sessionInProgress = false
        harness.service.updaterDidFinishCycle()
        #expect(harness.service.status == .idle, "dismissed or skipped: no longer offered")
        harness.service.checkNow()
        #expect(harness.service.status == .checking)
    }

    /// A session that ends (an install error, the person cancelling) takes
    /// its install block with it: nothing stays "ready" or runs a stale block.
    @Test func aSessionThatEndsDropsItsWaitingInstall() {
        let harness = Harness()
        harness.holds = [.generating]
        var installed = false
        #expect(harness.service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        harness.service.updaterDidFinishCycle()
        #expect(harness.service.pendingInstall == nil)
        harness.holds = []
        harness.service.recheckPendingInstall()
        harness.service.installNow()
        #expect(!installed)

        harness.holds = [.recording]
        #expect(harness.service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        harness.service.updaterDidFail("The installer failed.")
        #expect(harness.service.pendingInstall == nil)
        harness.service.installNow()
        #expect(!installed)

        // A download waiting for the quit outlives later cycles: Sparkle
        // installs it as the app terminates whatever they find.
        harness.service.updaterWillInstallOnQuit(version: "0.3.2")
        harness.service.updaterDidFinishCycle()
        harness.service.updaterDidFail("The network connection was lost.")
        #expect(harness.service.pendingInstall?.installsAtQuit == true)
    }

    /// Sparkle's own update window has an "automatically download and
    /// install" checkbox that writes Sparkle's setting directly. Every way
    /// out of that window reports back, so Settings shows Sparkle's value and
    /// the next launch does not undo it.
    @Test func choicesMadeInSparklesWindowAreKept() {
        let harness = Harness()
        harness.driver.automaticallyDownloadsUpdates = true
        harness.driver.automaticallyChecksForUpdates = true
        harness.service.updaterDidFinishCycle()
        #expect(harness.service.automaticallyDownloads && harness.service.automaticallyChecks)
        #expect(AppSettings(store: harness.store).automaticUpdateDownloads)

        // Install Update: the relaunch comes next, before any cycle ends.
        let other = Harness()
        other.driver.automaticallyDownloadsUpdates = true
        _ = other.service.updaterShouldPostponeRelaunch(version: "0.3.1") {}
        #expect(AppSettings(store: other.store).automaticUpdateDownloads)
    }

    /// Work the composition root cannot see (a chat answer running a web or
    /// file tool between generations, when the engine is idle) holds the
    /// relaunch through a source added later; holds are not repeated.
    @Test func anAddedActivitySourceHoldsTheRelaunch() {
        let harness = Harness()
        @MainActor final class Answer { var running = true }
        let answer = Answer()
        harness.service.addActivity { answer.running ? [.generating] : [] }
        var installed = false
        #expect(harness.service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        #expect(harness.service.pendingInstall?.waitingFor == [.generating])
        harness.holds = [.generating, .recording]
        harness.service.recheckPendingInstall()
        #expect(harness.service.pendingInstall?.waitingFor == [.generating, .recording])
        harness.holds = []
        harness.service.recheckPendingInstall()
        #expect(!installed, "the tool is still running")
        answer.running = false
        harness.service.recheckPendingInstall()
        #expect(installed)
    }

    @Test func pollingProceedsOnceWorkEnds() async throws {
        let harness = Harness(pollInterval: .milliseconds(5))
        harness.holds = [.recording]
        let service = harness.service!
        var installed = false
        #expect(service.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        try await Task.sleep(for: .milliseconds(30))
        #expect(!installed)
        harness.holds = []
        let deadline = ContinuousClock.now + .seconds(5)
        while !installed, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        #expect(installed && service.pendingInstall == nil)
    }

    /// Sparkle's delegate methods are optional: a misspelt one is never
    /// called and nothing fails. Pin the selectors Sparkle 2.10 calls.
    @Test func sparkleDelegateSelectorsMatch() {
        let driver = SparkleUpdaterDriver(bundle: Bundle(for: FakeUpdaterDriver.self))
        let selectors = [
            "updater:mayPerformUpdateCheck:error:",
            "allowedChannelsForUpdater:",
            "updaterShouldPromptForPermissionToCheckForUpdates:",
            "updater:didFindValidUpdate:",
            "updaterDidNotFindUpdate:error:",
            "updater:didAbortWithError:",
            "updater:didFinishUpdateCycleForUpdateCheck:error:",
            "updater:shouldPostponeRelaunchForUpdate:untilInvokingBlock:",
            "updater:willInstallUpdateOnQuit:immediateInstallationBlock:",
        ]
        for selector in selectors {
            #expect(driver.responds(to: NSSelectorFromString(selector)), "\(selector)")
        }
    }

    @Test func sparkleStartsOnlyInASignedRelease() throws {
        // The test runner is not an .app with a feed and a key.
        #expect(!SparkleUpdaterDriver.canUpdate(.main))
        let driver = SparkleUpdaterDriver(bundle: .main)
        #expect(throws: UpdaterUnavailable.notASignedRelease) { try driver.start() }
        #expect(driver.lastUpdateCheckDate == nil)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("updates-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        func app(_ info: [String: String]) throws -> Bundle {
            let url = root.appendingPathComponent("\(UUID().uuidString).app")
            let contents = url.appendingPathComponent("Contents")
            try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
            var plist: [String: Any] = ["CFBundleIdentifier": "test.updates", "CFBundlePackageType": "APPL"]
            for (key, value) in info { plist[key] = value }
            try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0)
                .write(to: contents.appendingPathComponent("Info.plist"))
            return try #require(Bundle(url: url))
        }
        #expect(!SparkleUpdaterDriver.canUpdate(try app([:])), "a development build has no feed")
        #expect(!SparkleUpdaterDriver.canUpdate(try app(["SUFeedURL": "https://example.invalid/appcast.xml"])))
        #expect(SparkleUpdaterDriver.canUpdate(try app(["SUFeedURL": "https://example.invalid/appcast.xml",
                                                        "SUPublicEDKey": "key"])))
    }

    /// Taking Sparkle's install-at-quit block (returning true) stalls every
    /// later cycle, a critical release's included (SPUUpdaterDelegate.h):
    /// the driver only reports it and leaves the cycle running.
    @Test func sparkleKeepsCheckingAfterAnInstallAtQuit() {
        let driver = SparkleUpdaterDriver(bundle: Bundle(for: FakeUpdaterDriver.self))
        #expect(!driver.takeInstallOnQuit(version: "0.3.2"))
        let harness = Harness()
        driver.events = harness.service
        #expect(!driver.takeInstallOnQuit(version: "0.3.2"))
        #expect(harness.service.pendingInstall?.installsAtQuit == true)
    }

    /// The shipped Info.plist: automatic checks and downloads off, no system
    /// profile, the archive checked before it is extracted, the feed on the
    /// project's GitHub Pages, and the EdDSA public key.
    @Test func infoPlistKeys() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Resources/Info.plist")
        let plist = try #require(try PropertyListSerialization.propertyList(from: Data(contentsOf: url), format: nil)
            as? [String: Any])
        #expect(plist["SUFeedURL"] as? String == "https://neelm0906.github.io/Mference/appcast.xml")
        #expect(plist["SUEnableAutomaticChecks"] as? Bool == false)
        #expect(plist["SUAutomaticallyUpdate"] as? Bool == false)
        #expect(plist["SUEnableSystemProfiling"] as? Bool == false)
        #expect(plist["SUVerifyUpdateBeforeExtraction"] as? Bool == true)
        // Without it every update is refused.
        let key = try #require(plist["SUPublicEDKey"] as? String)
        #expect(Data(base64Encoded: key)?.count == 32, "an Ed25519 public key")
    }
}

/// The composition root's busy check (App/docs/UPDATES.md section 2): a
/// running answer holds the relaunch.
@MainActor
@Suite struct UpdateWiringTests {
    @Test func aRunningAnswerHoldsTheRelaunch() async throws {
        let reached = FakeEngineLatch()
        let gate = FakeEngineLatch()
        let script = FakeEngineScript(events: [.content("a"), .content("b")], holdAfterEvents: 1,
                                      holdReached: reached, holdGate: gate)
        let driver = FakeUpdaterDriver()
        let services = AppServices.preview(scripts: [AppModel.quick.modelID: script], updater: driver)
        #expect(driver.startCount == 1)
        #expect(!services.updates.updaterShouldPostponeRelaunch(version: "0.3.1") {}, "nothing runs yet")

        let engine = services.engine
        let answer = Task {
            for try await _ in engine.generate(model: .quick, turns: [ChatTurn(role: .user, content: "hi")],
                                               options: GenerationOptions()) {}
        }
        try await reached.wait()
        var installed = false
        #expect(services.updates.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        #expect(services.updates.pendingInstall?.waitingFor == [.generating])

        gate.open()
        try await answer.value
        let deadline = ContinuousClock.now + .seconds(5)
        while services.engine.status.isGenerating, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        services.updates.recheckPendingInstall()
        #expect(installed && services.updates.pendingInstall == nil)
    }

    /// An answer from Apple's on-device model holds the relaunch too: it
    /// streams outside the engine, so the engine's status never shows it.
    @Test func anAppleAnswerHoldsTheRelaunch() async throws {
        let apple = HoldingAppleChatModel()
        let services = AppServices.preview(appleChat: apple, updater: FakeUpdaterDriver())
        services.settings.useAppleModel = true
        let chat = services.chatEngine
        let answer = Task {
            for try await _ in chat.generate(model: .apple, turns: [ChatTurn(role: .user, content: "hi")],
                                             options: GenerationOptions()) {}
        }
        let deadline = ContinuousClock.now + .seconds(5)
        while !apple.started, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        #expect(apple.started)
        var installed = false
        #expect(services.updates.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        #expect(services.updates.pendingInstall?.waitingFor == [.generating])

        apple.release()
        try await answer.value
        services.updates.recheckPendingInstall()
        #expect(installed && services.updates.pendingInstall == nil)
    }

    /// A speech package download holds the relaunch: the person would have
    /// to press Resume after it.
    @Test func aSpeechDownloadHoldsTheRelaunch() {
        let speech = FakeSpeechService()
        speech.setStatus(SpeechStatus(speech: .downloading(progress: 0.3)))
        let services = AppServices.preview(speech: speech, updater: FakeUpdaterDriver())
        var installed = false
        #expect(services.updates.updaterShouldPostponeRelaunch(version: "0.3.1") { installed = true })
        #expect(services.updates.pendingInstall?.waitingFor == [.installingModel])
        speech.setStatus(SpeechStatus(speech: .ready))
        services.updates.recheckPendingInstall()
        #expect(installed)
    }

    @Test func servicesBuiltByHandDoNotUpdate() {
        let services = AppServices.preview()
        guard case .unavailable = services.updates.status else {
            Issue.record("a preview must never start an updater")
            return
        }
    }
}

/// Apple's model also fills scans, titles meetings and suggests events from
/// mail, outside the chat: `isRunningOnApple` covers each job, so an update
/// relaunch waits for it (AppServices' hold).
@Suite struct AppleModelActivityTests {
    final class HoldingTextModel: AssistantTextModel, @unchecked Sendable {
        private let lock = NSLock()
        private var started = false
        private var released = false
        var hasStarted: Bool { lock.withLock { started } }
        func release() { lock.withLock { released = true } }

        var kind: AssistantModelKind { .appleOnDevice }
        func availability() async -> AssistantAvailability { .available }
        func complete(_ request: AssistantRequest) async throws -> String {
            lock.withLock { started = true }
            while !lock.withLock({ released }) { try await Task.sleep(for: .milliseconds(5)) }
            return "A title"
        }
    }

    @Test func aJobOnApplesModelIsCounted() async throws {
        let model = HoldingTextModel()
        let service = AppleModelService(primary: model, fallback: nil)
        #expect(!service.isRunningOnApple)
        let job = Task { try await service.title(for: "Notes from the planning meeting") }
        let deadline = ContinuousClock.now + .seconds(5)
        while !model.hasStarted, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        #expect(service.isRunningOnApple)
        model.release()
        _ = try await job.value
        #expect(!service.isRunningOnApple)
    }
}
