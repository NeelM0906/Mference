import AppKit
@testable import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
@testable import MferenceMac
import SwiftUI
import Synchronization
import Testing

/// Every way into the app asks the one lock (App/CONTRACTS.md, "App Lock").
@MainActor
@Suite(.serialized, .timeLimit(.minutes(2))) struct AppLockWiringTests {
    /// `LockViewTests.NoOwner(canAsk: false)` opens without asking, so
    /// `unlock()` is the owner's yes here.
    static func locked() -> AppLock { LockViewTests.lock(on: true, canAsk: false) }
    static func open() async -> AppLock {
        let lock = locked()
        await lock.unlock()
        return lock
    }

    static func runtime(_ services: AppServices, review: SelectedReviewController? = nil) -> AppRuntime {
        AppRuntime(services: services,
                   web: WebAnswers(settings: services.settings, runtime: nil, legacyStore: InMemorySettingsStore()),
                   review: review, shutDownWeb: {})
    }

    struct Element {
        let role: String
        let label: String
        let isEnabled: Bool
    }

    /// The local SwiftUI tree, as `AskSelectionTests` reads it.
    static func elements(_ view: some View, size: CGSize = CGSize(width: 900, height: 1200)) -> [Element] {
        let host = NSHostingView(rootView: view.frame(width: size.width, height: size.height)
            .environment(\.accessibilityEnabled, true)
            // A scroll view outside a window has no children to read.
            .environment(\.mfRendersStatically, true))
        host.frame = CGRect(origin: .zero, size: size)
        host.layoutSubtreeIfNeeded()
        var found: [Element] = []
        func visit(_ element: Any, depth: Int = 0) {
            guard depth < 40, let node = element as? NSObject else { return }
            func read(_ name: String, _ selector: String? = nil) -> Any? {
                node.responds(to: NSSelectorFromString(selector ?? name)) ? node.value(forKey: name) : nil
            }
            let texts = ["accessibilityLabel", "accessibilityTitle", "accessibilityValue"].compactMap { read($0) as? String }
            if let text = texts.first(where: { !$0.isEmpty }) {
                found.append(Element(role: read("accessibilityRole") as? String ?? "", label: text,
                                     isEnabled: read("accessibilityEnabled", "isAccessibilityEnabled") as? Bool ?? false))
            }
            for child in read("accessibilityChildren") as? [Any] ?? [] { visit(child, depth: depth + 1) }
        }
        withExtendedLifetime(host) { visit(host) }
        return found
    }

    static func buttons(_ view: some View) -> [Element] { elements(view).filter { $0.role == "AXButton" } }

    // MARK: The switch

    /// What a person has while App Lock is not offered: the app as it was,
    /// also when another build left the lock on.
    @Test func withTheSwitchOffNothingChanges() async throws {
        guard !OpenAgentFeatures.appLock else { return }
        let settings = AppSettings(store: InMemorySettingsStore(["appLock.isOn": true, "appLock.idleMinutes": 1]))
        let services = AppServices.preview(settings: settings)
        let runtime = Self.runtime(services)
        let lock = services.appLock
        #expect(runtime.useMonitor == nil, "no click or key is watched")
        lock.lock()
        #expect(!lock.isOn && !lock.isLocked)
        var found: AppLock? = lock
        let probe = Probe { found = $0 }.mferenceEnvironment(services: services, screens: runtime.screenModels)
        _ = Self.elements(probe)
        #expect(found == nil, "Settings is given no lock")
        let shell = ShellModel(selection: .notes, defaults: nil)
        let menu = Self.buttons(VStack { GoMenuItems(model: shell, lock: lock); LockNowItem(lock: lock) })
        #expect(menu.map(\.label) == ShellModel.sections.map(\.title) + ["Search…"] && menu.allSatisfy(\.isEnabled))
        #expect(Self.buttons(AppLockGate(lock: lock) { Button("Workspace") {} }).map(\.label) == ["Workspace"])
        await runtime.shutdown()
    }

    private struct Probe: View {
        @Environment(AppLock.self) private var lock: AppLock?
        let found: (AppLock?) -> Void
        var body: some View {
            let _ = found(lock)
            Text("Probe")
        }
    }

    @Test func privacyOffersTheLockOnlyWhenThereIsOne() {
        let settings = SettingsView(settings: FixtureSettings(), pane: .privacy)
        let without = Self.elements(settings).map(\.label)
        func has(_ words: String, in labels: [String]) -> Bool { labels.contains { $0.contains(words) } }
        #expect(has("Offline mode", in: without) && !has("Lock Mference", in: without), "\(without)")
        let with = Self.elements(settings.environment(LockViewTests.lock(on: false))).map(\.label)
        #expect(has("Offline mode", in: with) && has("Lock Mference", in: with), "\(with)")
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func thePrivacyPageWithTheLock(scheme: ColorScheme) throws {
        let settings = SettingsView(settings: FixtureSettings(), pane: .privacy)
            .environment(LockViewTests.lock(on: false)).environment(\.mfRendersStatically, true)
        try HarnessSnapshotTests.render(settings, name: "privacy-page-lock" + (scheme == .dark ? "-dark" : ""),
                                        size: CGSize(width: 1100, height: 1000), colorScheme: scheme)
    }

    // MARK: Windows

    private final class PictureWindow: NSWindow {
        var kept = true
        var hidden = 0
        override func disableSnapshotRestoration() { kept = false; super.disableSnapshotRestoration() }
        override func enableSnapshotRestoration() { kept = true; super.enableSnapshotRestoration() }
        override func orderOut(_ sender: Any?) { hidden += 1; super.orderOut(sender) }
    }

    private static func window(_ view: some View) -> PictureWindow {
        let window = PictureWindow(contentRect: CGRect(x: 0, y: 0, width: 400, height: 300), styleMask: [.titled],
                                   backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: view)
        window.contentView?.layoutSubtreeIfNeeded()
        return window
    }

    @Test func theGateBuildsNothingWhileLocked() async {
        let lock = Self.locked()
        var built = 0, appeared = 0
        let window = Self.window(AppLockGate(lock: lock) {
            let _ = built += 1
            Text("Private")
        }.onAppear { appeared += 1 })
        await waitUntil { appeared == 1 }
        #expect(built == 0, "a locked launch builds nothing, and still sets up what hangs on the gate")
        await lock.unlock()
        await waitUntil { window.contentView?.layoutSubtreeIfNeeded(); return built > 0 }
        #expect(appeared == 1, "once per window and not at each unlock")
    }

    @Test func noPictureIsKeptWhileTheLockIsOn() async {
        let lock = await Self.open()
        let window = Self.window(AppLockGate(lock: lock) { Text("Private") })
        #expect(!window.kept)
        await lock.setOn(false)
        await waitUntil { window.contentView?.layoutSubtreeIfNeeded(); return window.kept }
        #expect(Self.window(AppLockGate(lock: LockViewTests.lock(on: false)) { Text("Private") }).kept)
    }

    @Test func aLockedAppOpensNoSources() async throws {
        let lock = Self.locked()
        let services = AppServices.preview(appLock: lock)
        let chat = ChatViewModel(service: services.engine, store: ConversationStore(container: services.modelContainer))
        let owner = SelectedReviewWindow(show: { _ in })
        let controller = SelectedReviewController(window: owner, store: .privateSession)
        chat.newChat(isPrivate: true)
        await controller.enqueue(.text("Price confirmed"), services: services, chat: chat).value
        #expect(controller.flow == nil && owner.window == nil)
        await lock.unlock()
        await controller.enqueue(.text("Price confirmed"), services: services, chat: chat).value
        #expect(controller.flow?.sources.map(\.text) == ["Price confirmed"] && owner.window != nil)
        controller.close()
    }

    /// The lock hides "Ask about sources" and the unlock brings it back, with
    /// what was typed. A second lock in between keeps it hidden.
    @Test func hidingKeepsTheDraft() async throws {
        let lock = await Self.open()
        let services = AppServices.preview(appLock: lock)
        let host = PictureWindow(contentRect: CGRect(x: 0, y: 0, width: 400, height: 300), styleMask: [.titled],
                                 backing: .buffered, defer: true)
        var shown = 0
        let owner = SelectedReviewWindow(show: { _ in shown += 1 }, makeWindow: { host })
        let review = SelectedReviewController(window: owner, store: .privateSession)
        let runtime = Self.runtime(services, review: review)
        runtime.chat.newChat(isPrivate: true)
        await review.open(.text("Price confirmed"), services: services, chat: runtime.chat)
        let flow = try #require(review.flow)
        flow.question = "What was confirmed?"
        #expect(shown == 1)
        lock.lock()
        #expect(host.hidden == 1 && owner.window === host)
        await lock.unlock()
        lock.lock()
        for _ in 0..<20 { await Task.yield() }
        #expect(host.hidden == 2 && shown == 1, "locked again before it could come back")
        await lock.unlock()
        await waitUntil { shown >= 2 }
        for _ in 0..<20 { await Task.yield() }
        #expect(shown == 2, "once")
        #expect(review.flow === flow && flow.question == "What was confirmed?")
        #expect(flow.sources.map(\.text) == ["Price confirmed"])
        await runtime.shutdown()
    }

    @Test func theQuickPanelStaysShutWhileLocked() {
        let controller = FindPanelController()
        controller.install(find: .preview(), isLocked: { true }, takesHotKey: false, askAbout: { _ in }, openFind: {})
        controller.toggle()
        controller.show()
        #expect(controller.panel == nil)
    }

    @Test func aLockedAppTakesNoSelection() {
        let board = NSPasteboard(name: .init("ai.mference.tests.lock.\(UUID().uuidString)"))
        defer { board.releaseGlobally() }
        board.clearContents()
        board.setString("Check the new price.", forType: .string)
        var opened: [AskSelection] = []
        var isLocked = true
        let service = SelectionService(review: { opened.append($0) }, isLocked: { isLocked })
        var error: NSString?
        service.askSelection(board, userData: nil, error: &error)
        #expect(error?.contains("locked") == true && opened.isEmpty)
        isLocked = false
        error = nil
        service.askSelection(board, userData: nil, error: &error)
        #expect(error == nil && opened == [.text("Check the new price.")])
    }

    // MARK: Menus

    @Test func aLockedMenuOffersOpenAndQuitOnly() {
        #expect(Self.buttons(VStack { LockedMenuBarMenu(open: {}, quit: {}) }).map(\.label) == ["Open Mference", "Quit Mference"])
        #expect(Self.buttons(VStack { LockedMenuBarMenu(open: {}, stopRecording: {}, quit: {}) }).map(\.label)
                == ["Open Mference", "Stop and summarize", "Quit Mference"])
    }

    @Test func theGoMenuRestsWhileLocked() async {
        let shell = ShellModel(selection: .chat, defaults: nil)
        let locked = Self.buttons(VStack { GoMenuItems(model: shell, lock: Self.locked()) })
        #expect(locked.count == ShellModel.sections.count + 1 && locked.allSatisfy { !$0.isEnabled })
        let unlocked = await Self.open()
        let open = Self.buttons(VStack { GoMenuItems(model: shell, lock: unlocked) })
        #expect(open.count == locked.count && open.allSatisfy(\.isEnabled))
    }

    @Test func lockNowIsThereWhileTheLockIsOn() async {
        #expect(Self.buttons(VStack { Text("Menu"); LockNowItem(lock: LockViewTests.lock(on: false)) }).isEmpty)
        #expect(Self.buttons(VStack { LockNowItem(lock: Self.locked()) }).map(\.isEnabled) == [false])
        let lock = await Self.open()
        #expect(Self.buttons(VStack { LockNowItem(lock: lock) }).map(\.isEnabled) == [true])
        lock.lock()
        #expect(lock.isLocked)
    }

    @Test func voiceItemsRestWhileLocked() async throws {
        let voice = VoiceModels(speech: FakeSpeechService(), permissions: FakePermissionBroker(),
                                preferences: SpeechPreferences(store: InMemorySettingsStore()), isOffline: { false })
        let shell = ShellModel(selection: .notes, defaults: nil)
        let locked = Self.buttons(VStack { VoiceMenuItems(voice: voice, shell: shell, lock: Self.locked()) })
        #expect(locked.count == 4 && locked.allSatisfy { !$0.isEnabled })
        let unlocked = await Self.open()
        let open = Self.buttons(VStack { VoiceMenuItems(voice: voice, shell: shell, lock: unlocked) })
        #expect(open.filter(\.isEnabled).map(\.label) == ["Record Meeting…", "Transcribe Audio File…"])
    }

    // MARK: Use

    /// Speaking is use, as clicks and keys are.
    @Test func aDictatedPhraseStartsTheIdleTimeAgain() async throws {
        let clock = Mutex(ContinuousClock.now)
        let timers = Mutex(0)
        let lock = AppLock(store: InMemorySettingsStore(["appLock.isOn": true, "appLock.idleMinutes": 1]),
                           owner: LockViewTests.NoOwner(canAsk: false), now: { clock.withLock { $0 } },
                           sleep: { _ in
                               timers.withLock { $0 += 1 }
                               try await Task.sleep(for: .seconds(3600))
                           })
        await lock.unlock()
        let speech = FakeSpeechService(stepped: true)
        let services = AppServices.preview(speech: speech, appLock: lock)
        let runtime = Self.runtime(services)
        runtime.watchUse()
        #expect(runtime.useMonitor != nil)
        let target = AppendingTarget()
        await services.dictation.start(in: target)
        await waitUntil { timers.withLock { $0 } >= 1 }
        let before = timers.withLock { $0 }
        clock.withLock { $0 += .seconds(59) }
        while services.dictation.pendingPhrases.isEmpty, speech.advance() {
            let handled = services.dictation.handledEventCount
            await waitUntil { services.dictation.handledEventCount > handled || !services.dictation.pendingPhrases.isEmpty }
        }
        try #require(!services.dictation.pendingPhrases.isEmpty)
        await waitUntil { timers.withLock { $0 } > before }
        clock.withLock { $0 += .seconds(59) }
        #expect(!lock.isLocked)
        clock.withLock { $0 += .seconds(1) }
        #expect(lock.isLocked, "silence is no use")
        await runtime.shutdown()
        #expect(runtime.useMonitor == nil)
    }
}
