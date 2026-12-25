import AppKit
import MferenceAppCore
import MferenceAppUI

/// The app's long-lived objects, built once at launch and kept for the app's
/// lifetime: U2's composition root (`AppServices.live`), U3's web answers,
/// the one chat model (switching pills must not drop a running answer) and
/// the screen models U1's Settings, model library and first run read.
@MainActor
final class AppRuntime {
    let services: AppServices
    let review = SelectedReviewController()
    /// The chat's web tools: `WebAnswers` (SearXNG) in the app, canned
    /// results in the UI harness.
    let web: any ChatToolboxProvider
    let chat: ChatViewModel
    let screenModels: ScreenModels
    /// Team N3's voice models: the speech setup card and Settings › Speech.
    let voice: VoiceModels
    /// Settings › Usage's counts; nil (tests) records and shows nothing.
    let usage: UsageLog?
    /// The menu-bar extra's view of the engine (chat's engine, so Apple's
    /// model is listed while Settings allows it).
    let menuBar: MenuBarModel
    private var menuBarTask: Task<Void, Never>?

    /// Quit steps, run in order: speech first (a recording ends and its
    /// files close, Notes spec 6.1), then web answers (SearXNG), then Find,
    /// then the engine (U3's notes).
    private let shutdownSteps: [@MainActor () async -> Void]

    /// One composition root for the whole app: every engine use (chat, model
    /// library, Scan, Calendar, Mail) goes through `services.engine`, so only
    /// one engine host can hold a model. Chat goes through
    /// `services.chatEngine`, the same engine plus Apple's on-device model. Nothing here loads or warms a model;
    /// that happens only when the person picks a model or opens a chat.
    convenience init(services: AppServices, web: WebAnswers? = nil, usage: UsageLog? = nil) {
        // Web search follows Settings > Privacy (services.settings).
        let web = web ?? WebAnswers(settings: services.settings)
        self.init(services: services, web: web, usage: usage, shutDownWeb: { await web.shutdown() })
    }

    private static func live() throws -> AppRuntime {
        let services = try AppServices.live(presentPermissionReason: PermissionReasonAlert.present,
                                            findHelper: Bundle.main.executableURL)
        return AppRuntime(services: services, usage: .live())
    }

    /// The runtime the launch environment asks for: the app's, or in a debug
    /// build with `MFERENCE_UI_HARNESS` set, the UI harness's over fake
    /// services (App/docs/UI_HARNESS.md). A harness fixture that does not
    /// load stops the launch; it never falls back to the real services.
    /// A failed store open leaves only the recovery window. Keep private
    /// database paths and migration errors out of the UI and logs.
    static func launch(mode: AppLaunchMode = .current(),
                       live: @MainActor () throws -> AppRuntime = AppRuntime.live) -> AppRuntime? {
        #if DEBUG
        if let refusal = launchRefusal(mode: mode, bundleIdentifier: Bundle.main.bundleIdentifier) {
            fatalError(refusal)
        }
        #endif
        switch mode {
        case .live:
            return try? live()
        #if DEBUG
        case .uiHarness(let directory):
            do {
                let runtime = try harness(fixture: directory)
                FileHandle.standardError.write(Data("ui-harness: fake services from \(directory.path)\n".utf8))
                return runtime
            } catch {
                fatalError("ui-harness: \(error)")
            }
        #endif
        }
    }

    /// The defaults the shell and `@AppStorage` use: the app's own domain,
    /// or in a debug build's UI harness its checkout's own suite, so
    /// harnesses in two worktrees never share or wipe each other's.
    static let shellDefaults: UserDefaults = {
        #if DEBUG
        if case .uiHarness = AppLaunchMode.current() {
            return UIHarness.defaults(environment: ProcessInfo.processInfo.environment)
        }
        #endif
        return .standard
    }()

    /// Whether the app takes its system-wide shortcuts (Find's ⌥Space). A
    /// debug build's UI harness never does: first come, first served, it
    /// would take the owner's shortcut from the real app.
    static func installsGlobalShortcuts(mode: AppLaunchMode) -> Bool {
        #if DEBUG
        if case .uiHarness = mode { return false }
        #endif
        return true
    }

    static let globalShortcuts = installsGlobalShortcuts(mode: .current())

    #if DEBUG
    /// Why a launch must stop: the harness app's bundle (`ui-harness.sh`)
    /// never runs on the real services, so started without the variable
    /// (its Info.plist lost, a copied bundle) it stops rather than opening
    /// the owner's store. Nil when the launch may go ahead.
    /// The mirror holds too: harness mode runs only in a harness bundle, so
    /// its defaults never land in the app's domain or a bare `swift run`'s.
    static func launchRefusal(mode: AppLaunchMode, bundleIdentifier: String?) -> String? {
        let harnessBundle = UIHarness.isHarnessBundle(bundleIdentifier)
        switch mode {
        case .live where harnessBundle:
            return "ui-harness: \(bundleIdentifier ?? UIHarness.bundleIdentifier) started without "
                + "\(UIHarness.environmentVariable); it never runs on the real services. "
                + "Launch it with App/Scripts/ui-harness.sh."
        case .uiHarness where !harnessBundle:
            return "ui-harness: \(UIHarness.environmentVariable) is set in \(bundleIdentifier ?? "an unbundled process"), "
                + "not a harness bundle. Launch it with App/Scripts/ui-harness.sh."
        default:
            return nil
        }
    }

    /// The UI harness runtime over the fixture at `directory`; throws the
    /// fixture's error instead of stopping the process.
    static func harness(fixture directory: URL) throws -> AppRuntime {
        let harness = try AppServices.uiHarness(fixture: UIHarnessFixture.load(from: directory))
        // In memory, like the harness's stores: each launch starts empty and
        // nothing lands in the fixture folder (review R1-1).
        return AppRuntime(services: harness.services, web: harness.web,
                          usage: UsageLog.preview([]), memoryFit: harness.memoryFit, shutDownWeb: {})
    }

    /// `ShellModel`'s first-run key (MferenceAppUI keeps it internal; a test
    /// checks the two match).
    static let shellOnboardingKey = "shell.onboardingCompleted"

    /// Before the scene builds (`main.swift`): in the UI harness, the shell's
    /// own first-run flag follows the fixture's `firstRunDone`. Written to
    /// the harness's own defaults suite (`shellDefaults`), never the app's.
    static func prepareHarnessDefaults(mode: AppLaunchMode = .current(), defaults: UserDefaults = shellDefaults,
                                       bundleIdentifier: String? = Bundle.main.bundleIdentifier) {
        guard case .uiHarness(let directory) = mode, UIHarness.isHarnessBundle(bundleIdentifier),
              let fixture = try? UIHarnessFixture.load(from: directory) else { return }
        defaults.set(fixture.settings.firstRunDone, forKey: shellOnboardingKey)
    }
    #endif

    /// `shutDownWeb` is the web step of quit (tests watch it).
    init(services: AppServices, web: any ChatToolboxProvider, usage: UsageLog? = nil, memoryFit: MemoryFit = MemoryFit(),
         shutDownWeb: @escaping @MainActor () async -> Void) {
        self.services = services
        self.web = web
        self.usage = usage
        chat = ChatViewModel(service: services.chatEngine,
                             store: ConversationStore(container: services.modelContainer),
                             tools: web,
                             files: services.find,
                             defaultModel: { [settings = services.settings] in settings.defaultModel },
                             newChatDefaults: services.settings,
                             loadTimes: services.settings,
                             imageUnderstanding: services.imageDownloads.map {
                                 ImageUnderstandingDownloads(settings: services.settings, downloads: $0)
                             },
                             // The change tools (`AppleChangeTools`): the composer's
                             // approval card asks before each one in Ask first.
                             toolApprovals: services.toolApprovals,
                             toolSettings: services.toolSettings,
                             plugins: services.changeTools,
                             livePlugins: { [skills = services.skills] in [skills?.plugin].compactMap { $0 } },
                             limits: services.skills)
        chat.usage = usage
        screenModels = ScreenModels.live(services: services, memoryFit: memoryFit)
        voice = VoiceModels.live(services: services)
        // The voice screens talk to N4's meeting session and file queue, and
        // Notes' voice buttons talk to the voice screens.
        voice.connect(meetings: services.meetings)
        voice.connect(files: services.files)
        if let notes = screenModels.notes { voice.connect(notes: notes) }
        let menuBar = MenuBarModel(engine: services.chatEngine)
        self.menuBar = menuBar
        let engine = services.engine
        let voice = voice
        let find = services.find
        let updates = services.updates
        // A chat answer is "generating" from send to finish, tool calls
        // included; the engine is idle while a web or file tool runs.
        let chatModel = chat
        if let skills = services.skills {
            skills.knownTools = { [weak chatModel] in chatModel?.settingsRegistry().listing.flatMap(\.tools) ?? [] }
            skills.onChange = { [weak chatModel] in chatModel?.pluginsChanged() }
            // After both, so the chat hears of the skills it finds.
            Task { await skills.reload() }
        }
        let review = review
        updates.addActivity { [weak review] in review?.flow?.running == true ? [.generating] : [] }
        updates.addActivity { [weak chatModel] in chatModel?.isGenerating == true ? [.generating] : [] }
        // Spec 6.1: voice (dictation, the speech service, the meeting's save),
        // then web, then Find, then the engine; a waiting update relaunch is
        // dropped before all of them, then the chat answer is stopped.
        shutdownSteps = [
            // First: a relaunch waiting for an update is dropped, so the
            // steps below stopping work never set it off mid-quit.
            { updates.shutdown() },
            { await review.shutdown() },
            // The chat answer stops, and quit waits for it to end, before
            // the web tools and the engine shut down: a tool call must not
            // restart SearXNG, nor the answer keep writing, mid-quit. An
            // answer waiting behind a load ("Use Quick instead") is dropped.
            // The wait is bounded (a model load cannot be interrupted).
            { [weak chatModel] in
                guard let chatModel else { return }
                chatModel.stopObserving()
                let deadline = ContinuousClock.now + Self.chatStopWait
                while chatModel.isGenerating, ContinuousClock.now < deadline {
                    try? await Task.sleep(for: .milliseconds(20))
                }
            },
            // Dictation's last phrase, then the speech service's quick
            // shutdown (meetings finish at the next launch), then the meeting
            // session saves: all inside the quit deadline.
            {
                await voice.shutDownForQuit()
                voice.setup.stop()
            },
            { await shutDownWeb() },
            // Find frees its search model before the engine shuts down.
            { await find?.shutdown() },
            { await engine.shutdown() },
        ]
        // Find picks up where it left off (nothing runs while it is off).
        Task { await find?.start() }
        menuBarTask = Task { await menuBar.run() }
    }

    /// How long quit waits for a stopped chat answer to end (inside the
    /// quit deadline).
    static let chatStopWait: Duration = .seconds(3)

    /// Runs every quit step in order.
    func shutdown() async {
        menuBarTask?.cancel()
        for step in shutdownSteps {
            await step()
        }
    }
}

/// Shows a permission's one-line reason before macOS asks (L6). Returns
/// whether the person chose to continue to the system prompt.
enum PermissionReasonAlert {
    static let present: LivePermissionBroker.ReasonPresenter = { permission in
        await MainActor.run {
            let alert = NSAlert()
            alert.messageText = title(for: permission)
            alert.informativeText = permission.reason
            alert.addButton(withTitle: "Continue")
            alert.addButton(withTitle: "Not now")
            return alert.runModal() == .alertFirstButtonReturn
        }
    }

    static func title(for permission: AppPermission) -> String {
        switch permission {
        case .calendar: "Mference would like to use Calendar"
        case .reminders: "Mference would like to use Reminders"
        case .camera: "Mference would like to use the camera"
        case .fullDiskAccess: "Mference needs Full Disk Access to read Mail"
        case .mailAutomation: "Mference would like to send through Mail"
        case .microphone: "Mference would like to use the microphone"
        case .systemAudio: "Mference would like to hear call audio"
        case .photos: "Mference would like to read your Photos library"
        }
    }
}

/// Quit waits for the shutdown sequence (`applicationShouldTerminate`
/// returns `.terminateLater` and replies when it is done), but never longer
/// than `shutdownDeadline`: a stalled step must not keep the app from
/// quitting.
final class AppDelegate: NSObject, NSApplicationDelegate {
    let runtime = AppRuntime.launch()
    static let shutdownDeadline: Duration = .seconds(10)
    private var terminating = false
    private var replied = false

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        runtime == nil
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let runtime else { return .terminateNow }
        // A meeting is recording: ask first (spec 6.1, D7).
        if !terminating, runtime.voice.isMeetingActive,
           !QuitConfirmation.confirm(finishing: runtime.voice.isMeetingFinishing) {
            return .terminateCancel
        }
        if !terminating {
            terminating = true
            Task {
                await runtime.shutdown()
                reply(to: sender)
            }
            Task {
                try? await Task.sleep(for: Self.shutdownDeadline)
                if !replied {
                    FileHandle.standardError.write(Data("quit: shutdown passed its deadline; quitting anyway\n".utf8))
                }
                reply(to: sender)
            }
        }
        return .terminateLater
    }

    private func reply(to sender: NSApplication) {
        guard !replied else { return }
        replied = true
        sender.reply(toApplicationShouldTerminate: true)
    }
}

/// The quit confirmation while a meeting records or is still finishing.
enum QuitConfirmation {
    struct Copy: Equatable {
        let title: String
        let message: String
        let quit: String
        let stay: String
    }

    static func copy(finishing: Bool) -> Copy {
        // Quit stops capture and closes the audio files. Phrases already
        // heard get a few seconds to finish; the final speaker pass is
        // skipped (live labels stay) and kept audio converts at the next
        // launch. The copy promises no more than that.
        finishing
            ? Copy(title: "A meeting is finishing",
                   message: "Mference is still transcribing the last phrases and labelling speakers. If you quit now, it waits a few seconds for the last phrases and keeps the speaker labels it has so far.",
                   quit: "Quit", stay: "Keep Open")
            : Copy(title: "A meeting is recording",
                   message: "Quitting stops the recording. The meeting note keeps what was transcribed.",
                   quit: "Stop and Quit", stay: "Keep Recording")
    }

    /// Shows the alert; true when the person chose to quit.
    @MainActor
    static func confirm(finishing: Bool) -> Bool {
        let copy = copy(finishing: finishing)
        let alert = NSAlert()
        alert.messageText = copy.title
        alert.informativeText = copy.message
        alert.addButton(withTitle: copy.quit)
        alert.addButton(withTitle: copy.stay)
        return alert.runModal() == .alertFirstButtonReturn
    }
}
