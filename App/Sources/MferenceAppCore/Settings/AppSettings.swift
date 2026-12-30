import Foundation
import Observation
import Synchronization

/// Where settings are kept. `UserDefaults` in the app; an in-memory store in
/// tests and previews, so they never touch the person's preferences.
public protocol SettingsStore: AnyObject {
    func object(forKey key: String) -> Any?
    func set(_ value: Any?, forKey key: String)
}

extension UserDefaults: SettingsStore {}

/// A settings store that lives only as long as the object.
public final class InMemorySettingsStore: SettingsStore, Sendable {
    private let values: Mutex<[String: any Sendable]>

    public init(_ values: [String: any Sendable] = [:]) {
        self.values = Mutex(values)
    }

    public func object(forKey key: String) -> Any? {
        let value: (any Sendable)? = values.withLock { $0[key] }
        return value
    }

    public func set(_ value: Any?, forKey key: String) {
        values.withLock { stored in
            switch value {
            case let value as Bool: stored[key] = value
            case let value as Int: stored[key] = value
            case let value as String: stored[key] = value
            case let value as Double: stored[key] = value
            default: stored[key] = nil
            }
        }
    }
}

/// The app's settings (spec sections 2 and 4.4), each saved as soon as it
/// changes. Defaults follow the locked decisions: idle unload after 10
/// minutes (L13), web search off (L7), Reminders sync off (L9), Gemma as the
/// model for new chats (L1).
@MainActor
@Observable
public final class AppSettings {
    /// The `UserDefaults` keys, under the app's own domain.
    public enum Key {
        public static let idleUnloadMinutes = "idleUnloadMinutes"
        public static let webSearchEnabled = "webSearchEnabled"
        public static let offlineMode = "offlineMode"
        public static let remindersSyncEnabled = "remindersSyncEnabled"
        public static let defaultModel = "defaultModel"
        public static let thinkingByDefault = "thinkingByDefault"
        public static let blockRemoteMailContent = "blockRemoteMailContent"
        public static let hasCompletedFirstRun = "hasCompletedFirstRun"
        public static let hasOfferedImageUnderstanding = "hasOfferedImageUnderstanding"
        public static let useAppleModel = "useAppleModel"
        public static let automaticUpdateChecks = "automaticUpdateChecks"
        public static let automaticUpdateDownloads = "automaticUpdateDownloads"
        public static let betaUpdates = "betaUpdates"
        public static let hasAnsweredUpdateChecks = "hasAnsweredUpdateChecks"
        public static let lastChatModel = "lastChatModel"
        public static let filesInNewChats = "filesInNewChats"
        public static let modelLoadSeconds = "modelLoadSeconds"
    }

    /// The choices Settings offers for idle unload; 0 is "Never".
    public static let idleUnloadChoices = [5, 10, 15, 30, 60, 0]
    public static let defaultIdleUnloadMinutes = 10

    @ObservationIgnored let store: any SettingsStore
    /// Called with the new delay whenever `idleUnloadMinutes` changes; the
    /// composition root points it at the engine's `IdleUnloadControl`.
    @ObservationIgnored public var onIdleUnloadChange: ((Duration?) -> Void)?
    /// Called with the new value whenever `offlineMode` changes; the
    /// composition root pauses running downloads when it turns on.
    @ObservationIgnored public var onOfflineModeChange: ((Bool) -> Void)?
    /// Called when the Apple Intelligence model switch changes (the chat
    /// picker shows or hides Apple's row).
    @ObservationIgnored public var onUseAppleModelChange: ((Bool) -> Void)?

    /// Minutes after the last token before the model is released; 0 never.
    public var idleUnloadMinutes: Int {
        didSet {
            if idleUnloadMinutes < 0 { idleUnloadMinutes = 0; return }
            store.set(idleUnloadMinutes, forKey: Key.idleUnloadMinutes)
            onIdleUnloadChange?(idleUnloadDelay)
        }
    }

    /// Invalidate open pages and refresh tools synchronously on access changes.
    @ObservationIgnored var onWebAccessChange: (() -> Void)?
    /// Master switch for chats. The Web chip must also be on in each chat.
    public var webSearchEnabled: Bool {
        didSet {
            store.set(webSearchEnabled, forKey: Key.webSearchEnabled)
            if webSearchEnabled != oldValue { onWebAccessChange?() }
        }
    }

    /// Turns off web search, update checks and every model download (chat, image
    /// understanding, speech, Find); a running one stops. Models already on
    /// the Mac keep working. Apple Mail and Calendar sync on their own.
    public var offlineMode: Bool {
        didSet {
            store.set(offlineMode, forKey: Key.offlineMode)
            if offlineMode != oldValue {
                onWebAccessChange?()
                onOfflineModeChange?(offlineMode)
            }
        }
    }

    /// To-dos sync to Apple Reminders (L9: only after the person turns it on).
    public var remindersSyncEnabled: Bool {
        didSet { store.set(remindersSyncEnabled, forKey: Key.remindersSyncEnabled) }
    }

    /// The model a new chat starts with when none was picked yet, and the
    /// fallback when the last one picked is gone. Choosing it in Settings is
    /// the latest pick, so the next new chat uses it.
    public var defaultModel: AppModel {
        didSet {
            store.set(defaultModel.rawValue, forKey: Key.defaultModel)
            if defaultModel != oldValue { lastChatModel = defaultModel }
        }
    }

    /// The model last picked for a chat (owner decision 2026-12-06): new
    /// chats start with it. Nil until a model is picked.
    public var lastChatModel: AppModel? {
        didSet { store.set(lastChatModel?.rawValue, forKey: Key.lastChatModel) }
    }

    /// Files was on in the chat where it was last switched: new chats start
    /// with it the same way. Web never carries over (L7).
    public var filesInNewChats: Bool {
        didSet { store.set(filesInNewChats, forKey: Key.filesInNewChats) }
    }

    /// Whether a new chat reasons before answering, on models that can.
    public var thinkingByDefault: Bool {
        didSet { store.set(thinkingByDefault, forKey: Key.thinkingByDefault) }
    }

    /// Settings > Privacy: remote images and trackers removed from mail.
    public var blockRemoteMailContent: Bool {
        didSet { store.set(blockRemoteMailContent, forKey: Key.blockRemoteMailContent) }
    }

    /// Apple's on-device model does mail sorting, titles, short summaries and
    /// scan fields when Apple Intelligence is on; an engine model does them otherwise
    /// (L12). While on, it can also be picked for chats.
    public var useAppleModel: Bool {
        didSet {
            store.set(useAppleModel, forKey: Key.useAppleModel)
            if useAppleModel != oldValue { onUseAppleModelChange?(useAppleModel) }
        }
    }

    /// First run finished (or skipped); the onboarding is not shown again.
    public var hasCompletedFirstRun: Bool {
        didSet { store.set(hasCompletedFirstRun, forKey: Key.hasCompletedFirstRun) }
    }

    /// The chat already offered image understanding once (the first picture
    /// attached on Gemma without it); later it is only in the library.
    public var hasOfferedImageUnderstanding: Bool {
        didSet { store.set(hasOfferedImageUnderstanding, forKey: Key.hasOfferedImageUnderstanding) }
    }

    /// Settings › Updates (App/docs/UPDATES.md section 2): Sparkle checks once
    /// a day. Off until the person chooses on first run or in Settings.
    public var automaticUpdateChecks: Bool {
        didSet { store.set(automaticUpdateChecks, forKey: Key.automaticUpdateChecks) }
    }

    /// A found update downloads in the background and installs at quit.
    /// Off by default: an update downloads only after the person agrees.
    public var automaticUpdateDownloads: Bool {
        didSet { store.set(automaticUpdateDownloads, forKey: Key.automaticUpdateDownloads) }
    }

    /// Beta versions are offered too (Sparkle's "beta" channel).
    public var betaUpdates: Bool {
        didSet { store.set(betaUpdates, forKey: Key.betaUpdates) }
    }

    /// The person answered first run's "Check for updates automatically?".
    public var hasAnsweredUpdateChecks: Bool {
        didSet { store.set(hasAnsweredUpdateChecks, forKey: Key.hasAnsweredUpdateChecks) }
    }

    public init(store: any SettingsStore = UserDefaults.standard) {
        self.store = store
        idleUnloadMinutes = max(0, store.object(forKey: Key.idleUnloadMinutes) as? Int
            ?? Self.defaultIdleUnloadMinutes)
        webSearchEnabled = store.object(forKey: Key.webSearchEnabled) as? Bool ?? false
        offlineMode = store.object(forKey: Key.offlineMode) as? Bool ?? false
        remindersSyncEnabled = store.object(forKey: Key.remindersSyncEnabled) as? Bool ?? false
        defaultModel = AppModel.currentSelection(store.object(forKey: Key.defaultModel)) ?? .gemma4_12b
        thinkingByDefault = store.object(forKey: Key.thinkingByDefault) as? Bool ?? true
        blockRemoteMailContent = store.object(forKey: Key.blockRemoteMailContent) as? Bool ?? true
        hasCompletedFirstRun = store.object(forKey: Key.hasCompletedFirstRun) as? Bool ?? false
        hasOfferedImageUnderstanding = store.object(forKey: Key.hasOfferedImageUnderstanding) as? Bool ?? false
        useAppleModel = false
        automaticUpdateChecks = store.object(forKey: Key.automaticUpdateChecks) as? Bool ?? false
        automaticUpdateDownloads = store.object(forKey: Key.automaticUpdateDownloads) as? Bool ?? false
        betaUpdates = store.object(forKey: Key.betaUpdates) as? Bool ?? false
        hasAnsweredUpdateChecks = store.object(forKey: Key.hasAnsweredUpdateChecks) as? Bool ?? false
        lastChatModel = AppModel.currentSelection(store.object(forKey: Key.lastChatModel))
        filesInNewChats = store.object(forKey: Key.filesInNewChats) as? Bool ?? false
    }

    /// The idle delay for the engine; nil never unloads.
    public var idleUnloadDelay: Duration? {
        idleUnloadMinutes > 0 ? .seconds(idleUnloadMinutes * 60) : nil
    }

    /// Web search actually runs: switched on and not offline.
    public var isWebSearchActive: Bool { webSearchEnabled && !offlineMode }

    /// Not in Offline mode: web search and model downloads may run.
    public var allowsNetwork: Bool { !offlineMode }

    /// Thinking for a new request on `model`: nil when the model has no
    /// thinking switch, so its own default applies.
    public func thinking(for model: AppModel) -> Bool? {
        guard model.supportsThinking else { return nil }
        return (store.object(forKey: Key.thinkingByDefault) as? Bool) ?? model.defaultThinking ?? thinkingByDefault
    }
}

extension AppSettings: NewChatDefaults {}
