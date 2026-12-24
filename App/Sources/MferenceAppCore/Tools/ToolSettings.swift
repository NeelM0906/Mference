import Foundation
import Observation

/// The saved tool choices: the permission mode for new chats, each chat's
/// mode, and the per-tool settings (Settings › Tools). Saved as soon as they
/// change.
@MainActor
@Observable
public final class ToolSettings {
    public enum Key {
        public static let defaultPermissionMode = "toolPermissionDefault"
        /// JSON object: tool name → "ask" | "allow" | "off".
        public static let toolSettings = "toolSettings"
        /// JSON object: chat id → mode.
        public static let chatPermissionModes = "toolPermissionChats"
        static let startingModes = "toolPermissionStartingModes"
        static let legacyReadOnly = "toolPermissionLegacyReadOnly"
    }

    @ObservationIgnored private let store: any SettingsStore
    /// Told after the default mode or a tool's choice changes, so a running
    /// answer decides its next call on the new values.
    enum Change {
        case tool(String)
        case mode(conversation: UUID?, previous: ToolPermissionMode)
    }
    @ObservationIgnored private var changeHandlers: [@MainActor (Change) -> Void] = []

    /// The mode new chats start in.
    public var defaultMode: ToolPermissionMode {
        didSet {
            guard oldValue != defaultMode else { return }
            // Tightening applies immediately to chats without explicit
            // choices. Widening applies only to new chats, even on relaunch.
            if defaultMode.rank < oldValue.rank {
                startingModes = startingModes.mapValues { $0.rank > defaultMode.rank ? defaultMode : $0 }
                saveStartingModes()
            }
            if defaultMode == .readOnly || oldValue == .readOnly {
                legacyReadOnly = true
                store.set(true, forKey: Key.legacyReadOnly)
            }
            store.set(defaultMode.rawValue, forKey: Key.defaultPermissionMode)
            changed(.mode(conversation: nil, previous: oldValue))
        }
    }

    /// The person's per-tool choices; a tool missing here uses its default.
    public private(set) var toolSettings: [String: ToolSetting]
    private var chatModes: [UUID: ToolPermissionMode]
    private var startingModes: [UUID: ToolPermissionMode]
    private var legacyReadOnly: Bool

    public init(store: any SettingsStore) {
        self.store = store
        defaultMode = (store.object(forKey: Key.defaultPermissionMode) as? String)
            .flatMap(ToolPermissionMode.init(rawValue:)) ?? .default
        toolSettings = Self.decode([String: ToolSetting].self, store.object(forKey: Key.toolSettings)) ?? [:]
        legacyReadOnly = store.object(forKey: Key.legacyReadOnly) as? Bool == true
        startingModes = Self.decode([UUID: ToolPermissionMode].self, store.object(forKey: Key.startingModes)) ?? [:]
        let modes = Self.decode([String: ToolPermissionMode].self, store.object(forKey: Key.chatPermissionModes)) ?? [:]
        chatModes = Dictionary(modes.compactMap { key, mode in UUID(uuidString: key).map { ($0, mode) } },
                               uniquingKeysWith: { first, _ in first })
    }

    /// Sets a tool's choice; nil goes back to the tool's default.
    public func setSetting(_ setting: ToolSetting?, for tool: String) {
        guard toolSettings[tool] != setting else { return }
        toolSettings[tool] = setting
        store.set(Self.encode(toolSettings), forKey: Key.toolSettings)
        changed(.tool(tool))
    }

    /// Calls `handler` after every change to the default mode or a tool's
    /// choice (Settings › Tools).
    public func onChange(_ handler: @escaping @MainActor () -> Void) {
        observeChanges { _ in handler() }
    }

    func observeChanges(_ handler: @escaping @MainActor (Change) -> Void) {
        changeHandlers.append(handler)
    }

    private func changed(_ change: Change) {
        for handler in changeHandlers { handler(change) }
    }

    /// Unpinned chats from older versions never receive automatic changes
    /// through a global default. Preserve all explicit user choices.
    public func mode(for conversation: UUID) -> ToolPermissionMode {
        if let mode = chatModes[conversation] { return mode }
        let baseline = startingModes[conversation] ?? (legacyReadOnly ? .readOnly : .askFirst)
        return baseline.rank < defaultMode.rank ? baseline : defaultMode
    }

    /// Starts a chat at the current default, or explicitly resets one to it.
    func useDefault(for conversation: UUID) {
        let previous = mode(for: conversation)
        startingModes[conversation] = defaultMode
        saveStartingModes()
        if chatModes.removeValue(forKey: conversation) != nil { saveChatModes() }
        changed(.mode(conversation: conversation, previous: previous))
    }

    private func saveStartingModes() {
        store.set(Self.encode(startingModes), forKey: Key.startingModes)
    }

    public func setMode(_ mode: ToolPermissionMode, for conversation: UUID) {
        let previous = self.mode(for: conversation)
        chatModes[conversation] = mode
        saveChatModes()
        changed(.mode(conversation: conversation, previous: previous))
    }

    public func hasOverride(for conversation: UUID) -> Bool {
        chatModes[conversation] != nil
    }

    /// A deleted chat's mode.
    public func forgetChat(_ conversation: UUID) {
        let previous = mode(for: conversation)
        if startingModes.removeValue(forKey: conversation) != nil { saveStartingModes() }
        if chatModes.removeValue(forKey: conversation) != nil { saveChatModes() }
        changed(.mode(conversation: conversation, previous: previous))
    }

    /// What one answer in `conversation` asks the registry for.
    /// `sources`: what earlier answers in the chat cited, oldest first, so
    /// the chat's source numbers carry on.
    public func request(conversation: UUID?, chips: Set<ToolChip>, sources: [ChatCitation] = []) -> ToolRequest {
        ToolRequest(conversation: conversation, mode: conversation.map(mode(for:)) ?? defaultMode, chips: chips,
                    settings: toolSettings, sources: sources)
    }

    private func saveChatModes() {
        let modes = Dictionary(uniqueKeysWithValues: chatModes.map { ($0.key.uuidString, $0.value) })
        store.set(Self.encode(modes), forKey: Key.chatPermissionModes)
    }

    private static func decode<T: Decodable>(_ type: T.Type, _ value: Any?) -> T? {
        guard let string = value as? String, let data = string.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }

    private static func encode<T: Encodable>(_ value: T) -> String? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return (try? encoder.encode(value)).flatMap { String(data: $0, encoding: .utf8) }
    }
}

/// The Settings › Tools page (canvas board 7): the default mode and each
/// plugin's tools with their effect and Ask / Allow / Off.
@MainActor
@Observable
public final class ToolSettingsModel {
    public struct Row: Sendable, Hashable, Identifiable {
        public var id: String { toolName }
        public var toolName: String
        public var title: String
        /// "Leaves the Mac · only when Web is on".
        public var detail: String
        public var effect: ToolEffect
        /// What the tool does in a chat in the default mode, or the person's choice.
        public var setting: ToolSetting
        /// No choice made: the chat's mode decides (`setting` shows what the
        /// default mode does).
        public var followsMode: Bool
        /// Allow is not offered for tools that send, delete or buy, nor for
        /// tools that ask per site or connection.
        public var choices: [ToolSetting]
    }

    public struct Section: Sendable, Hashable, Identifiable {
        public var id: String
        public var title: String
        public var symbol: String
        public var rows: [Row]
        /// A line under the rows ("Chats never send mail").
        public var footnote: String?
    }

    @ObservationIgnored private let registry: ToolRegistry
    public let settings: ToolSettings
    /// Footnotes by plugin id.
    @ObservationIgnored private let footnotes: [String: String]

    public init(registry: ToolRegistry, settings: ToolSettings, footnotes: [String: String] = [:]) {
        self.registry = registry
        self.settings = settings
        self.footnotes = footnotes
    }

    public var defaultMode: ToolPermissionMode {
        get { settings.defaultMode }
        set { settings.defaultMode = newValue }
    }

    public var sections: [Section] {
        registry.listing.map { plugin, tools in
            Section(id: plugin.id, title: plugin.title, symbol: plugin.symbol,
                    rows: tools.map(row(for:)), footnote: footnotes[plugin.id])
        }
    }

    public func set(_ setting: ToolSetting, for tool: String) {
        guard let spec = registry.lookup(tool: tool)?.spec else { return }
        let choice = spec.choices.contains(setting) ? setting : .ask
        // Choosing what the tool already does by default keeps following it.
        settings.setSetting(choice == spec.defaultSetting ? nil : choice, for: tool)
    }

    /// Back to the tool's default.
    public func reset(_ tool: String) {
        settings.setSetting(nil, for: tool)
    }

    private func row(for spec: ToolSpec) -> Row {
        let chosen = settings.toolSettings[spec.name] ?? spec.defaultSetting
        let shown: ToolSetting
        if let chosen {
            shown = spec.choices.contains(chosen) ? chosen : .ask
        } else {
            switch ToolPermissionPolicy.rule(for: spec.effect, in: settings.defaultMode) {
            case .runs where settings.defaultMode == .readOnly && !spec.runsInReadOnly: shown = .off
            case .runs: shown = spec.mayBeAllowed ? .allow : .ask
            case .asks: shown = .ask
            case .never: shown = .off
            }
        }
        var detail = spec.effect.label
        if spec.leavesMac { detail += " · only when Web is on" }
        if let note = spec.note { detail += " · " + note }
        return Row(toolName: spec.name, title: spec.title, detail: detail, effect: spec.effect, setting: shown,
                   followsMode: chosen == nil,
                   choices: spec.choices)
    }
}
