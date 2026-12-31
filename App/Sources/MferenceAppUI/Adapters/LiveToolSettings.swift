import MferenceAppCore
import Observation

/// Settings › Tools over the tool pipeline's page model (`ToolSettingsModel`):
/// the permission new chats start in, and every plugin's tools with
/// Ask / Allow / Off, saved as soon as they change.
@Observable
public final class LiveToolSettings: ToolSettingsPage {
    @ObservationIgnored let model: ToolSettingsModel

    public init(model: ToolSettingsModel) {
        self.model = model
    }

    /// Lines under a plugin's tools, by plugin id.
    static let footnotes = [
        "browser": "Turn on Web in chat to open a temporary window. Sites can see what goes into their fields. Take over for passwords, codes and purchases. Closing the window clears its site data.",
        "mail": "Chats never send mail. You send drafts from Mail.",
        "mail-tools": mailTools(errands: OpenAgentFeatures.mailErrands),
    ]

    static func mailTools(errands: Bool) -> String {
        errands ? "Unsubscribing always asks first. Only senders you approve on the card are contacted."
            : "Reads Apple Mail on this Mac when an answer needs it. Cannot send, move or delete."
    }

    /// Every tool any chat can have, with the chat's saved choices. Build it
    /// once per Settings visit: the registry is made here.
    public convenience init(chat: ChatViewModel) {
        self.init(model: ToolSettingsModel(registry: chat.settingsRegistry(), settings: chat.toolSettings,
                                           footnotes: Self.footnotes))
    }

    public var defaultPermissionMode: ComposerPermissionMode {
        get { LiveChatMapping.mode(model.defaultMode) }
        set { model.defaultMode = LiveChatMapping.mode(newValue) }
    }

    public var plugins: [ToolPluginSettings] {
        model.sections.map { section in
            ToolPluginSettings(id: section.id, title: section.title, systemImage: section.symbol,
                               footnote: section.footnote, tools: section.rows.map(Self.entry))
        }
    }

    public func setAccess(_ access: ToolAccess, for toolID: String) {
        guard let row = model.sections.lazy.flatMap(\.rows).first(where: { $0.toolName == toolID }),
              let setting = ToolSetting(rawValue: access.rawValue), row.choices.contains(setting) else { return }
        model.set(setting, for: toolID)
    }

    public func resetAccess(for toolID: String) {
        model.reset(toolID)
    }

    static func entry(_ row: ToolSettingsModel.Row) -> ToolSettingEntry {
        // The row's detail starts with the effect, which the entry shows itself.
        let prefix = row.effect.label + " · "
        let extra = row.detail.hasPrefix(prefix) ? String(row.detail.dropFirst(prefix.count)) : nil
        return ToolSettingEntry(id: row.toolName, title: row.title, effect: effect(row.effect), detail: extra,
                                access: ToolAccess(rawValue: row.setting.rawValue) ?? .ask, followsMode: row.followsMode,
                                allowedAccess: row.choices.compactMap { ToolAccess(rawValue: $0.rawValue) })
    }

    static func effect(_ effect: ToolEffect) -> ToolEffectKind {
        switch effect {
        case .reads: .reads
        case .leavesMac: .leavesMac
        case .changes: .changes
        case .sends: .sends
        case .deletes: .deletes
        case .buys: .buys
        }
    }
}
