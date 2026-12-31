import MferenceAppCore
import MferenceDesign
import SwiftUI

// Settings › Tools (board 7) and the metrics setting in Settings › Chat
// (board 4). The tool registry (team T) fills `ToolSettingsPage` through
// `Adapters/`; until then `HarnessPreviewTools` does.

/// Whether a tool runs, asks first, or is never offered to the model.
public enum ToolAccess: String, Sendable, Hashable, CaseIterable, Identifiable {
    case ask, allow, off

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .ask: "Ask"
        case .allow: "Allow"
        case .off: "Off"
        }
    }
}

/// What a tool does, which decides what each permission mode lets it do.
public enum ToolEffectKind: String, Sendable, Hashable, CaseIterable {
    /// Looks at local data.
    case reads
    /// Sends a query out (web search, opening a page).
    case leavesMac
    /// Creates or edits something on this Mac.
    case changes
    /// Sends something to another person. Always asks.
    case sends
    /// Removes something. Always asks.
    case deletes
    /// Spends money. Always asks.
    case buys

    public var title: String {
        switch self {
        case .reads: "Reads"
        case .leavesMac: "Leaves the Mac"
        case .changes: "Changes"
        case .sends: "Sends"
        case .deletes: "Deletes"
        case .buys: "Buys"
        }
    }

    /// Sending, deleting and buying always ask, so they cannot be set to Allow.
    public var allowedAccess: [ToolAccess] {
        self == .sends || self == .deletes || self == .buys ? [.ask, .off] : ToolAccess.allCases
    }
}

public struct ToolSettingEntry: Sendable, Hashable, Identifiable {
    public var id: String
    public var title: String
    public var effect: ToolEffectKind
    /// Extra words after the effect: "only when Web is on".
    public var detail: String?
    public var access: ToolAccess
    public var followsMode: Bool
    /// What the person can choose; by default what the effect allows.
    public var allowedAccess: [ToolAccess]
    public var accessLabel: String {
        followsMode ? "Follows chat · " + access.title : access.title
    }

    public init(id: String, title: String, effect: ToolEffectKind, detail: String? = nil, access: ToolAccess,
                followsMode: Bool = false, allowedAccess: [ToolAccess]? = nil) {
        self.id = id
        self.title = title
        self.effect = effect
        self.detail = detail
        self.access = access
        self.followsMode = followsMode
        self.allowedAccess = allowedAccess ?? effect.allowedAccess
    }

    /// "Leaves the Mac · only when Web is on".
    public var subtitle: String {
        [effect.title, detail].compactMap { $0 }.joined(separator: " · ")
    }
}

public struct ToolPluginSettings: Sendable, Hashable, Identifiable {
    public var id: String
    public var title: String
    public var systemImage: String
    /// Added in this release: a "New" badge.
    public var isNew: Bool
    /// A line under the tools ("Chats never send mail.").
    public var footnote: String?
    public var tools: [ToolSettingEntry]

    public init(id: String, title: String, systemImage: String, isNew: Bool = false, footnote: String? = nil,
                tools: [ToolSettingEntry]) {
        self.id = id
        self.title = title
        self.systemImage = systemImage
        self.isNew = isNew
        self.footnote = footnote
        self.tools = tools
    }
}

/// Settings › Tools' state.
public protocol ToolSettingsPage: AnyObject, Observable {
    /// Where new chats' permission seat starts (D2: Ask first).
    var defaultPermissionMode: ComposerPermissionMode { get set }
    var plugins: [ToolPluginSettings] { get }
    /// Ignored when `access` is not allowed for the tool's effect.
    func setAccess(_ access: ToolAccess, for toolID: String)
    func resetAccess(for toolID: String)
}

/// Settings › Tools: the permission new chats start with, then each plugin's
/// tools with Ask / Allow / Off.
struct ToolsSettingsSection: View {
    let tools: (any ToolSettingsPage)?
    /// Allow changes for every new chat waits for this confirmation.
    @State private var confirmingDefault: ComposerPermissionMode?

    static let subtitle = "Follows chat shows what the default mode does. Allow skips approval even in Ask first. Read only always blocks changes. Off removes a tool from chat."
    static let allowChangesTitle = "Start new chats with Allow changes?"
    static let allowChangesMessage = "New chats can make changes without asking unless a tool is set to Ask or Off. Sending and deleting still ask every time."

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            if let tools {
                MFCard {
                    MFListRow("Default permission", subtitle: "Wider access applies only to new chats. Stricter defaults also limit existing chats without an override.") {
                        Picker("Default permission", selection: Binding(
                            get: { tools.defaultPermissionMode },
                            set: { mode in
                                switch PermissionSeatPick.resolve(mode, current: tools.defaultPermissionMode,
                                                                  confirmedBefore: false) {
                                case .nothing: confirmingDefault = nil
                                case .confirm(let target): confirmingDefault = target
                                case .apply(let target):
                                    tools.defaultPermissionMode = target
                                    confirmingDefault = nil
                                }
                            })) {
                            ForEach(ComposerPermissionMode.allCases) { mode in
                                Text(mode.title).tag(mode)
                            }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .fixedSize()
                    }
                }
                if let target = confirmingDefault {
                    // Inline, with no default button: Return never makes
                    // Allow changes the default for new chats.
                    MFCard {
                        VStack(alignment: .leading, spacing: MFSpacing.s) {
                            Text(Self.allowChangesTitle)
                                .font(MFFont.bodySmallEmphasis)
                                .foregroundStyle(MFColor.ink)
                                .accessibilityAddTraits(.isHeader)
                            Text(Self.allowChangesMessage)
                                .font(MFFont.preview)
                                .foregroundStyle(MFColor.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            HStack(spacing: MFSpacing.s) {
                                Spacer(minLength: 0)
                                Button("Cancel") { confirmingDefault = nil }
                                    .buttonStyle(.mfSecondary)
                                Button(target.title) {
                                    tools.defaultPermissionMode = target
                                    confirmingDefault = nil
                                }
                                .buttonStyle(.mfPrimary)
                            }
                        }
                        .padding(MFSpacing.comfortable)
                    }
                }
                ForEach(tools.plugins) { plugin in
                    pluginCard(plugin, tools: tools)
                }
            } else {
                MFCard { MFListRow("Tools", subtitle: "Not available in this build yet.") }
            }
        }
    }

    private func pluginCard(_ plugin: ToolPluginSettings, tools: any ToolSettingsPage) -> some View {
        MFCard {
            HStack(spacing: MFSpacing.s) {
                Image(systemName: plugin.systemImage)
                    .foregroundStyle(MFColor.secondary)
                    .accessibilityHidden(true)
                Text(plugin.title)
                    .font(MFFont.rowTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                if plugin.isNew {
                    MFBadge(.custom("New", .accent))
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, MFSpacing.l)
            .padding(.vertical, MFSpacing.compact)
            ForEach(plugin.tools) { tool in
                MFListRow(tool.title, subtitle: tool.subtitle) {
                    ToolAccessMenu(tool: tool, onChange: { tools.setAccess($0, for: tool.id) },
                                   onReset: { tools.resetAccess(for: tool.id) })
                }
            }
            if let footnote = plugin.footnote {
                Text(footnote)
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, MFSpacing.l)
                    .padding(.vertical, MFSpacing.compact)
            }
        }
    }
}

/// "Allow ⌄": a tool's access, chosen from what its effect allows.
struct ToolAccessMenu: View {
    let tool: ToolSettingEntry
    let onChange: (ToolAccess) -> Void
    let onReset: () -> Void

    var body: some View {
        Menu {
            Button(action: onReset) {
                if tool.followsMode {
                    Label("Follows chat", systemImage: "checkmark")
                } else {
                    Text("Use default")
                }
            }
            Divider()
            ForEach(tool.allowedAccess) { access in
                Button {
                    onChange(access)
                } label: {
                    if !tool.followsMode && access == tool.access {
                        Label(access.title, systemImage: "checkmark")
                    } else {
                        Text(access.title)
                    }
                }
            }
        } label: {
            HStack(spacing: MFSpacing.xs) {
                Text(tool.accessLabel)
                Image(systemName: "chevron.down").imageScale(.small)
            }
            .font(MFFont.caption)
            .foregroundStyle(tool.access == .ask ? MFColor.preview : MFColor.secondary)
            .padding(.horizontal, MFSpacing.compact)
            .padding(.vertical, MFSpacing.xs)
            .background(tool.access == .ask ? MFColor.previewFill : MFColor.fill,
                        in: RoundedRectangle(cornerRadius: MFRadius.s))
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel(tool.title)
        .accessibilityValue(tool.accessLabel)
        .accessibilityHint(tool.allowedAccess.contains(.allow) ? "Ask, Allow or Off" : "Ask or Off. This tool always asks")
    }
}

/// Settings › Chat: the metrics row under the composer (D3).
struct ChatSettingsSection: View {
    @AppStorage(DocumentCache.preference) private var keepDocument = false
    @AppStorage(EngineService.qwenPagingKey) private var qwenPaging = false
    @AppStorage(MetricsRowStyle.storageKey) private var metricsStyle: MetricsRowStyle = MetricsRowStyle.defaultStyle

    static let subtitle = "How chats look and what they show."

    var body: some View {
        MFCard {
            MFListRow("Swift-Qwen4 rolling context (experimental)",
                      subtitle: "Long text chats can use encrypted temporary storage when memory is tight. This can slow replies. Private chats and images are excluded.") {
                Toggle("Swift-Qwen4 rolling context", isOn: $qwenPaging)
                    .labelsHidden()
            }
            MFListRow("Reuse the last long chat after restart",
                      subtitle: "\(AppModel.gemma4_12b.name), MiniCPM5 15B and \(AppModel.k2Horizon_3_7b.name) can save one encrypted text prefix on this Mac, up to 8 GiB. Private chats are excluded. Turning this off clears the file.") {
                Toggle("Reuse the last long chat after restart", isOn: $keepDocument)
                    .labelsHidden()
                    .onChange(of: keepDocument) { _, enabled in
                        if !enabled { DocumentCache.clear() }
                    }
            }
            MFListRow("Metrics under the composer",
                      subtitle: "Speed, prompt-cache reuse and how full the context is. Exact counts come from the engine; estimates show “~”.") {
                Picker("Metrics under the composer", selection: $metricsStyle) {
                    ForEach(MetricsRowStyle.allCases) { style in
                        Text(style.title).tag(style)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
            }
        }
    }
}
