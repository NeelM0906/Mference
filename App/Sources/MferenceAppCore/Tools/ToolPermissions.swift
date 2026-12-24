import Foundation

/// What a chat's tools may do without asking (harness spec 3.2, D2). Per
/// chat; new chats start from the default in Settings › Tools.
public enum ToolPermissionMode: String, Sendable, Hashable, Codable, CaseIterable {
    /// Tools can look, never change or send.
    case readOnly
    /// Asks before each change (the default).
    case askFirst
    /// Changes on this Mac run; sending, deleting and buying still ask.
    case allowChanges

    public static let `default` = ToolPermissionMode.askFirst

    var rank: Int {
        switch self {
        case .readOnly: 0
        case .askFirst: 1
        case .allowChanges: 2
        }
    }

    public var title: String {
        switch self {
        case .readOnly: "Read only"
        case .askFirst: "Ask first"
        case .allowChanges: "Allow changes"
        }
    }

    public var detail: String {
        switch self {
        case .readOnly: "Tools can look, never change or send"
        case .askFirst: "Asks before changes unless a tool is allowed"
        case .allowChanges: "Changes can run automatically. Sending, deleting and buying always ask."
        }
    }

    /// An SF Symbol name.
    public var symbol: String {
        switch self {
        case .readOnly: "eye"
        case .askFirst: "hand.raised"
        case .allowChanges: "checkmark.shield"
        }
    }

    /// Choosing it shows a one-time confirmation first.
    public var needsConfirmation: Bool { self == .allowChanges }
}

/// The person's per-tool choice in Settings › Tools.
public enum ToolSetting: String, Sendable, Hashable, Codable, CaseIterable {
    /// Asks before every call, whatever the mode allows, until the person
    /// answers "Allow for this chat" in a chat (never for sends and deletes).
    case ask
    /// Runs without asking where the mode allows the effect at all (never in
    /// Read only for a change; sends and deletes still ask).
    case allow
    /// Never offered to the model.
    case off

    public var title: String {
        switch self {
        case .ask: "Ask"
        case .allow: "Allow"
        case .off: "Off"
        }
    }
}

/// Why a call is not run.
public enum ToolRefusal: Sendable, Hashable {
    /// The chat is Read only and the tool changes, sends or deletes.
    case readOnly
    /// The tool is Off in Settings › Tools.
    case turnedOff
    /// The tool leaves the Mac and the chat's Web chip is off.
    case webOff
    /// The tool leaves the Mac and web search is off in Settings.
    case webOffInSettings
    /// The tool leaves the Mac and the app is in Offline mode.
    case offline
    /// The plugin's chip is off (Files) or it cannot run now.
    case unavailable

    /// Not offered to the model at all (a call to it is still refused).
    public var hidesTool: Bool { self != .readOnly }

    /// The tool message the model reads.
    public func message(tool title: String) -> String {
        switch self {
        case .readOnly:
            "\(title) was not run: this chat is set to Read only, so tools may look but not change or send "
                + "anything. Say what you would have done; the person can change the chat's permission."
        case .turnedOff:
            "\(title) is turned off in Settings, so it was not run. Answer without it."
        case .webOff:
            "\(title) needs the web, and web search is off in this chat. Answer without it."
        case .webOffInSettings:
            "\(title) needs the web, and web search is turned off in Settings, so it was not run. Answer without it."
        case .offline:
            "\(title) needs the web, and Offline mode is on, so it was not run. Answer without it."
        case .unavailable:
            "\(title) is not available in this chat right now. Answer without it."
        }
    }
}

/// Whether the app lets anything leave the Mac now, whatever a chat's own Web
/// chip says.
public enum WebAccess: Sendable, Hashable {
    case open
    /// Web search is off in Settings.
    case offInSettings
    case offline
}

/// What happens to one call.
public enum ToolDecision: Sendable, Hashable {
    case run
    /// Ask the person; `mayAllowForChat` offers "Allow for this chat".
    case ask(mayAllowForChat: Bool)
    case refuse(ToolRefusal)

    public var isOffered: Bool {
        if case .refuse(let refusal) = self { return !refusal.hidesTool }
        return true
    }
}

/// The mode × effect table (canvas board 3) with per-tool settings and
/// "allow for this chat" grants on top. Pure.
public enum ToolPermissionPolicy {
    /// What the mode alone says about an effect.
    public enum ModeRule: Sendable, Hashable {
        case runs
        case asks
        case never
    }

    public static func rule(for effect: ToolEffect, in mode: ToolPermissionMode) -> ModeRule {
        switch (effect, mode) {
        case (.reads, _), (.leavesMac, _): .runs
        case (.changes, .readOnly), (.sends, .readOnly), (.deletes, .readOnly), (.buys, .readOnly): .never
        case (.changes, .askFirst): .asks
        case (.changes, .allowChanges): .runs
        case (.sends, _), (.deletes, _), (.buys, _): .asks
        }
    }

    /// - Parameters:
    ///   - setting: the tool's effective setting; nil follows the mode.
    ///   - webEnabled: the chat's Web chip (every tool that leaves the Mac needs it).
    ///   - grantedForChat: the person chose "Allow for this chat" for this call.
    public static func decide(spec: ToolSpec, mode: ToolPermissionMode, setting: ToolSetting?,
                              webEnabled: Bool, grantedForChat: Bool = false) -> ToolDecision {
        let effect = spec.effect
        if setting == .off { return .refuse(.turnedOff) }
        if spec.leavesMac, !webEnabled { return .refuse(.webOff) }
        let rule = rule(for: effect, in: mode)
        if rule == .never || mode == .readOnly && !spec.runsInReadOnly { return .refuse(.readOnly) }
        let asks: Bool
        switch setting {
        case .ask?: asks = true
        case .allow?: asks = effect.alwaysAsks || !spec.mayBeAllowed
        case .off?, nil: asks = rule == .asks || !spec.mayBeAllowed
        }
        guard asks else { return .run }
        if grantedForChat, !effect.alwaysAsks { return .run }
        return .ask(mayAllowForChat: !effect.alwaysAsks)
    }
}
