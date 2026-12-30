import Foundation

/// What a tool does, which decides what a chat's permission mode lets it do
/// (harness spec 3.2). The effect is the tool's, not the plugin's: one plugin
/// may offer a tool that reads and one that changes.
public enum ToolEffect: String, Sendable, Hashable, Codable, CaseIterable {
    /// Looks at data on this Mac (files, events, notes).
    case reads
    /// Sends a query out of this Mac (a web search, opening a page).
    case leavesMac
    /// Creates or edits something on this Mac (an event, a note, a draft).
    case changes
    /// Sends something to another person. Always asks; chats never send mail.
    case sends
    /// Deletes something. Always asks, like `sends`.
    case deletes
    /// Spends the person's money. Always asks, like `sends`.
    case buys

    var isWrite: Bool { self != .reads && self != .leavesMac }

    /// The label Settings › Tools shows beside the tool.
    public var label: String {
        switch self {
        case .reads: "Reads"
        case .leavesMac: "Leaves the Mac"
        case .changes: "Changes"
        case .sends: "Sends"
        case .deletes: "Deletes"
        case .buys: "Buys"
        }
    }

    /// Sending, deleting and buying ask every time, in every mode that allows them.
    public var alwaysAsks: Bool { self == .sends || self == .deletes || self == .buys }
}

/// A per-chat switch beside the composer's permission seat (D4). A plugin
/// with a chip offers its tools only while that chip is on.
public enum ToolChip: String, Sendable, Hashable, Codable, CaseIterable {
    case web
    case files
}

/// One tool a plugin offers: what the model sees, plus what the app needs to
/// decide and show.
public struct ToolSpec: Sendable, Hashable {
    /// Name, description and argument schema, as sent to the model.
    public var definition: ToolDefinition
    public var effect: ToolEffect
    /// "Search the web": Settings › Tools and the approval request.
    public var title: String
    /// A short note after the effect in Settings › Tools ("folders chosen in Find").
    public var note: String?
    /// The setting before the person picks one; nil follows the chat's mode.
    public var defaultSetting: ToolSetting?
    /// Whether the person may set the tool to Allow. False for a tool that
    /// asks per site or per connection: only "Allow for this chat" covers it.
    public var mayBeAllowed: Bool
    /// Whether a Read only chat may run it. False for a look-up that acts on
    /// what it looks at (pressing a button on a page).
    public var runsInReadOnly: Bool
    private var sendsOut: Bool

    /// - Parameter leavesMac: the call sends something out of this Mac as
    ///   well as its effect (a message, an order, a connection's tool).
    public init(definition: ToolDefinition, effect: ToolEffect, title: String, note: String? = nil,
                defaultSetting: ToolSetting? = nil, leavesMac: Bool = false, mayBeAllowed: Bool = true,
                runsInReadOnly: Bool = true) {
        self.definition = definition
        self.effect = effect
        self.title = title
        self.note = note
        self.defaultSetting = defaultSetting
        self.mayBeAllowed = mayBeAllowed
        self.runsInReadOnly = runsInReadOnly
        sendsOut = leavesMac
    }

    public var name: String { definition.name }

    /// A call sends something out of this Mac, whatever else it does. It runs
    /// only while Web is on in the chat and the app is not offline.
    public var leavesMac: Bool { sendsOut || effect == .leavesMac }

    /// What the person can choose for this tool in Settings › Tools.
    public var choices: [ToolSetting] {
        effect.alwaysAsks || !mayBeAllowed ? [.ask, .off] : [.ask, .allow, .off]
    }
}

/// The only tools a chat may use while a skill is on. It takes tools away and
/// never gives one: the chat's permission, Settings and Web decide as before.
public struct ToolLimit: Sendable, Hashable {
    /// What sets it, as a refusal names it ("the skill “trip-packing”").
    public var source: String
    /// The tools it allows. Nil: every tool that only looks.
    public var tools: Set<String>?
    /// Allowed beside them: what the limit's own instructions need.
    public var alsoAllowed: Set<String>
    /// What the model reads as long as the limit holds.
    public var instructions: String?

    public init(source: String, tools: Set<String>?, alsoAllowed: Set<String> = [], instructions: String? = nil) {
        self.source = source
        self.tools = tools
        self.alsoAllowed = alsoAllowed
        self.instructions = instructions
    }

    func names(_ tool: String) -> Bool { alsoAllowed.contains(tool) || tools?.contains(tool) == true }

    func allows(_ spec: ToolSpec) -> Bool {
        names(spec.name) || (tools == nil && !spec.effect.isWrite && spec.runsInReadOnly)
    }

    func refusal(tool title: String) -> String {
        "\(title) was not run: it is not one of the tools of \(source), which this chat is using. Go on without it, "
            + "and say what you could not do. The person can turn that off above the message field."
    }
}

/// Which limit each chat has. Read from any thread, for every call.
public protocol ChatLimiting: Sendable {
    /// Nil `chat`: the new chat on screen, not saved yet.
    func limit(for chat: UUID?) -> ToolLimit?
    /// The new chat on screen was saved as `chat`.
    @MainActor func savedNewChat(as chat: UUID)
    /// The person started another new chat.
    @MainActor func startedNewChat()
    @MainActor func forgetChat(_ chat: UUID)
}

/// What a tool row, a transcript line or an approval request shows for one
/// call. Kept apart from running the call so an old chat renders the same.
public enum ToolCardKind: String, Sendable, Hashable, Codable {
    case web
    case file
    case event
    case reminder
    case note
    case mailDraft
    case generic
}

/// One box to tick on an approval card: a sender to leave, say. The person's
/// ticks come back as ids in `ToolRunContext.chosen`.
public struct ToolChoice: Sendable, Hashable, Codable, Identifiable {
    public var id: String
    public var title: String
    /// Under the title: what ticking it covers. Never cut off.
    public var detail: String
    /// Ticked when the card opens.
    public var isOn: Bool

    public init(id: String, title: String, detail: String, isOn: Bool = true) {
        self.id = id
        self.title = title
        self.detail = detail
        self.isOn = isOn
    }
}

public struct ToolPresentation: Sendable, Hashable, Codable {
    /// What the call does, in a few words ("Search the web").
    public var title: String
    /// One line about this call (the query, the page, the event's name).
    public var summary: String
    public var kind: ToolCardKind
    /// A longer preview for an approval request (the note's text, the draft).
    public var preview: String?
    /// Parts of the preview to point out: private text that would leave.
    public var marks: [OutboundMark]?
    /// Boxes to tick on the approval card. The approval then covers the
    /// ticked ones alone, is never kept for the chat, and needs one of them.
    public var choices: [ToolChoice]?

    public init(title: String, summary: String, kind: ToolCardKind = .generic, preview: String? = nil) {
        self.title = title
        self.summary = summary
        self.kind = kind
        self.preview = preview
    }
}

/// What a plugin knows when the chat starts an answer.
public struct ToolSessionContext: Sendable, Hashable {
    /// Tools this session can actually use. Nil outside a registry.
    public var offeredTools: Set<String>?
    /// The chat, nil outside one (tests, a one-off ask).
    public var conversation: UUID?
    public var chips: Set<ToolChip>
    /// The chat is private as the answer starts: keep nothing of it on disk.
    /// It can be made private later in the answer; this does not change then.
    public var isPrivateChat: Bool

    public init(conversation: UUID?, chips: Set<ToolChip>, isPrivateChat: Bool = false) {
        self.conversation = conversation
        self.chips = chips
        self.isPrivateChat = isPrivateChat
    }
}

/// What a running call may use.
public struct ToolRunContext: Sendable {
    public var conversation: UUID?
    /// What `grantScope(for:)` named when the call was allowed: a session
    /// whose page can still move compares it at the moment it acts.
    public internal(set) var scope: String?
    /// The boxes the person ticked on this call's card. Nil when no card
    /// with boxes was answered: a tool that offers them then does nothing.
    public internal(set) var chosen: Set<String>?
    /// What the call is doing as it goes (the answer's step list).
    public var progress: @Sendable (ToolProgress) -> Void
    /// Recheck Stop, Web, Offline mode and permission after a preparatory
    /// lookup. Stop does not cancel a send that may already be in flight.
    public internal(set) var mayStillStart: @Sendable () async -> Bool = { true }
    /// The call led to a page it was not asked to open, such as a link it
    /// pressed: the page gets a row of its own in "What Mference sent".
    public internal(set) var opened: @Sendable (URL) -> Void = { _ in }
    /// Brings an area into the answer; only `find_tools` gets it.
    var bringIn: (@Sendable (_ area: String) async -> ToolOutcome)?

    public init(conversation: UUID?, progress: @escaping @Sendable (ToolProgress) -> Void = { _ in }) {
        self.conversation = conversation
        self.progress = progress
    }
}

/// A set of first-party tools (harness spec 3.2): Web, Files, and later
/// Calendar, Reminders, Notes and Mail. Not a public plugin API.
public protocol ToolPlugin: Sendable {
    /// Stable id ("web"); per-tool settings are keyed by tool name, not this.
    var id: String { get }
    /// "Web", for Settings › Tools.
    var title: String { get }
    /// An SF Symbol name.
    var symbol: String { get }
    /// The tools, in the order Settings and the model see them.
    var tools: [ToolSpec] { get }
    /// Changes when the same tools would act on something else (a connection
    /// signed in to another account). Used only for a live plugin, and
    /// compared before each of its calls (`LiveTool`).
    var revision: String { get }
    /// The chip that must be on for these tools; nil when none.
    var chip: ToolChip? { get }
    /// The area the tools belong to: a chat lists them, and reads their
    /// session's instructions, once the model asks for the area with
    /// `find_tools`. Several plugins may share one. Nil: always listed.
    var area: ToolArea? { get }
    /// The one tool of an area plugin that is always listed. A call to it
    /// that works brings in the rest of the area.
    var openingTool: String? { get }
    /// Whether the pipeline may cut long results to head and tail. False for
    /// tools whose results are fenced (web and file text between paired
    /// markers) and already bounded by the tool: a cut could split a fence.
    var mayShortenResults: Bool { get }
    /// The plugin for one answer, when what a call acts on depends on the
    /// chat (the page open in its browser). Only its `grantScope`, `outbound`
    /// and `approvalPresentation` may read that; id, tools, revision, area
    /// and `presentation(of:)` stay as they were. A look-up that leaves the
    /// Mac says all its card says in `outbound`: before it runs, only its
    /// scope and `outbound` are read again, not its card. Like `makeSession`,
    /// it runs for every answer and context estimate. By default the plugin
    /// itself.
    @MainActor func forAnswer(_ context: ToolSessionContext) -> any ToolPlugin
    /// A fresh session for one answer (sources numbered from 1), or nil when
    /// the plugin cannot run now (Find off, web search unavailable).
    @MainActor func makeSession(_ context: ToolSessionContext) -> (any ToolSession)?
    /// How a call shows. Must be pure: no I/O, no clock, the same call always
    /// gives the same presentation.
    func presentation(of call: ToolCall) -> ToolPresentation
    /// Check constraints between otherwise valid fields before asking for approval.
    func argumentProblem(_ call: ToolCall) -> String?
    /// The card the person answers when the call asks first: by default the
    /// pure `presentation(of:)`. A plugin may read what the call would act
    /// on (an event's day and time, say) so the person knows exactly what
    /// they allow. Must never ask for a permission or change anything.
    func approvalPresentation(of call: ToolCall) async -> ToolPresentation
    /// What "Allow for this chat" covers when it is narrower than the tool
    /// (one site, say), in words the card can show. The plugin's tools that
    /// only look things up share the grant; a call that changes something
    /// there is never allowed for the whole chat. Nil: the grant covers this
    /// tool.
    func grantScope(for call: ToolCall) -> String?
    /// The exact text a call that leaves the Mac would send, and where, after
    /// anything the tool does to its arguments first. Pure, but for today's
    /// date and, in a plugin made `forAnswer`, what the chat has open. Read
    /// again right before the call runs, which is refused when it changed. A
    /// call whose tool leaves the Mac and has none is refused.
    func outbound(for call: ToolCall) -> OutboundContent?
    /// The same once the person has ticked `chosen` on the card, for the
    /// record of what left.
    func outbound(for call: ToolCall, chosen: Set<String>) -> OutboundContent?
    /// Whether the tools' results are the person's own data (files, mail,
    /// events). True unless the plugin reads only public pages.
    var returnsPrivateText: Bool { get }
    /// Whether a call gets a row in "What Mference sent" when nobody was asked
    /// and it takes no private text to a new place. True unless it only looks
    /// around where the person can see it already (reading, scrolling or
    /// pressing on a page).
    func isRecorded(_ call: ToolCall) -> Bool
    /// The tools read what others wrote (a mail, a page, a service's answer)
    /// without asking. A text in it could talk the model into sending private
    /// text away, so they are offered, and run, only where the chat looks for
    /// that (`OpenAgentFeatures.asksBeforePrivateTextLeaves`).
    var needsPrivateTextCheck: Bool { get }
}

extension ToolPlugin {
    @MainActor public func forAnswer(_ context: ToolSessionContext) -> any ToolPlugin { self }

    public func argumentProblem(_ call: ToolCall) -> String? { nil }

    /// The row's presentation, with every argument of the call when the
    /// plugin gives no preview of its own.
    public func approvalPresentation(of call: ToolCall) async -> ToolPresentation {
        var shown = presentation(of: call)
        if shown.preview == nil {
            shown.preview = ToolPresentation.argumentDetails(call.arguments, besides: shown.summary)
        }
        return shown
    }

    public func grantScope(for call: ToolCall) -> String? { nil }
    public func outbound(for call: ToolCall) -> OutboundContent? { nil }
    public func outbound(for call: ToolCall, chosen: Set<String>) -> OutboundContent? { outbound(for: call) }
    public var returnsPrivateText: Bool { true }
    public var needsPrivateTextCheck: Bool { false }
    public func isRecorded(_ call: ToolCall) -> Bool { true }

    /// The grant that covers `call`; nil when none may (a change inside a
    /// scope: its card has no words for "this tool, on this site only").
    func grant(for call: ToolCall, spec: ToolSpec, scope: String?, live: LivePlugin?) -> ToolGrant? {
        guard let scope else { return .tool(call.name, live: live?.tool(spec)) }
        return spec.effect.isWrite ? nil : .scope(plugin: id, scope, live: live)
    }

    public var revision: String { "" }
    public var chip: ToolChip? { nil }
    public var area: ToolArea? { nil }
    public var openingTool: String? { nil }
    public var mayShortenResults: Bool { true }

    public func presentation(of call: ToolCall) -> ToolPresentation {
        let title = tools.first { $0.name == call.name }?.title ?? call.name
        return ToolPresentation(title: title, summary: ToolPresentation.argumentSummary(call.arguments))
    }
}

/// One answer's use of a plugin. Runs calls off the main actor.
public protocol ToolSession: Sendable {
    /// Instructions for the system turn, if the tools need any.
    func systemPrompt(now: Date) -> String?
    /// Runs one call. Never throws: failures become a tool message the model
    /// can read and a `.failed` step. For reads and web calls, cancelling the
    /// task asks the call to stop and return what it has; a change, send or
    /// delete is never cancelled by the pipeline and should finish what it
    /// started.
    func run(_ call: ToolCall, context: ToolRunContext) async -> ToolOutcome
}

extension ToolPresentation {
    /// Text from outside the app as one line of a question, so it cannot pass
    /// for another line of it, hide what follows or turn it around. Line
    /// breaks show as "⏎", a run of blanks as one space, and characters
    /// nobody sees (control, direction, zero width) are dropped. A text longer
    /// than `limit` keeps its start and end around the number of characters
    /// left out; nil keeps it whole.
    public static func line(_ text: String, limit: Int? = 300) -> String {
        var visible = String.UnicodeScalarView()
        for scalar in text.replacingOccurrences(of: "\r\n", with: "\n").unicodeScalars {
            if CharacterSet.newlines.contains(scalar) {
                visible.append(contentsOf: " ⏎ ".unicodeScalars)
            } else if scalar.properties.isWhitespace {
                visible.append(" ")
            } else if scalar.properties.generalCategory != .control, !scalar.properties.isDefaultIgnorableCodePoint {
                visible.append(scalar)
            }
        }
        // By scalar: one character can carry any number of marks.
        let line = Array(visible.split(separator: " ").joined(separator: " ".unicodeScalars))
        guard let limit, line.count > limit else { return String(String.UnicodeScalarView(line)) }
        let head = limit * 2 / 3, leftOut = line.count - limit
        let number = leftOut.formatted(.number.locale(Locale(identifier: "en_US")))
        return String(String.UnicodeScalarView(line.prefix(head)))
            + " … \(number) \(leftOut == 1 ? "character" : "characters") left out … "
            + String(String.UnicodeScalarView(line.suffix(limit - head)))
    }

    /// The string arguments of a call in key order, for a generic summary.
    static func argumentSummary(_ arguments: ToolJSON) -> String {
        guard case .object(let object) = arguments else { return "" }
        return line(object.keys.sorted().compactMap { key -> String? in
            guard case .string(let value)? = object[key] else { return nil }
            return value
        }.joined(separator: " · "))
    }

    /// Every argument of a call, one per line in key order and whole, so a
    /// question never hides a number, a nested value or the middle of a long
    /// one. Nil when `summary` already says it all.
    static func argumentDetails(_ arguments: ToolJSON, besides summary: String) -> String? {
        guard case .object(let object) = arguments, !object.isEmpty else { return nil }
        if object.count == 1, case .string(let value)? = object.values.first,
           line(value, limit: nil) == summary { return nil }
        return object.keys.sorted().map { key in
            let value = if case .string(let text)? = object[key] { text } else { (object[key] ?? .null).canonicalText }
            return "\(line(key, limit: nil)): \(line(value, limit: nil))"
        }.joined(separator: "\n")
    }
}
