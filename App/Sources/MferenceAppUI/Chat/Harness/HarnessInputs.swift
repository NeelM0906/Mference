import Foundation
import MferenceAppCore
import SwiftUI

// View-facing inputs for composer v2 and the long-chat rows (harness adoption
// spec, sections 3.3 and 5). The views read only these protocols and values;
// the chat runtime (team R) and the tool registry (team T) fill them through
// `Adapters/` once their work lands. Until then `HarnessPreview` drives them.
// Everything here is pure: no I/O, no clock, so it is tested model-free.

// MARK: - Permission seat

/// What the chat's tools may do without asking, per chat (owner decision D2).
public enum ComposerPermissionMode: String, Sendable, Hashable, CaseIterable, Identifiable {
    case readOnly
    case askFirst
    case allowChanges

    /// New chats start here unless Settings › Tools says otherwise (D2).
    public static let defaultMode: ComposerPermissionMode = .askFirst

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .readOnly: "Read only"
        case .askFirst: "Ask first"
        case .allowChanges: "Allow changes"
        }
    }

    /// The one line under the mode in the seat's menu.
    public var summary: String {
        switch self {
        case .readOnly: "Tools can look, never change or send"
        case .askFirst: "Asks before changes unless a tool is allowed"
        case .allowChanges: "Changes can run automatically. Sending and deleting always ask."
        }
    }

    public var systemImage: String {
        switch self {
        case .readOnly: "eye"
        case .askFirst: "hand.raised"
        case .allowChanges: "checkmark.shield"
        }
    }

    /// Whether choosing this mode asks for a confirmation first.
    public var needsConfirmation: Bool { self == .allowChanges }

    /// The confirmation shown the first time Allow changes is picked in a chat.
    public static let confirmationTitle = "Allow changes in this chat?"
    public static let confirmationMessage =
        "Mference can make changes without asking unless a tool is set to Ask or Off. Sending and deleting still ask every time."
}

/// The permission seat's state for one chat.
public protocol PermissionSeatModel: AnyObject, Observable {
    var permissionMode: ComposerPermissionMode { get }
    var permissionConversation: UUID? { get }
    var resetMode: ComposerPermissionMode? { get }
    func resetPermissionMode()
    /// Whether this chat has already confirmed Allow changes once.
    var hasConfirmedAllowChanges: Bool { get }
    /// Sets the mode. The seat confirms Allow changes before calling this.
    func setPermissionMode(_ mode: ComposerPermissionMode)
}

extension PermissionSeatModel {
    public var permissionConversation: UUID? { nil }
    public var resetMode: ComposerPermissionMode? { nil }
    public func resetPermissionMode() {}
}

/// What picking a mode in the seat does: set it at once, or confirm first.
public enum PermissionSeatPick: Equatable, Sendable {
    case apply(ComposerPermissionMode)
    case confirm(ComposerPermissionMode)
    case nothing

    /// Allow changes asks only the first time in a chat; the current mode
    /// picked again changes nothing.
    public static func resolve(_ mode: ComposerPermissionMode, current: ComposerPermissionMode,
                               confirmedBefore: Bool) -> PermissionSeatPick {
        if mode == current { return .nothing }
        if mode.needsConfirmation && !confirmedBefore { return .confirm(mode) }
        return .apply(mode)
    }
}

/// Return in the permission menu picks the highlighted mode, but never
/// "Allow changes" and never its confirmation: the broadest grant takes a
/// click, so a pointer resting on its row plus Return grants nothing.
public enum PermissionSeatKeys {
    public enum Outcome: Equatable, Sendable { case nothing, pick(ComposerPermissionMode) }

    public static func returnKey(confirming: ComposerPermissionMode?, highlighted: ComposerPermissionMode) -> Outcome {
        guard confirming == nil, highlighted != .allowChanges else { return .nothing }
        return .pick(highlighted)
    }
}

// MARK: - Model seat

/// The small fact on the right of a model row.
public enum ModelSeatFact: Sendable, Hashable {
    case loaded
    case onThisMac
    case loading
    case unloading
    /// Not installed: the row offers the model library.
    case download
    /// Local-only files can be checked or repaired from the model library.
    case manage
    /// Present but cannot run; the text says why ("Turned off").
    case unavailable(String)

    public var title: String {
        switch self {
        case .loaded: "Loaded"
        case .onThisMac: "On this Mac"
        case .loading: "Loading"
        case .unloading: "Unloading"
        case .download: "Download"
        case .manage: "Open Models"
        case .unavailable(let status): status
        }
    }

    /// Whether picking the row switches the chat to it.
    public var isPickable: Bool {
        switch self {
        case .loaded, .onThisMac, .unloading: true
        case .loading, .download, .manage, .unavailable: false
        }
    }

    public var opensLibrary: Bool { self == .download || self == .manage }

    /// Today's picker states, as the seat names them.
    public init(_ availability: ModelAvailability) {
        switch availability {
        case .loaded: self = .loaded
        case .ready: self = .onThisMac
        case .loading: self = .loading
        case .unloading: self = .unloading
        case .notInstalled: self = .download
        }
    }
}

/// The thinking setting a model reads (owner decision D5: only for models
/// whose template reads it).
public enum ThinkingLevel: String, Sendable, Hashable, CaseIterable, Identifiable {
    case off, on, low, medium, high

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .off: "Off"
        case .on: "On"
        case .low: "Low"
        case .medium: "Medium"
        case .high: "High"
        }
    }

    public var summary: String {
        switch self {
        case .off: "No separate thinking step"
        case .on: "Thinks before answering. The reply may take longer to appear."
        case .low: "Thinks briefly"
        case .medium: "Thinks a while on hard questions"
        case .high: "Thinks longest: best on the hardest questions"
        }
    }

    /// Off / On for a switch, Low / Medium / High for effort levels.
    public static let switchChoices: [ThinkingLevel] = [.off, .on]
    public static let effortChoices: [ThinkingLevel] = [.low, .medium, .high]
}

/// The model seat's state for one chat.
public protocol ModelSeatModel: AnyObject, Observable {
    var currentModel: AppModel { get }
    /// Every model the seat lists, in no particular order (grouping sorts).
    var offeredModels: [AppModel] { get }
    func fact(for model: AppModel) -> ModelSeatFact
    /// The current model's choices; empty hides the Thinking row (D5).
    var thinkingChoices: [ThinkingLevel] { get }
    var thinking: ThinkingLevel { get }
    /// Switches the chat's model; today's behavior unloads the current one first.
    func selectModel(_ model: AppModel)
    /// Applies from the next message; a running answer keeps its setting.
    func setThinking(_ level: ThinkingLevel)
}

/// The model seat menu's search and grouping.
public enum ModelSeatList {
    /// The search field shows once there are more than four models.
    public static let searchThreshold = 4

    public static func showsSearch(modelCount: Int) -> Bool { modelCount > searchThreshold }

    /// Groups as today's picker (`ModelPickerGrouping`), filtered by `query`
    /// on the model's name and detail, case and accents ignored. Empty groups drop.
    public static func sections(for models: [AppModel], grouping: ModelPickerGrouping,
                                query: String) -> [ModelPickerGrouping.Section] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let matching = needle.isEmpty ? models : models.filter {
            $0.name.range(of: needle, options: [.caseInsensitive, .diacriticInsensitive]) != nil
                || $0.shortName.range(of: needle, options: [.caseInsensitive, .diacriticInsensitive]) != nil
                || $0.detail.range(of: needle, options: [.caseInsensitive, .diacriticInsensitive]) != nil
        }
        return grouping.sections(for: matching)
    }

    /// The rows in keyboard order.
    public static func rows(_ sections: [ModelPickerGrouping.Section]) -> [AppModel] {
        sections.flatMap(\.models)
    }

    /// The trigger adds a label when thinking is enabled.
    public static func triggerDetail(thinking: ThinkingLevel, choices: [ThinkingLevel]) -> String? {
        guard !choices.isEmpty, thinking != .off else { return nil }
        return thinking == .on ? "Thinking" : "Thinking \(thinking.title.lowercased())"
    }
}

/// Keyboard movement in the model seat: arrows move, Return or Tab picks,
/// Escape goes back a level, then closes.
public struct ModelSeatNavigation: Equatable, Sendable {
    public enum Pane: Equatable, Sendable { case root, models, thinking }
    public enum Key: Equatable, Sendable { case up, down, pick, back }
    public enum Outcome: Equatable, Sendable {
        case none
        case open(Pane)
        case pickModel(Int)
        case pickThinking(Int)
        case close
    }

    public var pane: Pane = .root
    /// The highlighted row in the current pane.
    public var highlight = 0

    public init(pane: Pane = .root, highlight: Int = 0) {
        self.pane = pane
        self.highlight = highlight
    }

    /// Root rows: Model, then Thinking when the model reads it.
    public static func rootRows(showsThinking: Bool) -> [Pane] {
        showsThinking ? [.models, .thinking] : [.models]
    }

    /// Handles `key`; `rowCount` is the current pane's row count.
    public mutating func handle(_ key: Key, rowCount: Int, showsThinking: Bool) -> Outcome {
        switch key {
        case .up:
            guard rowCount > 0 else { return .none }
            highlight = max(0, min(highlight, rowCount - 1) - 1)
            return .none
        case .down:
            guard rowCount > 0 else { return .none }
            highlight = min(rowCount - 1, highlight + 1)
            return .none
        case .back:
            if pane == .root { return .close }
            let from = pane
            pane = .root
            highlight = from == .thinking && showsThinking ? 1 : 0
            return .open(.root)
        case .pick:
            guard rowCount > 0 else { return .none }
            let index = min(max(highlight, 0), rowCount - 1)
            switch pane {
            case .root:
                let target = Self.rootRows(showsThinking: showsThinking)[min(index, showsThinking ? 1 : 0)]
                pane = target
                highlight = 0
                return .open(target)
            case .models: return .pickModel(index)
            case .thinking: return .pickThinking(index)
            }
        }
    }

    /// Opening a pane highlights its current choice.
    public mutating func open(_ target: Pane, highlighting index: Int = 0) {
        pane = target
        highlight = max(0, index)
    }
}

// MARK: - Metrics row

/// How the metrics row under the composer shows (owner decision D3).
public enum MetricsRowStyle: String, Sendable, Hashable, CaseIterable, Identifiable {
    case off, compact, detailed

    /// `UserDefaults` key for Settings › Chat › Metrics under the composer.
    public static let storageKey = "chatMetricsRowStyle"
    /// Compact by default (D3).
    public static let defaultStyle: MetricsRowStyle = .compact

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .off: "Off"
        case .compact: "Compact"
        case .detailed: "Detailed"
        }
    }
}

/// The figures behind the metrics row. Exact counts come from the engine;
/// `isEstimate` marks counts the app worked out itself, shown with "~".
public struct ChatMetricsSnapshot: Sendable, Hashable {
    public struct Speed: Sendable, Hashable {
        public var turns: Int
        public var steps: Int
        /// Writing the answer (decode), tokens per second.
        public var writingTokensPerSecond: Double
        /// Reading the prompt (prefill), tokens per second.
        public var readingTokensPerSecond: Double?
        public var firstTokenLast: TimeInterval?
        public var firstTokenAverage: TimeInterval?
        public var modelTime: TimeInterval?
        public var toolTime: TimeInterval?
        /// Draft tokens accepted, 0...1; nil for models without draft decoding.
        public var draftAcceptance: Double?

        public init(turns: Int, steps: Int, writingTokensPerSecond: Double, readingTokensPerSecond: Double? = nil,
                    firstTokenLast: TimeInterval? = nil, firstTokenAverage: TimeInterval? = nil,
                    modelTime: TimeInterval? = nil, toolTime: TimeInterval? = nil, draftAcceptance: Double? = nil) {
            self.turns = turns
            self.steps = steps
            self.writingTokensPerSecond = writingTokensPerSecond
            self.readingTokensPerSecond = readingTokensPerSecond
            self.firstTokenLast = firstTokenLast
            self.firstTokenAverage = firstTokenAverage
            self.modelTime = modelTime
            self.toolTime = toolTime
            self.draftAcceptance = draftAcceptance
        }
    }

    public struct Cache: Sendable, Hashable {
        /// Last message: prompt tokens, how many came from the cache, output.
        public var lastPrompt: Int
        public var lastReused: Int
        public var lastWritten: Int
        /// Whole chat: prompt tokens read, and how many were reused.
        public var chatRead: Int
        public var chatReused: Int

        public init(lastPrompt: Int, lastReused: Int, lastWritten: Int, chatRead: Int, chatReused: Int) {
            self.lastPrompt = lastPrompt
            self.lastReused = lastReused
            self.lastWritten = lastWritten
            self.chatRead = chatRead
            self.chatReused = chatReused
        }

        public var lastReadNew: Int { max(0, lastPrompt - lastReused) }

        /// Totals include all model requests for the latest answer.
        public var reusedFraction: Double {
            lastPrompt > 0 ? min(1, Double(lastReused) / Double(lastPrompt)) : 0
        }

        public var draftDecoding = false
        public var steps = 1
    }

    public struct Context: Sendable, Hashable {
        public var window: Int
        public var instructions: Int
        public var tools: Int
        public var conversation: Int
        public var summaries: Int
        /// Counts worked out by the app rather than the engine's tokenizer.
        public var isEstimate: Bool
        /// Older messages are summarized at this share of the window.
        public var summarizeAt: Double

        public init(window: Int, instructions: Int, tools: Int, conversation: Int, summaries: Int,
                    isEstimate: Bool, summarizeAt: Double = 0.8) {
            self.window = window
            self.instructions = instructions
            self.tools = tools
            self.conversation = conversation
            self.summaries = summaries
            self.isEstimate = isEstimate
            self.summarizeAt = summarizeAt
        }

        public var measuredPrompt: Int?
        public var used: Int { measuredPrompt ?? (instructions + tools + conversation + summaries) }

        public var usedFraction: Double {
            window > 0 ? min(1, max(0, Double(used) / Double(window))) : 0
        }
    }

    public var speed: Speed?
    public var cache: Cache?
    public var context: Context?

    public init(speed: Speed? = nil, cache: Cache? = nil, context: Context? = nil) {
        self.speed = speed
        self.cache = cache
        self.context = context
    }
}

/// The metrics row's source for one chat (team R fills it from the engine's
/// per-answer usage and timings, engine ask E2).
public protocol ChatMetricsSource: AnyObject, Observable {
    var metrics: ChatMetricsSnapshot { get }
    /// Whether "Summarize now" can run (not while an answer runs).
    var canSummarizeNow: Bool { get }
    func summarizeNow()
}

/// Plain-words formatting for the metrics row and its panels.
public enum MetricsFormat {
    private static let locale = Locale(identifier: "en_US")

    /// "41 tok/s"; under 10 keeps one decimal ("7.5 tok/s").
    public static func tokensPerSecond(_ value: Double) -> String {
        guard value.isFinite, value > 0 else { return "0 tok/s" }
        return value < 10 ? "\(oneDecimal(value)) tok/s" : "\(Int(value.rounded())) tok/s"
    }

    /// "93%"; never 100% unless it is all, never 0% unless it is none.
    public static func percent(_ fraction: Double) -> String {
        guard fraction.isFinite else { return "0%" }
        let clamped = min(1, max(0, fraction))
        var value = Int((clamped * 100).rounded())
        if value == 100 && clamped < 1 { value = 99 }
        if value == 0 && clamped > 0 { value = 1 }
        return "\(value)%"
    }

    /// "11.1K", "64.1K", "780", "1.2M".
    public static func compactCount(_ count: Int) -> String {
        let value = Double(max(0, count))
        // 999,950 rounds to "1000K": roll it over to "1M".
        if value >= 999_950 { return "\(oneDecimal(value / 1_000_000))M" }
        if value >= 1_000 { return "\(oneDecimal(value / 1_000))K" }
        return "\(Int(value))"
    }

    /// "32K" for a context window (whole thousands when exact).
    public static func window(_ tokens: Int) -> String {
        if tokens >= 1_048_576, tokens % 1_048_576 == 0 { return "\(tokens / 1_048_576)M" }
        if tokens >= 1_024, tokens % 1_024 == 0 { return "\(tokens / 1_024)K" }
        return compactCount(tokens)
    }

    /// "10,460".
    public static func count(_ count: Int) -> String {
        count.formatted(.number.locale(locale))
    }

    /// "0.9 s", "18 s", "1 min 12 s".
    public static func duration(_ seconds: TimeInterval) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "0 s" }
        if seconds < 10 { return "\(oneDecimal(seconds)) s" }
        let whole = Int(seconds.rounded())
        if whole < 60 { return "\(whole) s" }
        let minutes = whole / 60, rest = whole % 60
        return rest == 0 ? "\(minutes) min" : "\(minutes) min \(rest) s"
    }

    /// "~" before an estimate.
    public static func estimate(_ text: String, _ isEstimate: Bool) -> String {
        isEstimate ? "~" + text : text
    }

    /// The speed pill: "41 tok/s", or "6 turns · 14 steps · 41 tok/s".
    public static func speedPill(_ speed: ChatMetricsSnapshot.Speed, style: MetricsRowStyle) -> String {
        let rate = tokensPerSecond(speed.writingTokensPerSecond)
        guard style == .detailed else { return rate }
        return "\(plural(speed.turns, "turn")) · \(plural(speed.steps, "step")) · \(rate)"
    }

    /// The cache pill: "93% reused", or "64.1K tokens · 93% reused".
    public static func cachePill(_ cache: ChatMetricsSnapshot.Cache, style: MetricsRowStyle) -> String {
        if cache.draftDecoding, cache.lastReused == 0 { return "Draft decoding" }
        let reused = "\(percent(cache.reusedFraction)) reused"
        guard style == .detailed else { return reused }
        return "\(compactCount(cache.lastPrompt)) tokens · \(reused)"
    }

    /// Use the same unit for both counts. The compact token and window
    /// labels use different scales for K.
    public static func contextUsed(_ context: ChatMetricsSnapshot.Context) -> String {
        estimate("\(count(context.used)) / \(count(context.window))", context.isEstimate)
    }

    static func contextPercent(_ context: ChatMetricsSnapshot.Context) -> String {
        estimate(percent(context.usedFraction), context.isEstimate)
    }

    public static func plural(_ count: Int, _ noun: String) -> String {
        "\(count) \(noun)\(count == 1 ? "" : "s")"
    }

    private static func oneDecimal(_ value: Double) -> String {
        let rounded = (value * 10).rounded() / 10
        return rounded == rounded.rounded() ? String(Int(rounded)) : String(format: "%.1f", rounded)
    }
}

// MARK: - Approval in the composer

/// One question a tool asks before it acts (Ask first, or anything that sends).
public struct ApprovalCardRequest: Sendable, Hashable, Identifiable {
    public var id: UUID
    /// "Add this event to Calendar?"
    public var question: String
    public var systemImage: String
    /// What will be made: the event, the note, the draft.
    public var previewTitle: String?
    public var previewDetail: String?
    /// "1 of 2" when several wait.
    public var position: Int
    public var total: Int
    /// "Allow for this chat" is offered (never for sends and deletes).
    public var mayAllowForChat: Bool
    /// What "Allow for this chat" covers when it is not just this tool: one
    /// site or connection, for every tool that looks something up there.
    public var allowScope: String?
    /// Said under the buttons in place of the words for a site or connection.
    public var allowDetail: String?
    /// Boxes to tick. Approving covers the ticked ones, and needs one.
    public var choices: [ToolChoice]

    public init(id: UUID = UUID(), question: String, systemImage: String, previewTitle: String? = nil,
                previewDetail: String? = nil, position: Int = 1, total: Int = 1, mayAllowForChat: Bool = true,
                allowScope: String? = nil, allowDetail: String? = nil, choices: [ToolChoice] = []) {
        self.choices = choices
        self.mayAllowForChat = mayAllowForChat && choices.isEmpty
        self.allowScope = allowScope
        self.allowDetail = allowDetail
        self.id = id
        self.question = question
        self.systemImage = systemImage
        self.previewTitle = previewTitle
        self.previewDetail = previewDetail
        self.position = position
        self.total = total
    }

    /// "1 of 2", or nil for a single question.
    public var positionText: String? {
        total > 1 ? "\(position) of \(total)" : nil
    }

    /// Whether there is anything to approve: one ticked box, if there are any.
    var mayApprove: Bool { choices.isEmpty || choices.contains(where: \.isOn) }

    /// The scope as the card names it. The name comes from outside the app.
    private var scopeName: String? { allowScope.map { ToolPresentation.line($0, limit: 60) } }

    public var allowTitle: String {
        scopeName.map { "Allow \($0) for this chat" } ?? "Allow for this chat"
    }

    /// Said on the card when the button covers more than this tool.
    public var allowNote: String? {
        guard mayAllowForChat, let scopeName else { return nil }
        if let allowDetail { return allowDetail }
        return "In this chat, Mference won’t ask again before looking something up on \(scopeName). "
            + "This covers every tool that does."
    }
}

/// The person's answer. Return grants the narrowest (once); "Allow for this
/// chat" needs its own click.
public enum ApprovalDecision: String, Sendable, Hashable {
    case decline
    case allowOnce
    case allowForChat
}

/// Waiting approvals for one chat. The model reads a decline as a tool result.
public protocol ToolApprovalModel: AnyObject, Observable {
    /// The question on screen now, or nil.
    var pendingApproval: ApprovalCardRequest? { get }
    /// The person ticked or unticked a box. `pendingApproval` then shows it,
    /// and the answer covers it.
    func tick(_ choice: String, isOn: Bool, in request: ApprovalCardRequest)
    func answer(_ request: ApprovalCardRequest, with decision: ApprovalDecision)
}

/// Lets one answer through per question, so a double click or a held Return
/// never answers twice (the pipeline keeps its own lock as well).
public struct ApprovalGate: Equatable, Sendable {
    private var answered: Set<UUID> = []

    public init() {}

    /// True the first time for `request`, false after.
    public mutating func admit(_ request: ApprovalCardRequest) -> Bool {
        answered.insert(request.id).inserted
    }

    /// Keys and clicks wait this long after a card appears, so a key meant
    /// for the queue field it replaced, a double-click across two cards, or
    /// a click on Stop as a card takes its place answers nothing.
    public static let keyArmDelay: TimeInterval = 0.5

    /// True once the card has been on screen for `keyArmDelay`.
    public static func keysArmed(shownAt: TimeInterval, now: TimeInterval) -> Bool {
        now - shownAt >= keyArmDelay
    }

    /// The keys the card answers to, only while it has focus.
    public enum Key: Sendable { case returnKey, escape }

    public enum KeyOutcome: Equatable, Sendable {
        /// Answer the card.
        case answer(ApprovalDecision)
        /// Disarm and wait `keyArmDelay` again from now.
        case rearm
        /// Nothing: a repeat of a key held since before.
        case ignore
    }

    /// A key on the focused card. Return allows once and Escape declines,
    /// only as a fresh press on an armed card. Any other key (`nil`), or
    /// Return or Escape before the card is armed, means the person is still
    /// typing the message the card interrupted: the wait starts again, so the
    /// Return that ends their sentence answers nothing. Repeats never answer.
    public static func cardKey(_ key: Key?, isRepeat: Bool, armed: Bool) -> KeyOutcome {
        guard let key else { return .rearm }
        if isRepeat { return .ignore }
        guard armed else { return .rearm }
        return .answer(key == .returnKey ? .allowOnce : .decline)
    }

    /// Text typed into the card after it took the field's place, handed back
    /// to the draft: printable characters only, never a ⌘ shortcut.
    public static func typedText(_ characters: String, command: Bool) -> String? {
        guard !command, !characters.isEmpty,
              characters.unicodeScalars.allSatisfy({
                  // AppKit names keys such as Page Down by private-use characters.
                  !CharacterSet.controlCharacters.contains($0) && $0.value != 0x7F && !(0xF700...0xF74F).contains($0.value)
              })
        else { return nil }
        return characters
    }

    /// The card's key for a press: Return (or the keypad's Enter) and
    /// Escape; Shift+Return or Option+Return is a line in the message being
    /// typed (`nil`, like any other typing), never Allow once.
    public static func key(for key: KeyEquivalent, modifiers: EventModifiers) -> Key? {
        if ComposerReturnKey.keys.contains(key) {
            return ComposerReturnKey.isNewline(modifiers) ? nil : .returnKey
        }
        return key == .escape ? .escape : nil
    }

    /// The line break Shift+Return or Option+Return hands back to the draft.
    public static func typedNewline(for key: KeyEquivalent, modifiers: EventModifiers) -> String? {
        ComposerReturnKey.keys.contains(key) && ComposerReturnKey.isNewline(modifiers) ? "\n" : nil
    }

    /// A click on one of the card's buttons answers only once it is armed.
    public static func clickAnswer(_ decision: ApprovalDecision, armed: Bool) -> ApprovalDecision? {
        armed ? decision : nil
    }
}

// MARK: - Queue while busy

public struct QueuedChatMessage: Sendable, Hashable, Identifiable {
    public var id: UUID
    public var text: String
    /// Files sent with it.
    public var attachmentCount: Int

    public init(id: UUID = UUID(), text: String, attachmentCount: Int = 0) {
        self.id = id
        self.text = text
        self.attachmentCount = attachmentCount
    }

    /// Edit gives back text only: a message with files stays queued rather
    /// than lose them.
    public var isEditable: Bool { attachmentCount == 0 }

    /// "Draft a reply · 2 files".
    public var displayText: String {
        guard attachmentCount > 0 else { return text }
        let files = MetricsFormat.plural(attachmentCount, "file")
        return text.isEmpty ? files : "\(text) · \(files)"
    }

    /// The composer's text after Edit takes `edited` back from the queue:
    /// the queued text first, then whatever was already typed, never lost.
    public static func draftAfterEditing(_ edited: String, current: String) -> String {
        current.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? edited : edited + "\n" + current
    }
}

/// Messages sent while an answer runs (spec 3.1, busy chat).
public protocol ChatQueueModel: AnyObject, Observable {
    var isAnswering: Bool { get }
    var queued: [QueuedChatMessage] { get }
    /// Answer now can run: tools are still offered and the answer's text has
    /// not started.
    var canAnswerNow: Bool { get }
    /// No answer runs in any chat: a message kept after Stop can be sent
    /// now (`steerNow` sends it).
    var canSendQueuedNow: Bool { get }
    /// Adds the composer's text to the queue; false when it could not, and
    /// the text stays in the composer.
    @discardableResult func enqueue(_ text: String) -> Bool
    /// Takes a queued message back into the composer and out of the queue.
    func edit(_ id: QueuedChatMessage.ID) -> String?
    /// Injects a queued message into the running answer at its next step;
    /// with no answer running, sends it now.
    func steerNow(_ id: QueuedChatMessage.ID)
    /// Injects the composer's text at the running answer's next step; false
    /// when it could not, and the text stays in the composer.
    @discardableResult func steer(_ text: String) -> Bool
    func remove(_ id: QueuedChatMessage.ID)
    /// Ends tool use and writes the answer from what it has.
    func answerNow()
    /// Stops the answer, keeping what was already shown.
    func stop()
}

/// The busy composer's keys: Return queues, ⌘Return steers now, Esc Esc stops.
public struct BusyComposerKeys: Equatable, Sendable {
    public enum Key: Equatable, Sendable { case returnKey, commandReturn, escape }
    public enum Action: Equatable, Sendable { case none, queue, steer, stop }

    /// The second Escape must come within this long of the first.
    public static let doubleEscapeWindow: TimeInterval = 0.6
    public static let hint = "Return queues · ⌘Return steers now · Esc Esc stops"

    private var lastEscape: TimeInterval?

    public init() {}

    /// `now` is any monotonic time in seconds; `hasText` is the composer's draft.
    public mutating func handle(_ key: Key, at now: TimeInterval, hasText: Bool) -> Action {
        switch key {
        case .returnKey:
            lastEscape = nil
            return hasText ? .queue : .none
        case .commandReturn:
            lastEscape = nil
            return hasText ? .steer : .none
        case .escape:
            if let lastEscape, now - lastEscape <= Self.doubleEscapeWindow, now >= lastEscape {
                self.lastEscape = nil
                return .stop
            }
            lastEscape = now
            return .none
        }
    }
}

/// Return in the composer's field (owner bugs 2026-12-10): Return sends
/// (or queues), ⌘Return sends (or steers), Shift+Return and Option+Return
/// start a new line, and while an input method composes, Return is its own.
/// The composer handles Return itself rather than through `onSubmit`, whose
/// end of editing selected the whole field and could write the sent text
/// back.
public enum ComposerReturnKey {
    public enum Action: Equatable, Sendable {
        case submit(BusyComposerKeys.Key), newline, passThrough
        /// A held Return or ⌘Return: nothing, and not the field editor's.
        case swallow
    }

    /// Return and the keypad's Enter.
    public static let keys: Set<KeyEquivalent> = [.return, KeyEquivalent("\u{3}")]

    public static func action(modifiers: EventModifiers, composing: Bool, isRepeat: Bool = false) -> Action {
        if composing { return .passThrough }
        if isNewline(modifiers) { return .newline }
        if isRepeat { return .swallow }
        return .submit(modifiers.contains(.command) ? .commandReturn : .returnKey)
    }

    /// Shift or Option with Return (and not ⌘): a new line.
    public static func isNewline(_ modifiers: EventModifiers) -> Bool {
        !modifiers.contains(.command) && (modifiers.contains(.shift) || modifiers.contains(.option))
    }

    /// A new line when the field's editor is not at hand: at the end.
    public static func appendingNewline(to draft: String) -> String { draft + "\n" }
}

/// Where a key in the composer's field goes: idle, Return and ⌘Return send
/// and Escape closes a menu; busy, `BusyComposerKeys` decides.
public enum ComposerSubmit {
    public enum Action: Equatable, Sendable { case none, send, closeMenu, queue, steer, stop }

    public static func route(_ key: BusyComposerKeys.Key, isAnswering: Bool, canSend: Bool, hasText: Bool,
                             keys: inout BusyComposerKeys, at now: TimeInterval) -> Action {
        guard isAnswering else {
            switch key {
            case .returnKey, .commandReturn: return canSend ? .send : .none
            case .escape: return .closeMenu
            }
        }
        switch keys.handle(key, at: now, hasText: hasText) {
        case .none: return .none
        case .queue: return .queue
        case .steer: return .steer
        case .stop: return .stop
        }
    }
}

// MARK: - Long chat rows

/// What a tool step did, for its icon and the group's title.
public enum ToolStepKind: String, Sendable, Hashable, CaseIterable {
    case webSearch, readPage, fileSearch, readFile
    case readCalendar, addEvent, addReminder
    case findEvents, editEvent, deleteEvent
    case searchNotes, createNote
    case searchMail, writeDraft
    case readMail, listNewsletters, unsubscribe, listCharges, checkLeaks
    case openInBrowser, readInBrowser, scrollInBrowser, backInBrowser
    case pressInBrowser, typeInBrowser, chooseInBrowser, sendInBrowser
    case useSkill, readSkillFile, findTools
    case remember, other

    public var systemImage: String {
        switch self {
        case .webSearch, .fileSearch, .searchNotes, .searchMail: "magnifyingglass"
        case .readPage: "doc.text"
        case .readFile: "doc"
        case .readCalendar, .addEvent, .findEvents, .editEvent: "calendar"
        case .deleteEvent: "calendar.badge.minus"
        case .addReminder: "checklist"
        case .createNote: "note.text"
        case .writeDraft: "envelope"
        case .readMail: "envelope.open"
        case .listNewsletters: "newspaper"
        case .unsubscribe: "bell.slash"
        case .listCharges: "creditcard"
        case .checkLeaks: "lock.shield"
        case .openInBrowser, .readInBrowser, .scrollInBrowser, .backInBrowser: "globe"
        case .pressInBrowser, .chooseInBrowser: "cursorarrow.click"
        case .typeInBrowser: "character.cursor.ibeam"
        case .sendInBrowser: "paperplane"
        case .useSkill, .readSkillFile: "book"
        case .findTools: "puzzlepiece.extension"
        case .remember: "lightbulb"
        case .other: "wrench.and.screwdriver"
        }
    }

    /// The row's verb: "Search", "Read page".
    public var title: String {
        switch self {
        case .webSearch: "Search"
        case .readPage: "Read page"
        case .fileSearch: "Search files"
        case .readFile: "Read file"
        case .readCalendar: "Check calendar"
        case .addEvent: "Add event"
        case .findEvents: "Find events"
        case .editEvent: "Edit event"
        case .deleteEvent: "Delete event"
        case .addReminder: "Add reminder"
        case .searchNotes: "Search notes"
        case .createNote: "Create note"
        case .searchMail: "Search mail"
        case .writeDraft: "Write draft"
        case .readMail: "Read email"
        case .listNewsletters: "List newsletters"
        case .unsubscribe: "Unsubscribe"
        case .listCharges: "List charges"
        case .checkLeaks: "Check for leaks"
        case .openInBrowser: "Open in browser"
        case .readInBrowser: "Read in browser"
        case .scrollInBrowser: "Scroll"
        case .backInBrowser: "Go back"
        case .pressInBrowser: "Press"
        case .typeInBrowser: "Fill in"
        case .chooseInBrowser: "Choose"
        case .sendInBrowser: "Send from page"
        case .useSkill: "Use skill"
        case .readSkillFile: "Read skill file"
        case .findTools: "Find tools"
        case .remember: "Remember"
        case .other: "Tool"
        }
    }

    /// The noun the repeat note uses: "Same search".
    var repeatNoun: String {
        switch self {
        case .webSearch, .fileSearch, .searchNotes, .searchMail: "search"
        case .readPage: "page"
        case .readFile, .readSkillFile: "file"
        case .readMail: "email"
        default: "call"
        }
    }
}

/// How a tool step ended, as its row says it.
public enum ToolStepOutcome: Sendable, Hashable {
    case running
    case waitingForYou
    /// "8 results", "2 events", or nothing.
    case done(String?)
    /// The result was cut to its start and end before the model read it.
    case shortened
    /// The repeat guard's reminder: the nth identical call (3, 5, 8).
    case reminded(repeatCount: Int)
    case failed(String)
    case declined
}

/// Where a change a chat made can be seen: the row's "Open in Mail" button.
public enum ToolOpenTarget: Sendable, Hashable {
    /// Mail's compose card, which holds the draft.
    case mailDraft
    /// Calendar on the event's day (nil: the day Calendar shows).
    case calendar(day: Date?)
    /// The to-do list beside the calendar, on the due day if there is one.
    case todos(day: Date?)
    /// The newest note with this title.
    case note(title: String)
    /// Full Disk Access is on, and macOS applies it from the next launch.
    case reopenMference

    public var buttonTitle: String {
        switch self {
        case .mailDraft: "Open in Mail"
        case .calendar: "Open in Calendar"
        case .todos: "Open in To-dos"
        case .note: "Open in Notes"
        case .reopenMference: "Reopen Mference"
        }
    }

    /// What the button does, for VoiceOver.
    public var accessibilityHint: String {
        switch self {
        case .mailDraft: "Shows the draft in Mail"
        case .calendar: "Shows the event in Calendar"
        case .todos: "Shows the to-do list"
        case .note: "Shows the note in Notes"
        case .reopenMference: "Quits Mference and opens it again, so that it can read Mail"
        }
    }
}

public struct ToolStepRow: Sendable, Hashable, Identifiable {
    public var id: UUID
    public var kind: ToolStepKind
    /// What it ran on: the query, the page, the file.
    public var subject: String
    public var outcome: ToolStepOutcome
    /// The tool's full output, folded by `OutputFold` when long.
    public var output: String?
    /// Where the change it made can be opened; nil for reads and for a
    /// change that did not happen.
    public var open: ToolOpenTarget?
    /// Older chats have no mark. The row's wording alone can hide a failed or unfinished call.
    var resultMark: ToolResultMark?

    public init(id: UUID = UUID(), kind: ToolStepKind, subject: String, outcome: ToolStepOutcome, output: String? = nil,
                open: ToolOpenTarget? = nil) {
        self.id = id
        self.kind = kind
        self.subject = subject
        self.outcome = outcome
        self.output = output
        self.open = open
    }

    /// The outcome's text on the right of the row.
    public var outcomeText: String? {
        switch outcome {
        case .running: "Running"
        case .waitingForYou: "Waiting for you"
        case .done(let detail): detail
        case .shortened: "Shortened for the model"
        case .reminded(let count): "Same \(kind.repeatNoun), \(Self.ordinal(count)) time: model reminded"
        case .failed(let reason): reason
        case .declined: "You declined"
        }
    }

    static func ordinal(_ value: Int) -> String {
        let tens = value % 100
        let suffix = (11...13).contains(tens) ? "th"
            : value % 10 == 1 ? "st" : value % 10 == 2 ? "nd" : value % 10 == 3 ? "rd" : "th"
        return "\(value)\(suffix)"
    }
}

/// One answer's tool activity, folded under one line.
public struct ToolStepGroup: Sendable, Hashable, Identifiable {
    public var id: UUID
    public var rows: [ToolStepRow]
    public var duration: TimeInterval?
    /// Still running: the group stays open and has no duration yet.
    public var isRunning: Bool

    public init(id: UUID = UUID(), rows: [ToolStepRow], duration: TimeInterval? = nil, isRunning: Bool = false) {
        self.id = id
        self.rows = rows
        self.duration = duration
        self.isRunning = isRunning
    }

    /// The rows shown before "Show N more".
    public static let rowLimit = 4

    /// Folded: the first rows once done; the newest while running, so the
    /// step that runs now is never behind "Show N earlier".
    public func visibleRows(showsAll: Bool) -> [ToolStepRow] {
        guard !showsAll, rows.count > Self.rowLimit else { return rows }
        return isRunning ? Array(rows.suffix(Self.rowLimit)) : Array(rows.prefix(Self.rowLimit))
    }

    /// "Show 2 more", or "Show 2 earlier" while running; nil when nothing is folded.
    public var showMoreTitle: String? {
        let hidden = rows.count - visibleRows(showsAll: false).count
        guard hidden > 0 else { return nil }
        return isRunning ? "Show \(hidden) earlier" : "Show \(hidden) more"
    }

    /// The group opens when it starts running and folds when its answer
    /// arrives; in between, it stays as the person left it.
    public static func isExpanded(current: Bool, wasRunning: Bool, isRunning: Bool) -> Bool {
        if wasRunning, !isRunning { return false }
        if !wasRunning, isRunning { return true }
        return current
    }

    public var title: String {
        let completed = rows.compactMap { row -> ToolStepKind? in
            if let mark = row.resultMark, mark != .done { return nil }
            return switch row.outcome {
            case .running, .waitingForYou, .failed, .declined: nil
            case .done, .shortened, .reminded: row.kind
            }
        }
        if completed.isEmpty, !rows.isEmpty { return "Tool activity" }
        return Self.title(for: completed)
    }

    /// Something may have been sent: the group shows even when the answer was
    /// stopped before it wrote anything.
    public var holdsSend: Bool { rows.contains { [.unsubscribe, .sendInBrowser].contains($0.kind) } }

    /// The rows a folded group still shows: changes that can be opened, so
    /// "Draft ready · Open in Mail" stays in view after the answer arrives.
    public var rowsShownFolded: [ToolStepRow] { rows.filter { $0.open != nil } }

    /// "· 8.2 s", or "· waiting for you" while an approval is open.
    public var trailingText: String? {
        if rows.contains(where: { $0.outcome == .waitingForYou }) { return "waiting for you" }
        if isRunning { return nil }
        return duration.map(MetricsFormat.duration)
    }

    /// Named from what happened: "Searched the web 3 times, read 2 pages and
    /// checked your calendar". Clauses follow the order the kinds first ran.
    public static func title(for kinds: [ToolStepKind]) -> String {
        var order: [Clause] = []
        var counts: [Clause: Int] = [:]
        for kind in kinds {
            let clause = Clause(kind)
            if counts[clause] == nil { order.append(clause) }
            counts[clause, default: 0] += 1
        }
        let parts = order.map { $0.text(count: counts[$0] ?? 0) }
        guard let last = parts.last else { return "Used no tools" }
        let joined = parts.count == 1 ? last : parts.dropLast().joined(separator: ", ") + " and " + last
        return joined.prefix(1).uppercased() + joined.dropFirst()
    }

    private enum Clause: Hashable {
        case web, pages, fileSearch, files, calendar, events, edits, deletions, reminders, noteSearch, notes,
             mailSearch, drafts, emails, newsletters, unsubscribing, charges, leaks, browser, skills, skillFiles,
             tools, memory, other

        init(_ kind: ToolStepKind) {
            switch kind {
            case .webSearch: self = .web
            case .readPage: self = .pages
            case .fileSearch: self = .fileSearch
            case .readFile: self = .files
            case .readCalendar, .findEvents: self = .calendar
            case .addEvent: self = .events
            case .editEvent: self = .edits
            case .deleteEvent: self = .deletions
            case .addReminder: self = .reminders
            case .searchNotes: self = .noteSearch
            case .createNote: self = .notes
            case .searchMail: self = .mailSearch
            case .writeDraft: self = .drafts
            case .readMail: self = .emails
            case .listNewsletters: self = .newsletters
            case .unsubscribe: self = .unsubscribing
            case .listCharges: self = .charges
            case .checkLeaks: self = .leaks
            case .openInBrowser, .readInBrowser, .scrollInBrowser, .backInBrowser, .pressInBrowser, .typeInBrowser,
                 .chooseInBrowser, .sendInBrowser: self = .browser
            case .useSkill: self = .skills
            case .readSkillFile: self = .skillFiles
            case .findTools: self = .tools
            case .remember: self = .memory
            case .other: self = .other
            }
        }

        func text(count: Int) -> String {
            switch self {
            case .web: "searched the web" + Self.times(count)
            case .pages: "read " + MetricsFormat.plural(count, "page")
            case .fileSearch: "searched your files" + Self.times(count)
            case .files: "read " + MetricsFormat.plural(count, "file")
            case .calendar: "checked your calendar" + Self.times(count)
            case .events: "added " + (count == 1 ? "an event" : "\(count) events")
            case .edits: "changed " + (count == 1 ? "an event" : "\(count) events")
            case .deletions: "deleted " + (count == 1 ? "an event" : "\(count) events")
            case .reminders: "added " + (count == 1 ? "a reminder" : "\(count) reminders")
            case .noteSearch: "searched your notes" + Self.times(count)
            case .notes: "created " + (count == 1 ? "a note" : "\(count) notes")
            case .mailSearch: "searched your mail" + Self.times(count)
            case .drafts: "wrote " + (count == 1 ? "a draft" : "\(count) drafts")
            case .emails: "read " + MetricsFormat.plural(count, "email")
            case .newsletters: "listed your newsletters"
            // A request can succeed without confirming every sender.
            case .unsubscribing: "tried to unsubscribe"
            case .charges: "looked for charges"
            case .leaks: "looked for leaks"
            // Its rows say what was opened, pressed or sent.
            case .browser: "used the browser"
            case .skills: "used " + (count == 1 ? "a skill" : "\(count) skills")
            case .skillFiles: "read " + MetricsFormat.plural(count, "skill file")
            case .tools: "looked for tools"
            case .memory: "remembered " + (count == 1 ? "a fact" : "\(count) facts")
            case .other: "used a tool" + Self.times(count)
            }
        }

        static func times(_ count: Int) -> String {
            count <= 1 ? "" : count == 2 ? " twice" : " \(count) times"
        }
    }
}

/// Long output shows its first and last lines with the count in between.
public struct OutputFold: Equatable, Sendable {
    public var head: [String]
    public var tail: [String]
    public var hiddenCount: Int

    public static let headLines = 8
    public static let tailLines = 3

    /// Folds only when at least `minimumHidden` lines would be hidden; hiding
    /// one or two lines saves nothing.
    public static let minimumHidden = 3

    public var isFolded: Bool { hiddenCount > 0 }

    public init(_ text: String, headLines: Int = OutputFold.headLines, tailLines: Int = OutputFold.tailLines) {
        var lines = text.components(separatedBy: "\n")
        while lines.last?.isEmpty == true { lines.removeLast() }
        let hidden = lines.count - headLines - tailLines
        if hidden >= Self.minimumHidden {
            head = Array(lines.prefix(headLines))
            tail = Array(lines.suffix(tailLines))
            hiddenCount = hidden
        } else {
            head = lines
            tail = []
            hiddenCount = 0
        }
    }

    /// "212 lines hidden".
    public var hiddenText: String { "\(MetricsFormat.plural(hiddenCount, "line")) hidden" }
}

/// The compaction divider: "18 earlier messages summarized".
public struct SummaryDividerItem: Sendable, Hashable, Identifiable {
    public var id: UUID
    public var messageCount: Int
    public var summary: String

    public init(id: UUID = UUID(), messageCount: Int, summary: String) {
        self.id = id
        self.messageCount = messageCount
        self.summary = summary
    }

    public var title: String {
        messageCount == 1 ? "1 earlier message summarized" : "\(messageCount) earlier messages summarized"
    }
}
