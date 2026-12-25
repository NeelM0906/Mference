import Foundation
import MferenceAppCore
import Observation

/// Composer v2 over the app's one chat model (team R's runtime): the model
/// seat with Thinking, the permission seat, the metrics row, the tool
/// pipeline's questions and the busy-chat queue all read `ChatViewModel`.
@Observable
public final class LiveChatHarness: ModelSeatModel, PermissionSeatModel, ChatMetricsSource, ToolApprovalModel,
    ChatQueueModel, SkillPickerModel {
    @ObservationIgnored let chat: ChatViewModel
    /// Set by the chat's view; nil without Apple services.
    @ObservationIgnored var mailAccess: MailToolsAccess?
    @ObservationIgnored let skills: SkillLibrary?
    /// Chats where Allow changes was confirmed in this run of the app.
    private var confirmedAllowChanges: Set<UUID> = []

    /// `skills`: nil while the app does not offer them, so "/" stays a character.
    public init(chat: ChatViewModel, skills: SkillLibrary? = nil) {
        self.chat = chat
        self.skills = skills
    }

    // MARK: Model seat

    public var currentModel: AppModel { chat.model }

    public var offeredModels: [AppModel] { chat.modelOptions.map(\.model).filter(\.isCurrent) }

    public func fact(for model: AppModel) -> ModelSeatFact {
        if chat.isReadingFirstModelList { return .unavailable("Checking models…") }
        return LiveChatMapping.fact(chat.option(for: model), for: model)
    }

    /// On / Off for models with a thinking switch; none for the rest (D5).
    public var thinkingChoices: [ThinkingLevel] { LiveChatMapping.thinkingChoices(chat.model) }

    public var thinking: ThinkingLevel { LiveChatMapping.thinking(chat.thinking, model: chat.model) }

    public func selectModel(_ model: AppModel) {
        guard model.isCurrent, model != chat.model, fact(for: model).isPickable else { return }
        chat.selectModel(model)
    }

    /// Applies from the next request; a running answer keeps its setting.
    public func setThinking(_ level: ThinkingLevel) {
        guard thinkingChoices.contains(level) else { return }
        chat.setThinking(level == .on)
    }

    // MARK: Permission seat

    public var permissionMode: ComposerPermissionMode { LiveChatMapping.mode(chat.permissionMode) }

    public var permissionConversation: UUID? { chat.selectedID }
    public var resetMode: ComposerPermissionMode? {
        chat.hasPermissionOverride ? LiveChatMapping.mode(chat.toolSettings.defaultMode) : nil
    }
    public func resetPermissionMode() { chat.resetPermissionMode() }

    public var hasConfirmedAllowChanges: Bool {
        chat.selectedID.map(confirmedAllowChanges.contains) ?? false
    }

    public func setPermissionMode(_ mode: ComposerPermissionMode) {
        if mode == .allowChanges, let id = chat.selectedID { confirmedAllowChanges.insert(id) }
        chat.setPermissionMode(LiveChatMapping.mode(mode))
    }

    // MARK: Approvals

    /// The oldest question of the chat on screen.
    public var pendingApproval: ApprovalCardRequest? {
        let approvals = chat.toolApprovals
        let waiting = approvals.pending.filter { $0.conversation == chat.selectedID }
        guard let first = waiting.first else { return nil }
        return LiveChatMapping.card(first, position: 1, total: waiting.count)
    }

    public func answer(_ request: ApprovalCardRequest, with decision: ApprovalDecision) {
        chat.toolApprovals.answer(request.id, with: LiveChatMapping.answer(decision))
    }

    public func tick(_ choice: String, isOn: Bool, in request: ApprovalCardRequest) {
        chat.toolApprovals.tick(choice, isOn: isOn, in: request.id)
    }

    // MARK: Skills

    /// Apple's model answers without tools and without a skill's
    /// instructions, so while it is chosen the chat follows none.
    private var skillsHere: SkillLibrary? { chat.model.isEngineModel ? skills : nil }

    /// Only those that are on.
    public var skillChoices: [SkillChoice] {
        (skillsHere?.skills ?? []).filter { $0.state == .on }.map(LiveChatMapping.skill)
    }

    public var skillInUse: SkillInUse? {
        guard let skills = skillsHere, let name = skills.skillInUse(in: chat.selectedID) else { return nil }
        return SkillInUse(title: SkillLibrary.title(of: name),
                          needsReview: skills.isLoaded && skills.skill(named: name)?.state != .on)
    }

    /// None is picked while this chat's answer is written: its tools would
    /// change under it. One can be turned off then, as a running answer keeps
    /// the limit it had.
    @discardableResult
    public func useSkill(_ id: SkillChoice.ID?) -> Bool {
        guard let skills = skillsHere, id == nil || !isAnswering else { return false }
        return skills.use(id, in: chat.selectedID)
    }

    // MARK: Metrics

    public var metrics: ChatMetricsSnapshot {
        LiveChatMapping.metrics(stats: chat.chatStats, context: chat.contextUsage)
    }

    public var canSummarizeNow: Bool { chat.canSummarizeNow }

    public func summarizeNow() { chat.summarizeNow() }

    // MARK: Queue

    /// Busy only in the chat whose answer is being written: another chat's
    /// answer neither queues nor stops from here.
    public var isAnswering: Bool {
        LiveChatMapping.isAnswering(isGenerating: chat.isGenerating, selected: chat.selectedID,
                                    generating: chat.generatingConversationID)
    }

    public var queued: [QueuedChatMessage] {
        LiveChatMapping.queued(chat.queuedMessages, owner: chat.queueConversationID, selected: chat.selectedID)
    }

    /// Web answers only (`AnswerProgress.offersAnswerNow`).
    public var canAnswerNow: Bool { isAnswering && chat.visibleAnswerProgress?.offersAnswerNow == true }

    /// While another chat answers, a kept message waits (`steer` does
    /// nothing). It also waits while Summarize now runs: the summary holds
    /// the chat's task, and an answer started beside it could not be stopped.
    public var canSendQueuedNow: Bool { !chat.isGenerating && !chat.isSummarizing }

    /// The composer's text is the chat's draft: `send()` queues it while the
    /// answer runs, attachments included.
    @discardableResult
    public func enqueue(_ text: String) -> Bool {
        guard chat.canQueue, let owner = chat.selectedID else { return false }
        // Sending can park another chat's rows and restore this chat's queue.
        // The count can stay the same even when a new message was appended.
        let previous = chat.queuedMessages.last?.id
        chat.send()
        guard chat.queueConversationID == owner, let last = chat.queuedMessages.last else { return false }
        return last.id != previous
    }

    // A row action can arrive after selection changes or its queue is parked.
    private func visibleMessage(_ id: QueuedChatMessage.ID) -> QueuedMessage? {
        guard let owner = chat.queueConversationID, owner == chat.selectedID else { return nil }
        return chat.queuedMessages.first { $0.id == id }
    }

    public func edit(_ id: QueuedChatMessage.ID) -> String? {
        guard let message = visibleMessage(id),
              LiveChatMapping.isEditable(message) else { return nil }
        chat.removeQueued(id)
        return message.text
    }

    public func steerNow(_ id: QueuedChatMessage.ID) {
        guard isAnswering || canSendQueuedNow, visibleMessage(id) != nil else { return }
        chat.steer(id)
    }

    @discardableResult
    public func steer(_ text: String) -> Bool {
        guard enqueue(text), let id = chat.queuedMessages.last?.id else { return false }
        chat.steer(id)
        return true
    }

    public func remove(_ id: QueuedChatMessage.ID) {
        guard visibleMessage(id) != nil else { return }
        chat.removeQueued(id)
    }

    public func answerNow() {
        chat.stopToolsAndAnswer()
    }

    public func stop() {
        chat.stop()
    }

    // MARK: Long chat

    /// The tool steps under each answer and the summary divider, from the
    /// chat on screen as stored (the full tool output stays in the chat).
    func longChatLayout() -> LongChatLayout {
        guard let conversation = chat.selectedConversation else { return LongChatLayout() }
        let summary = chat.chatRecords[conversation.id]?.summary
            ?? conversation.recordJSON.flatMap { try? JSONDecoder().decode(ChatRecord.self, from: $0) }?.summary
        let record = chat.chatRecords[conversation.id]
            ?? conversation.recordJSON.flatMap { try? JSONDecoder().decode(ChatRecord.self, from: $0) }
        let turns = conversation.orderedMessages.map {
            LongChatLayout.Stored(id: $0.id, index: $0.index, role: $0.role, content: $0.content,
                                  toolCalls: $0.toolCalls, toolCallID: $0.toolCallID, toolName: $0.toolName,
                                  steps: $0.steps, finish: $0.finish, isPending: $0.isPendingAction,
                                  wasRefused: record?.wasRefused(at: $0.index) == true, isSteered: $0.isSteered)
        }
        var reminders: [Int: Int] = [:]
        var results: [Int: ToolResultMark] = [:]
        for message in conversation.orderedMessages where message.role == .tool {
            if let count = record?.reminderCount(after: message.index) { reminders[message.index] = count }
            if let mark = record?.toolResult(at: message.index) { results[message.index] = mark }
        }
        return LongChatLayout(turns, summary: summary.map { ($0.text, $0.through) }, reminders: reminders,
                              shortened: chat.contextUsage?.shortenedResults ?? [], results: results,
                              offersReopen: mailAccess?.needsReopen == true)
    }
}

/// What the long-chat rows show for one chat: each answer's tool steps,
/// with their output, and where the summary of older messages ends.
struct LongChatLayout: Equatable {
    /// One stored message, as the layout reads it.
    struct Stored {
        var id: UUID
        var index: Int
        var role: ChatTurn.Role
        var content: String
        var toolCalls: [ToolCall] = []
        var toolCallID: String?
        var toolName: String?
        var steps: [ChatStep] = []
        var finish: ChatFinish?
        /// `StoredMessage.isPendingAction`.
        var isPending = false
        /// `ChatRecord.wasRefused(at:)`.
        var wasRefused = false
        /// `StoredMessage.isSteered`.
        var isSteered = false
    }

    /// Tool steps by the id of the answer they led to.
    var groups: [UUID: ToolStepGroup] = [:]
    /// The divider follows this message.
    var dividerAfter: UUID?
    var divider: SummaryDividerItem?

    init() {}

    /// `summary` is the summary's text and the index of the last stored
    /// message it covers. `reminders` (stored index to the repeat count) and
    /// `shortened` (stored indices cut to head and tail for the model) mark
    /// tool rows once the runtime reports them. `results` (stored index to
    /// how the call ended) decides what a change's row says and whether it
    /// offers to open what it made; a change without one shows as before.
    /// `offersReopen`: the last mail step that lacked Full Disk Access offers
    /// to reopen Mference.
    init(_ messages: [Stored], summary: (text: String, through: Int)?,
         reminders: [Int: Int] = [:], shortened: Set<Int> = [], results: [Int: ToolResultMark] = [:],
         offersReopen: Bool = false) {
        let lacksAccess = offersReopen ? messages.last {
            $0.role == .tool && results[$0.index] == .failed && MailToolsPlugin.lacksAccess($0.content)
        }?.id : nil
        var calls: [String: ToolCall] = [:]
        var pending: [(index: Int, row: ToolStepRow)] = []
        var covered: [UUID] = []
        for message in messages {
            switch message.role {
            case .user:
                // The steps before a message moved into a running answer belong
                // to that answer. Any others here are of one that ended without
                // a row of its own, and never of the next.
                if !message.isSteered { pending = [] }
                if let summary, message.index <= summary.through { covered.append(message.id) }
            case .assistant where message.toolCalls.isEmpty || message.finish == .cancelled
                || message.finish == .failed:
                if let summary, message.index <= summary.through { covered.append(message.id) }
                if !pending.isEmpty {
                    let rows = pending.map { Self.withDetail($0.row, from: message.steps) }
                    let seconds = message.steps.last { $0.kind == .elapsed }?.seconds
                    groups[message.id] = ToolStepGroup(id: message.id, rows: rows,
                                                      duration: seconds.map(TimeInterval.init))
                }
                pending = []
            case .assistant:
                for call in message.toolCalls { calls[call.id] = call }
            case .tool:
                let call = message.toolCallID.flatMap { calls[$0] }
                let name = message.toolName ?? call?.name ?? ""
                let kind = Self.kind(name)
                let sends = [.unsubscribe, .sendInBrowser].contains(kind)
                // A send whose result was never saved is not known either.
                let mark = results[message.index] ?? (sends && message.isPending ? .notRun : nil)
                let change = mark.flatMap {
                    Self.change(kind, call: call, result: $0, isPending: message.isPending, wasRefused: message.wasRefused)
                }
                // The reminder stands at the round's last result, which can be
                // another call: a send keeps its own words.
                let outcome: ToolStepOutcome = if let count = reminders[message.index], !sends || change == nil {
                    .reminded(repeatCount: count)
                } else if let change {
                    change.outcome
                } else if shortened.contains(message.index) {
                    .shortened
                } else {
                    .done(nil)
                }
                pending.append((message.index, ToolStepRow(id: message.id, kind: kind,
                                                           subject: Self.subject(call, tool: name),
                                                           outcome: outcome, output: message.content,
                                                           open: message.id == lacksAccess ? .reopenMference : change?.open)))
            default:
                break
            }
        }
        if let summary, let last = covered.last {
            dividerAfter = last
            divider = SummaryDividerItem(messageCount: covered.count, summary: summary.text)
        }
    }

    static func kind(_ tool: String) -> ToolStepKind {
        switch tool {
        case "web_search": .webSearch
        case "open_page": .readPage
        case "search_files": .fileSearch
        case "create_event": .addEvent
        case "find_events": .findEvents
        case "edit_event": .editEvent
        case "delete_event": .deleteEvent
        case "add_reminder": .addReminder
        case "create_note": .createNote
        case "draft_mail": .writeDraft
        case "find_mail": .searchMail
        case "read_mail": .readMail
        case "list_newsletters": .listNewsletters
        case "unsubscribe": .unsubscribe
        case "list_recurring_charges": .listCharges
        case "check_leaks": .checkLeaks
        case "browser_open": .openInBrowser
        case "browser_read": .readInBrowser
        case "browser_scroll": .scrollInBrowser
        case "browser_back": .backInBrowser
        case "browser_click": .pressInBrowser
        case "browser_type": .typeInBrowser
        case "browser_select": .chooseInBrowser
        case "browser_submit": .sendInBrowser
        case "use_skill": .useSkill
        case "read_skill_file": .readSkillFile
        case "find_tools": .findTools
        default: .other
        }
    }

    /// A change's row: what happened, and where to open it when it worked.
    /// Nil when the row has nothing to say beyond its result.
    static func change(_ kind: ToolStepKind, call: ToolCall?, result: ToolResultMark,
                       isPending: Bool = false,
                       wasRefused: Bool = false) -> (outcome: ToolStepOutcome, open: ToolOpenTarget?)? {
        let (made, missed, target): (String, String, ToolOpenTarget)
        switch kind {
        case .writeDraft:
            (made, missed, target) = ("Draft ready", "Not written", .mailDraft)
        case .addEvent:
            (made, missed, target) = ("Event added", "Not added", .calendar(day: day(argument(call, "start"))))
        case .editEvent:
            (made, missed, target) = ("Event changed", "Not changed", .calendar(day: editedDay(call)))
        case .deleteEvent:
            // Nothing is left to open.
            switch result {
            case .done: return (.done("Event deleted"), nil)
            case .failed: return (.failed("Not deleted"), nil)
            case .declined: return (.declined, nil)
            case .notRun: return (.done("Not run"), nil)
            }
        case .addReminder:
            (made, missed, target) = ("Reminder added", "Not added", .todos(day: day(argument(call, "due"))))
        case .createNote:
            (made, missed, target) = ("Note created", "Not created",
                                      .note(title: argument(call, "title")?.trimmingCharacters(in: .whitespaces) ?? ""))
        case .unsubscribe, .sendInBrowser:
            // The page or the sender knows what came of it, not the app.
            switch result {
            case .done:
                guard kind == .unsubscribe else { return (.done("You allowed it"), nil) }
                return (.done(count(call, "ids") > 1 ? "At least one confirmed" : "Request sent"), nil)
            case .failed where wasRefused: return (.failed("Not run"), nil)
            case .failed: return (.failed(kind == .unsubscribe ? "No sender confirmed" : "Not confirmed"), nil)
            case .declined: return (.declined, nil)
            // It may still be on its way.
            case .notRun: return (.done(isPending ? "Not confirmed" : "Not run"), nil)
            }
        case .searchMail, .readMail, .listNewsletters, .listCharges, .checkLeaks, .openInBrowser, .readInBrowser,
             .scrollInBrowser, .backInBrowser, .pressInBrowser, .typeInBrowser, .chooseInBrowser, .useSkill,
             .readSkillFile, .findTools:
            switch result {
            case .done: return nil
            case .failed where wasRefused: return (.failed("Not run"), nil)
            case .failed:
                // The step itself can have worked, and only the reading after it not.
                let acts = [.pressInBrowser, .typeInBrowser, .chooseInBrowser, .scrollInBrowser, .backInBrowser].contains(kind)
                return (.failed(acts ? "Not confirmed" : "Did not work"), nil)
            case .declined: return (.declined, nil)
            // Never started, or stopped halfway.
            case .notRun: return (.done("Not finished"), nil)
            }
        case .webSearch, .readPage, .fileSearch, .readFile, .readCalendar, .findEvents, .searchNotes, .remember, .other:
            return nil
        }
        switch result {
        case .done: return (.done(made), target)
        case .failed: return (.failed(missed), nil)
        case .declined: return (.declined, nil)
        case .notRun: return (.done("Not run"), nil)
        }
    }

    /// How many entries a call's list has.
    static func count(_ call: ToolCall?, _ key: String) -> Int {
        guard case .object(let arguments)? = call?.arguments, case .array(let values)? = arguments[key] else { return 0 }
        return values.count
    }

    static func argument(_ call: ToolCall?, _ key: String) -> String? {
        guard case .object(let arguments)? = call?.arguments, case .string(let value)? = arguments[key] else {
            return nil
        }
        return value
    }

    /// Where an edited event now is: its new start's day, else the day of
    /// the occurrence its id names; nil when the call says neither.
    static func editedDay(_ call: ToolCall?) -> Date? {
        if let start = day(argument(call, "start")) { return start }
        guard let id = argument(call, "id"), let occurrence = EventReference(id: id).occurrenceDate else { return nil }
        return Calendar.current.startOfDay(for: occurrence)
    }

    /// The local day a tool's "2026-12-10" or "2026-12-10T15:00" names.
    static func day(_ text: String?) -> Date? {
        guard let text = text?.trimmingCharacters(in: .whitespaces), text.count >= 10 else { return nil }
        let parts = text.prefix(10).split(separator: "-", omittingEmptySubsequences: false)
        guard parts.count == 3, parts[0].count == 4, parts[1].count == 2, parts[2].count == 2,
              let year = Int(parts[0]), let month = Int(parts[1]), let dayOfMonth = Int(parts[2]) else { return nil }
        let calendar = Calendar.current
        guard let date = calendar.date(from: DateComponents(year: year, month: month, day: dayOfMonth)),
              calendar.component(.month, from: date) == month, calendar.component(.day, from: date) == dayOfMonth
        else { return nil }
        return date
    }

    /// What the call ran on: its query, the page it opened, or what it made.
    static func subject(_ call: ToolCall?, tool: String) -> String {
        guard case .object(let arguments)? = call?.arguments else { return "" }
        switch tool {
        case "edit_event", "delete_event": return argument(call, "current_title") ?? ""
        case "find_events": return argument(call, "text") ?? argument(call, "from") ?? ""
        default: break
        }
        // What is typed into a page stays out: it can be a code or a password.
        let key: String? = switch tool {
        case "browser_open": "url"
        case "browser_select": "choice"
        case "browser_submit": "what"
        case "browser_scroll": "direction"
        case "use_skill": "name"
        case "read_skill_file": "file"
        case "find_tools": "area"
        default: nil
        }
        if let key { return argument(call, key).map { ToolPresentation.line($0, limit: nil) } ?? "" }
        for key in ["query", "url", "path", "title", "subject"] {
            if case .string(let value)? = arguments[key] { return value }
        }
        return ""
    }

    /// "8 results" from the answer's steps, for a search that reported them.
    static func withDetail(_ row: ToolStepRow, from steps: [ChatStep]) -> ToolStepRow {
        guard row.outcome == .done(nil) else { return row }
        let stepKind: ChatStep.Kind? = switch row.kind {
        case .webSearch: .search
        case .fileSearch: .searchFiles
        default: nil
        }
        guard let stepKind,
              let count = steps.first(where: { $0.kind == stepKind && $0.query == row.subject })?.resultCount
        else { return row }
        var row = row
        row.outcome = .done(MetricsFormat.plural(count, "result"))
        return row
    }

    static func == (lhs: LongChatLayout, rhs: LongChatLayout) -> Bool {
        lhs.groups == rhs.groups && lhs.dividerAfter == rhs.dividerAfter && lhs.divider == rhs.divider
    }
}

/// The pure part of `LiveChatHarness`, tested without a chat.
enum LiveChatMapping {
    static func skill(_ skill: SkillLibrary.Skill) -> SkillChoice {
        let row = LiveSkillsPage.row(skill)
        return SkillChoice(id: skill.name, title: row.title, detail: skill.isBuiltIn ? row.detail : "Added by you",
                           systemImage: row.systemImage)
    }

    static func thinkingChoices(_ model: AppModel) -> [ThinkingLevel] {
        model.supportsThinking ? ThinkingLevel.switchChoices : []
    }

    /// Keep the visible switch in sync with the model's actual default.
    static func thinking(_ value: Bool?, model: AppModel) -> ThinkingLevel {
        guard model.supportsThinking else { return .off }
        return (value ?? model.defaultThinking) == false ? .off : .on
    }

    static func mode(_ mode: ToolPermissionMode) -> ComposerPermissionMode {
        switch mode {
        case .readOnly: .readOnly
        case .askFirst: .askFirst
        case .allowChanges: .allowChanges
        }
    }

    static func mode(_ mode: ComposerPermissionMode) -> ToolPermissionMode {
        switch mode {
        case .readOnly: .readOnly
        case .askFirst: .askFirst
        case .allowChanges: .allowChanges
        }
    }

    static func answer(_ decision: ApprovalDecision) -> ToolApprovalAnswer {
        switch decision {
        case .decline: .decline
        case .allowOnce: .approveOnce
        case .allowForChat: .allowForChat
        }
    }

    /// What a grant covers, when that is not just the tool.
    static func scope(of grant: ToolGrant) -> String? {
        if case .scope(_, let name, _) = grant { return name }
        return nil
    }

    /// The card for one of the pipeline's questions.
    static func card(_ request: ToolApprovalRequest, position: Int, total: Int) -> ApprovalCardRequest {
        let presentation = request.presentation
        // Titles and the line about the call may come from outside the app.
        // The line stays whole: on some cards an argument is nowhere else.
        let title = ToolPresentation.line(presentation.title, limit: 80)
        let summary = ToolPresentation.line(presentation.summary, limit: nil)
        // Edit and delete share the add tool's kind: the question follows
        // the tool, so a delete never asks "Add this event?".
        let (question, image): (String, String) = switch (presentation.kind, request.toolName) {
        case (.event, "find_events"): ("Check your calendar?", "calendar")
        case (.event, "edit_event"): ("Change this event?", "calendar")
        case (.event, "delete_event"): ("Delete this event?", "calendar.badge.minus")
        case (.event, _): ("Add this event to Calendar?", "calendar")
        case (.reminder, _): ("Add this reminder?", "checklist")
        case (.note, _): ("Create this note?", "note.text")
        case (.mailDraft, _): ("Write this draft in Mail?", "envelope")
        // A plugin can ask in its own words.
        case (.web, _): (title.hasSuffix("?") ? title : "\(title)?", "globe")
        case (.file, _): ("\(title)?", "doc")
        // A connection can have a tool of the same name.
        case (.generic, "unsubscribe") where request.pluginID == "mail-tools": ("Ask these senders to stop?", "envelope")
        case (.generic, _) where request.pluginID == "mail-tools": ("\(title)?", "envelope")
        case (.generic, _): ("\(title)?", "wrench.and.screwdriver")
        }
        return ApprovalCardRequest(id: request.id, question: question, systemImage: image,
                                   previewTitle: summary.isEmpty ? nil : summary,
                                   previewDetail: presentation.preview, position: position, total: total,
                                   mayAllowForChat: request.mayAllowForChat, allowScope: scope(of: request.grant),
                                   allowDetail: request.pluginID == "mail-tools" ? MailToolsPlugin.grantNote : nil,
                                   choices: (presentation.choices ?? []).map {
                                       ToolChoice(id: $0.id, title: ToolPresentation.line($0.title, limit: nil),
                                                  detail: ToolPresentation.line($0.detail, limit: nil), isOn: $0.isOn)
                                   })
    }

    static func fact(_ option: ModelOption?, for model: AppModel? = nil) -> ModelSeatFact {
        if option?.isMemoryLimited == true { return .unavailable("Needs more memory") }
        if case .notInstalled(let reason) = option?.availability, UnusableInstall.isUnusable(reason) {
            return .manage
        }
        let fact = option.map { ModelSeatFact($0.availability) } ?? .download
        if fact == .download, (option?.model ?? model) == .gemma4_12b { return .manage }
        return fact
    }

    static func isAnswering(isGenerating: Bool, selected: UUID?, generating: UUID?) -> Bool {
        isGenerating && selected != nil && selected == generating
    }

    /// The queue of the chat on screen; another chat's queue stays with it.
    static func queued(_ messages: [QueuedMessage], owner: UUID?, selected: UUID?) -> [QueuedChatMessage] {
        guard owner != nil, owner == selected else { return [] }
        return messages.map {
            QueuedChatMessage(id: $0.id, text: $0.text, attachmentCount: $0.attachments.count)
        }
    }

    /// Edit gives back text only, so a message with files stays queued
    /// rather than lose them.
    static func isEditable(_ message: QueuedMessage) -> Bool { message.attachments.isEmpty }

    static func seconds(_ duration: Duration) -> TimeInterval {
        let parts = duration.components
        return TimeInterval(parts.seconds) + TimeInterval(parts.attoseconds) / 1e18
    }

    /// The metrics row's figures: speed and cache for the latest answer (the
    /// one being written, else the last), the chat's totals beside them, and
    /// the context at the chat's last request. A part the engine did not
    /// report stays out rather than show a guess.
    static func metrics(stats: ChatStats?, context: ContextUsage?) -> ChatMetricsSnapshot {
        var snapshot = ChatMetricsSnapshot()
        if let stats, let last = stats.last {
            if let writing = last.decodeTokensPerSecond {
                var draft: Double?
                if let proposed = last.draftTokensProposed, proposed > 0 {
                    draft = min(1, Double(last.draftTokensAccepted ?? 0) / Double(proposed))
                }
                snapshot.speed = .init(turns: stats.turns, steps: last.requests,
                                       writingTokensPerSecond: writing,
                                       readingTokensPerSecond: last.prefillTokensPerSecond,
                                       firstTokenLast: last.timeToFirstToken.map(seconds),
                                       firstTokenAverage: stats.averageTimeToFirstToken.map(seconds),
                                       modelTime: last.modelTime > .zero ? seconds(last.modelTime) : nil,
                                       toolTime: last.toolTime > .zero ? seconds(last.toolTime) : nil,
                                       draftAcceptance: draft)
            }
            if let reused = last.cachedPromptTokens {
                let total = stats.total
                snapshot.cache = .init(lastPrompt: last.promptTokens, lastReused: reused,
                                       lastWritten: last.completionTokens,
                                       chatRead: total.promptTokens, chatReused: total.cachedPromptTokens ?? 0)
                snapshot.cache?.draftDecoding = last.draftDisablesReuse ?? (last.draftTokensProposed != nil)
                snapshot.cache?.steps = last.requests
            }
        }
        if let context, context.window > 0 {
            snapshot.context = .init(window: context.window, instructions: context.instructions,
                                     tools: context.tools, conversation: context.conversation,
                                     summaries: context.summary, isEstimate: context.isEstimate,
                                     summarizeAt: min(1, Double(context.trigger) / Double(context.window)))
            snapshot.context?.measuredPrompt = context.measuredPrompt
        }
        return snapshot
    }
}
