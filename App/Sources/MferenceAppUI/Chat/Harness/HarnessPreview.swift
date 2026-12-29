import Foundation
import MferenceAppCore
import Observation

// Preview data for composer v2 and the long-chat rows. Figures are
// illustrative, as on the design canvas, not measurements. These stand in
// for the chat runtime and the tool registry until `Adapters/` wires them.

/// One chat's composer state with preview data: the model seat, the
/// permission seat, the metrics row, approvals and the queue.
@Observable
public final class HarnessPreviewChat: ModelSeatModel, PermissionSeatModel, ChatMetricsSource,
    ToolApprovalModel, ChatQueueModel, SkillPickerModel {
    public var currentModel: AppModel
    public var offeredModels: [AppModel]
    public var facts: [AppModel: ModelSeatFact]
    public var thinking: ThinkingLevel
    public var permissionMode: ComposerPermissionMode
    public var hasConfirmedAllowChanges = false
    public var metrics: ChatMetricsSnapshot
    public var isAnswering: Bool
    public var queued: [QueuedChatMessage]
    public var pendingApprovals: [ApprovalCardRequest]
    /// Every answer, newest last, for tests.
    public private(set) var answers: [(ApprovalCardRequest, ApprovalDecision)] = []
    public private(set) var steered: [String] = []
    public private(set) var summarizeCount = 0
    public private(set) var answerNowCount = 0
    public private(set) var stopCount = 0
    public var skillChoices: [SkillChoice]
    public private(set) var skill: SkillChoice.ID?

    public init(currentModel: AppModel = .gemma4_12b,
                offeredModels: [AppModel] = HarnessPreview.models,
                facts: [AppModel: ModelSeatFact] = HarnessPreview.facts,
                thinking: ThinkingLevel? = nil,
                permissionMode: ComposerPermissionMode = .defaultMode,
                metrics: ChatMetricsSnapshot = HarnessPreview.metrics,
                isAnswering: Bool = false,
                queued: [QueuedChatMessage] = [],
                pendingApprovals: [ApprovalCardRequest] = [],
                skillChoices: [SkillChoice] = [], skill: SkillChoice.ID? = nil) {
        self.currentModel = currentModel
        self.offeredModels = offeredModels.filter(\.isCurrent)
        self.facts = facts
        self.thinking = thinking ?? LiveChatMapping.thinking(nil, model: currentModel)
        self.permissionMode = permissionMode
        self.metrics = metrics
        self.isAnswering = isAnswering
        self.queued = queued
        self.pendingApprovals = pendingApprovals
        self.skillChoices = skillChoices
        self.skill = skill
    }

    // Model seat

    public func fact(for model: AppModel) -> ModelSeatFact {
        facts[model] ?? LiveChatMapping.fact(nil)
    }

    public var thinkingChoices: [ThinkingLevel] {
        currentModel.supportsThinking ? ThinkingLevel.switchChoices : []
    }

    public func selectModel(_ model: AppModel) {
        guard offeredModels.contains(model), model.isCurrent, fact(for: model).isPickable,
              model != currentModel else { return }
        // Today's behavior: the current model unloads before the next loads.
        if facts[currentModel] == .loaded { facts[currentModel] = .onThisMac }
        currentModel = model
        facts[model] = .loaded
        thinking = LiveChatMapping.thinking(nil, model: model)
    }

    public func setThinking(_ level: ThinkingLevel) {
        guard thinkingChoices.contains(level) else { return }
        thinking = level
    }

    // Permission seat

    public func setPermissionMode(_ mode: ComposerPermissionMode) {
        if mode == .allowChanges { hasConfirmedAllowChanges = true }
        permissionMode = mode
    }

    // Metrics

    public var canSummarizeNow: Bool { !isAnswering }

    public func summarizeNow() { summarizeCount += 1 }

    // Approvals

    public var pendingApproval: ApprovalCardRequest? { pendingApprovals.first }

    public func tick(_ choice: String, isOn: Bool, in request: ApprovalCardRequest) {
        guard let index = pendingApprovals.firstIndex(where: { $0.id == request.id }),
              let box = pendingApprovals[index].choices.firstIndex(where: { $0.id == choice }) else { return }
        pendingApprovals[index].choices[box].isOn = isOn
    }

    public func answer(_ request: ApprovalCardRequest, with decision: ApprovalDecision) {
        guard let index = pendingApprovals.firstIndex(where: { $0.id == request.id }) else { return }
        pendingApprovals.remove(at: index)
        answers.append((request, decision))
    }

    // Skills

    public var skillInUse: SkillInUse? {
        skillChoices.first { $0.id == skill }.map { SkillInUse(title: $0.title) }
    }

    @discardableResult
    public func useSkill(_ id: SkillChoice.ID?) -> Bool {
        guard id == nil || skillChoices.contains(where: { $0.id == id }) else { return false }
        skill = id
        return true
    }

    // Queue

    public var canAnswerNow: Bool { isAnswering }

    public var canSendQueuedNow: Bool { !isAnswering }

    @discardableResult
    public func enqueue(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        queued.append(QueuedChatMessage(text: trimmed))
        return true
    }

    public func edit(_ id: QueuedChatMessage.ID) -> String? {
        guard let index = queued.firstIndex(where: { $0.id == id }), queued[index].isEditable else { return nil }
        return queued.remove(at: index).text
    }

    public func steerNow(_ id: QueuedChatMessage.ID) {
        guard let index = queued.firstIndex(where: { $0.id == id }) else { return }
        steered.append(queued.remove(at: index).text)
    }

    @discardableResult
    public func steer(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        steered.append(trimmed)
        return true
    }

    public func remove(_ id: QueuedChatMessage.ID) {
        queued.removeAll { $0.id == id }
    }

    public func answerNow() { answerNowCount += 1 }

    public func stop() {
        stopCount += 1
        isAnswering = false
    }
}

/// Settings › Tools with preview data.
@Observable
public final class HarnessPreviewTools: ToolSettingsPage {
    public var defaultPermissionMode: ComposerPermissionMode
    public var plugins: [ToolPluginSettings]

    public init(defaultPermissionMode: ComposerPermissionMode = .defaultMode,
                plugins: [ToolPluginSettings] = HarnessPreview.plugins) {
        self.defaultPermissionMode = defaultPermissionMode
        self.plugins = plugins
    }

    public func setAccess(_ access: ToolAccess, for toolID: String) {
        for p in plugins.indices {
            if let t = plugins[p].tools.firstIndex(where: { $0.id == toolID }),
               plugins[p].tools[t].allowedAccess.contains(access) {
                plugins[p].tools[t].access = access
                plugins[p].tools[t].followsMode = false
            }
        }
    }

    public func resetAccess(for toolID: String) {
        for p in plugins.indices {
            if let t = plugins[p].tools.firstIndex(where: { $0.id == toolID }) {
                plugins[p].tools[t].followsMode = true
            }
        }
    }
}

/// The canvas's figures and rows.
public enum HarnessPreview {
    public static let models = AppModel.engineModels

    public static let facts: [AppModel: ModelSeatFact] = [
        .gemma4_12b: .loaded, .minicpm5_15b: .onThisMac, .swiftQwen4: .download, .k2Horizon_3_7b: .onThisMac,
        .museGlimmer30B: .onThisMac,
    ]

    public static let metrics = ChatMetricsSnapshot(
        speed: .init(turns: 6, steps: 14, writingTokensPerSecond: 41, readingTokensPerSecond: 610,
                     firstTokenLast: 0.9, firstTokenAverage: 1.4, modelTime: 72, toolTime: 18,
                     draftAcceptance: 0.72),
        cache: .init(lastPrompt: 11_240, lastReused: 10_460, lastWritten: 412, chatRead: 64_100, chatReused: 59_600),
        context: .init(window: 32_768, instructions: 1_200, tools: 2_400, conversation: 7_000, summaries: 500,
                       isEstimate: true))

    public static let eventApproval = ApprovalCardRequest(
        question: "Add this event to Calendar?", systemImage: "calendar",
        previewTitle: "Lisbon: Casa do Patio", previewDetail: "Sat 14 – Wed 18 March · all day · Personal",
        position: 1, total: 2)

    public static let reminderApproval = ApprovalCardRequest(
        question: "Add this reminder?", systemImage: "checklist",
        previewTitle: "Pay the Casa do Patio deposit", previewDetail: "Friday 9:00 · Reminders",
        position: 2, total: 2)

    public static let skills = [
        SkillChoice(id: "unsubscribe", title: "Unsubscribe", detail: "Leave the newsletters you pick", systemImage: "envelope"),
        SkillChoice(id: "unpay", title: "Unpay", detail: "Find what you pay for every month", systemImage: "creditcard"),
        SkillChoice(id: "weekly-review", title: "Weekly review", detail: "Added by you", systemImage: "doc.text"),
    ]

    public static let queue: [QueuedChatMessage] = [
        QueuedChatMessage(text: "Also look at flights from Berlin that week"),
        QueuedChatMessage(text: "Keep the whole trip under €900"),
    ]

    public static let flightsOutput: String = {
        let head = ["BER 06:10 → LIS 08:45 · TAP 551 · €118",
                    "BER 07:25 → LIS 09:55 · easyJet 5583 · €96",
                    "BER 08:40 → LIS 11:20 · Lufthansa 1166 · €141"]
        let middle = (1...212).map { "BER → LIS · fare \($0)" }
        return (head + middle + ["Prices include one cabin bag · checked 17:02"]).joined(separator: "\n")
    }()

    public static let hotelGroup = ToolStepGroup(rows: [
        ToolStepRow(kind: .webSearch, subject: "quiet hotels Alfama Lisbon", outcome: .done("8 results")),
        ToolStepRow(kind: .webSearch, subject: "Memmo Alfama price March", outcome: .done("6 results")),
        ToolStepRow(kind: .webSearch, subject: "Casa do Patio Lisbon", outcome: .done("5 results")),
        ToolStepRow(kind: .readPage, subject: "memmohotels.example/alfama", outcome: .done(nil)),
        ToolStepRow(kind: .readPage, subject: "casadopatio.example", outcome: .done(nil)),
        ToolStepRow(kind: .readCalendar, subject: "14–18 March", outcome: .done("1 event")),
    ], duration: 8.2)

    public static let flightGroup = ToolStepGroup(rows: [
        ToolStepRow(kind: .webSearch, subject: "flights Berlin to Lisbon 14 March morning", outcome: .done("8 results")),
        ToolStepRow(kind: .readPage, subject: "skyfares.example/ber-lis", outcome: .shortened, output: flightsOutput),
        ToolStepRow(kind: .webSearch, subject: "flights Berlin to Lisbon 14 March morning",
                    outcome: .reminded(repeatCount: 3)),
        ToolStepRow(kind: .readPage, subject: "airline.example/offers", outcome: .failed("Did not load")),
        ToolStepRow(kind: .webSearch, subject: "easyJet 5583 cabin bag", outcome: .done("4 results")),
        ToolStepRow(kind: .readPage, subject: "easyjet.example/bags", outcome: .done(nil)),
        ToolStepRow(kind: .webSearch, subject: "Lufthansa 1166 March fare", outcome: .done("3 results")),
    ], duration: 14.6)

    public static let summary = SummaryDividerItem(
        messageCount: 18,
        summary: "Trip to Lisbon, 14–18 March. Chosen: Casa do Patio, €148 a night, event added to Calendar. Deposit reminder set for Friday. Still open: flights from Berlin, whole trip under €900.")

    public static let plugins: [ToolPluginSettings] = [
        ToolPluginSettings(id: "web", title: "Web", systemImage: "globe", tools: [
            ToolSettingEntry(id: "web.search", title: "Search the web", effect: .leavesMac,
                             detail: "only when Web is on", access: .allow),
            ToolSettingEntry(id: "web.open", title: "Open a page", effect: .leavesMac,
                             detail: "only when Web is on", access: .allow),
        ]),
        ToolPluginSettings(id: "files", title: "Files", systemImage: "folder", tools: [
            ToolSettingEntry(id: "files.search", title: "Search your files", effect: .reads,
                             detail: "folders chosen in Find", access: .allow),
            ToolSettingEntry(id: "files.read", title: "Read a file", effect: .reads, access: .allow),
        ]),
        ToolPluginSettings(id: "notes", title: "Notes", systemImage: "note.text", isNew: true, tools: [
            ToolSettingEntry(id: "notes.search", title: "Search notes", effect: .reads, access: .allow),
            ToolSettingEntry(id: "notes.create", title: "Create a note", effect: .changes, access: .ask),
        ]),
        ToolPluginSettings(id: "calendar", title: "Calendar and reminders", systemImage: "calendar", isNew: true, tools: [
            ToolSettingEntry(id: "calendar.read", title: "Read events and reminders", effect: .reads, access: .allow),
            ToolSettingEntry(id: "calendar.addEvent", title: "Add an event", effect: .changes, access: .ask),
            ToolSettingEntry(id: "calendar.addReminder", title: "Add a reminder", effect: .changes, access: .ask),
        ]),
        ToolPluginSettings(id: "mail", title: "Mail", systemImage: "envelope", isNew: true,
                           footnote: "Chats never send mail. You send drafts from Mail.", tools: [
            ToolSettingEntry(id: "mail.search", title: "Search mail", effect: .reads, access: .ask),
            ToolSettingEntry(id: "mail.draft", title: "Write a draft", effect: .changes,
                             detail: "saved in Mail's Drafts", access: .ask),
        ]),
        ToolPluginSettings(id: "memory", title: "Memory", systemImage: "lightbulb", tools: [
            ToolSettingEntry(id: "memory.remember", title: "Remember a fact", effect: .changes,
                             detail: "shown in Settings › Memory", access: .ask),
        ]),
    ]
}
