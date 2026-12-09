import Foundation
import MferenceAppCore
import Observation

/// Composer v2 over the app's one chat model: the model seat, the metrics row
/// and the busy-chat queue read `ChatViewModel` (team R's runtime). The
/// permission seat, approvals and Settings › Tools wait for the tool
/// pipeline (R's P3) and are not shown until then.
@Observable
public final class LiveChatHarness: ModelSeatModel, ChatMetricsSource, ChatQueueModel {
    @ObservationIgnored let chat: ChatViewModel

    public init(chat: ChatViewModel) {
        self.chat = chat
    }

    // MARK: Model seat

    public var currentModel: AppModel { chat.model }

    public var offeredModels: [AppModel] { chat.modelOptions.map(\.model) }

    public func fact(for model: AppModel) -> ModelSeatFact {
        LiveChatMapping.fact(chat.option(for: model))
    }

    /// No Thinking row yet: requests do not carry a thinking setting until
    /// the runtime takes one, so the row would change nothing (D5 hides it).
    public var thinkingChoices: [ThinkingLevel] { [] }
    public var thinking: ThinkingLevel { .off }

    public func selectModel(_ model: AppModel) {
        guard model != chat.model else { return }
        chat.selectModel(model)
    }

    public func setThinking(_ level: ThinkingLevel) {}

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

    public var canAnswerNow: Bool { isAnswering && chat.visibleAnswerProgress?.canAnswerNow == true }

    /// The composer's text is the chat's draft: `send()` queues it while the
    /// answer runs, attachments included.
    @discardableResult
    public func enqueue(_ text: String) -> Bool {
        guard chat.canQueue else { return false }
        let before = chat.queuedMessages.count
        chat.send()
        return chat.queuedMessages.count > before
    }

    public func edit(_ id: QueuedChatMessage.ID) -> String? {
        guard let message = chat.queuedMessages.first(where: { $0.id == id }),
              LiveChatMapping.isEditable(message) else { return nil }
        chat.removeQueued(id)
        return message.text
    }

    public func steerNow(_ id: QueuedChatMessage.ID) {
        chat.steer(id)
    }

    @discardableResult
    public func steer(_ text: String) -> Bool {
        guard enqueue(text), let id = chat.queuedMessages.last?.id else { return false }
        chat.steer(id)
        return true
    }

    public func remove(_ id: QueuedChatMessage.ID) {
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
        let turns = conversation.orderedMessages.map {
            LongChatLayout.Stored(id: $0.id, index: $0.index, role: $0.role, content: $0.content,
                                  toolCalls: $0.toolCalls, toolCallID: $0.toolCallID, toolName: $0.toolName,
                                  steps: $0.steps, finish: $0.finish)
        }
        return LongChatLayout(turns, summary: summary.map { ($0.text, $0.through) })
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
    /// tool rows once the runtime reports them.
    init(_ messages: [Stored], summary: (text: String, through: Int)?,
         reminders: [Int: Int] = [:], shortened: Set<Int> = []) {
        var calls: [String: ToolCall] = [:]
        var pending: [(index: Int, row: ToolStepRow)] = []
        var covered: [UUID] = []
        for message in messages {
            switch message.role {
            case .user:
                pending = []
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
                let outcome: ToolStepOutcome = if let count = reminders[message.index] {
                    .reminded(repeatCount: count)
                } else if shortened.contains(message.index) {
                    .shortened
                } else {
                    .done(nil)
                }
                pending.append((message.index, ToolStepRow(id: message.id, kind: Self.kind(name),
                                                           subject: Self.subject(call, tool: name),
                                                           outcome: outcome, output: message.content)))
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
        default: .other
        }
    }

    /// What the call ran on: its query, or the page it opened.
    static func subject(_ call: ToolCall?, tool: String) -> String {
        guard case .object(let arguments)? = call?.arguments else { return "" }
        for key in ["query", "url", "path", "title"] {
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
    static func fact(_ option: ModelOption?) -> ModelSeatFact {
        option.map { ModelSeatFact($0.availability) } ?? .download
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
            }
        }
        if let context, context.window > 0 {
            snapshot.context = .init(window: context.window, instructions: context.instructions,
                                     tools: context.tools, conversation: context.conversation,
                                     summaries: context.summary, isEstimate: context.isEstimate,
                                     summarizeAt: min(1, Double(context.trigger) / Double(context.window)))
        }
        return snapshot
    }
}
