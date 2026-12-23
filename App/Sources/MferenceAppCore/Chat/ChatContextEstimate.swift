import Foundation

extension ContextUsage {
    /// A request's share of the context, by part, for the metrics row:
    /// `record` is the chat's record on the app's own models (nil on Apple's),
    /// `shortened` the stored tool results the request sent shorter.
    static func measured(_ turns: [ChatTurn], tools: [ToolDefinition], budget: ContextBudget,
                         record: ChatRecord?, shortened: Set<Int>) -> ContextUsage {
        let sections = record?.sections ?? []
        let toolText = sections.filter { $0.kind == .tools }.reduce(0) { $0 + $1.text.count }
        let systemText = turns.first.map { ContextBudget.characters([$0]) } ?? 0
        let summaryText = record?.summary != nil && turns.count > 1 ? ContextBudget.characters([turns[1]]) : 0
        let rest = ContextBudget.characters(turns) - systemText - summaryText
        let usage = ContextUsage(
            window: budget.window, trigger: budget.trigger,
            instructions: ContextBudget.tokens(characters: max(0, systemText - toolText)),
            tools: ContextBudget.tokens(characters: toolText + ContextBudget.characters(tools)),
            summary: ContextBudget.tokens(characters: summaryText),
            conversation: ContextBudget.tokens(characters: rest),
            shortenedResults: shortened, hasPartialFileText: turns.contains(where: \.hasPartialFileText))
        return usage
    }
}

/// The context a chat's next request would fill, estimated without a
/// request: the metrics row's ring as soon as the chat is on screen, empty
/// chats included. It builds the request as `ChatRunner` would, from a copy
/// of the chat's record, which is left as the next answer finds it.
@MainActor
enum ChatContextEstimate {
    /// `conversation` nil: a new chat, not stored yet. `tools`: the tools an
    /// answer would offer now (nil on Apple's model).
    static func usage(conversation: Conversation?, record: ChatRecord?, model: AppModel, option: ModelOption?,
                      tools: ToolAnswer?, memory: String?, store: ConversationStore, now: Date,
                      pendingExcerpt: String? = nil) -> ContextUsage {
        let budget = ContextBudget(model: model, listed: option?.contextLength ?? 0,
                                   textContextCeiling: option?.textContextCeiling)
        let seesImages = option?.seesImages ?? false
        let definitions = tools?.definitions ?? []
        // This row is never inserted or attached to a conversation. Reuse
        // the normal date anchor, request renderer and component accounting.
        let preview = pendingExcerpt.map { StoredMessage(index: 0, role: .user, content: $0, createdAt: now) }
        let messages = preview.map { [$0] } ?? conversation.map { store.history(in: $0) } ?? []
        let question = messages.last { $0.role == .user }
        let sentAt = question?.createdAt ?? now
        guard model.isEngineModel else {
            // Apple's model: one system turn with the date, as the runner
            // builds it there.
            var turns = preview.map { [$0.turn] } ?? conversation.map { store.turns(for: $0, seesImages: seesImages) } ?? []
            let stored = turns.filter { $0.role == .system }.compactMap(\.content)
            turns.removeAll { $0.role == .system }
            let system = [ChatSystemPrompt.text(model: model, now: sentAt), tools?.systemPrompt(now: sentAt), memory]
                .compactMap { $0 } + stored
            turns.insert(ChatTurn(role: .system, content: system.joined(separator: "\n\n")), at: 0)
            turns = ToolResultBudget.fit(turns, characters: budget.characters, shrink: 1)
            return .measured(turns, tools: definitions, budget: budget, record: nil, shortened: [])
        }
        var record = record ?? ChatRecord()
        record.prepare(base: ChatSystemPrompt.base(model: model), tools: tools?.systemPrompt(now: sentAt),
                       memory: memory, context: messages.filter { $0.role == .system }.map(\.content),
                       date: ChatSystemPrompt.dateNote(now: sentAt),
                       anchor: ChatSystemPrompt.dateAnchor(for: question),
                       restoring: messages.contains { $0.role == .assistant },
                       currentQuestion: messages.last?.role == .user)
        let request = ChatRequestBuilder.request(messages: messages, record: record, model: model,
                                                 seesImages: seesImages, budget: budget,
                                                 characters: budget.characters)
        return .measured(request.turns, tools: definitions, budget: budget, record: record,
                         shortened: request.shortenedResults)
    }
}
