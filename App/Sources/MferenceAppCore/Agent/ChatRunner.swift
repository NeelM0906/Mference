import Foundation

/// Where a running answer shows itself: the streaming message, the step
/// card, the batched text, the saved answer and the error. `ChatViewModel`
/// is the one host; the runner never holds presentation state of its own.
@MainActor
protocol ChatRunnerHost: AnyObject {
    /// The clock (tests set it).
    var now: @MainActor () -> Date { get }
    var answerProgress: AnswerProgress? { get }
    func option(for model: AppModel) -> ModelOption?
    func updateStreaming(_ change: (inout ChatMessageItem) -> Void)
    func updateProgress(_ change: (inout AnswerProgress) -> Void)
    /// Streamed text, shown in batches.
    func enqueue(content: String, reasoning: String)
    /// Shows the batched text now.
    func flushNow()
    /// Drops what a cut-short round streamed and has not been shown.
    func discardStreamed()
    /// A message of the answer was saved; the chat shows it if it is on screen.
    func appendFinished(_ message: StoredMessage, conversationID: UUID)
    /// The answer left out its oldest messages to fit (Apple's model).
    func answerTrimmedHistory(conversationID: UUID)
    /// The answer failed with an error the chat shows, with "Try again".
    func answerFailed(_ error: any Error, conversationID: UUID)
    /// The answer's numbers so far (the metrics row), after each model
    /// request and tool call.
    func answerStatsChanged(_ stats: AnswerStats, conversationID: UUID)
    /// The answer is over, however it ended.
    func finishGeneration(conversationID: UUID)
    /// Whether the answer just saved ended with its tool use over: Answer
    /// now on it keeps the tools withdrawn.
    func answerEnded(toolsEnded: Bool, conversationID: UUID)
}

/// Writes one answer: the rounds of model requests and tool calls, Answer
/// now, Stop, and every way tool use ends (spec 3.1). One runner per answer;
/// its state ends with it. There is no fixed number of tool rounds: tool use
/// ends when the model answers, on Answer now or Stop, or when the session
/// stops making progress (`ToolRoundGuard`), and always in a written answer.
@MainActor
public final class ChatRunner {
    /// Times a round that failed because the model called a tool the request
    /// did not list (the engine cannot read such a call) is asked again with
    /// every tool listed, so the call can be answered "Not run".
    static let maxUndeclaredCallRetries = 2

    /// The engine's failure for a call to a tool the request did not list
    /// (`ToolCallParserError.unknownTool`, as `EngineService` passes it on).
    static func isUndeclaredToolCall(_ message: String) -> Bool {
        message.hasPrefix("unknownTool(")
    }
    /// Rounds in which the model may still call tools after tool use ended
    /// (each call answered "Not run"); one more and the answer ends cut off,
    /// with Answer now: the runaway guard for a model that will not write.
    static let maxClosedToolRounds = 2
    /// Told to the model, at the end of the request's last turn (never stored,
    /// and not in the system turn, which stays the same every round so the
    /// engine reuses its prompt prefix), once its tools are withdrawn
    /// (Answer now, a runaway session, a full context, the backstop).
    public static let toolsWithdrawnNote = "Tools are no longer available for this answer. Write the answer now "
        + "from what the tool results above say; where they do not cover something, say so."
    /// Told to the model instead when a tool's own result withdrew the last
    /// tools (web search unavailable): that result says how to answer.
    /// It repeats that result, since later calls in the same round end with
    /// "Not run" results of their own.
    public static func toolsEndedNote(after result: String) -> String {
        "Tools are no longer available for this answer. Write the answer now as this tool result said: \u{201C}"
            + result + "\u{201D}"
    }
    /// Told to the model instead when no tool ran before they were withdrawn
    /// (Answer now while it was still deciding what to look up).
    public static let noToolResultsNote = "Tools are no longer available for this answer, and none was used. "
        + "Answer from what you know, and say what you could not check."
    /// Added after the note above when the person pressed Answer now (or
    /// Answer from what it read): they want the answer quickly, so it is
    /// short, and thinking is turned off where the model allows it (Quick's
    /// template already answers without it; Inkling still thinks a little).
    public static let shortAnswerNote = "The person asked for the answer now, so keep it short: the answer in "
        + "one sentence, then only the key points; keep every item of a list the question asks for that the "
        + "tool results give."
    /// The tool result for a call that was not run because the person asked
    /// for the answer now, or tool use had ended.
    public static let notRunNote = "Not run: the answer is being written now from the results above."
    /// Told to the model, once per answer, when it cited source numbers with
    /// web search offered and nothing searched (it answered from memory as
    /// if from pages); that answer is dropped and it writes again.
    public static let searchBeforeCitingNote = "You wrote source numbers, but nothing has been searched for this "
        + "answer, so they point to nothing. If the question needs current or specific facts, call web_search "
        + "first; otherwise answer without source numbers."
    /// The rewrite logged after an answer request that carried a cut-off
    /// answer's thinking as notes.
    public static let thinkingNotesDropped = "The notes of a cut-off answer are not kept."
    /// The tool result for a call to a tool withdrawn earlier in the answer.
    public static let toolNoLongerAvailableNote = "Not run: this tool is no longer available for this answer; "
        + "do not call it again."

    /// What an "Answer now" request starts from: the cut-off answer's
    /// thinking, how it ended, the tool rounds used, and the steps and
    /// sources it showed.
    struct CarriedThinking {
        var thinking: String
        var finish: ChatFinish
        var round: Int
        var steps: [ChatStep]
        var citations: [ChatCitation]
        /// Tool use had ended for this answer: Answer now writes without
        /// tools, as the answer would have.
        var toolsEnded = false
    }

    // MARK: Dependencies

    private let service: any EngineServicing
    private let store: ConversationStore
    /// What each chat's model was shown beyond its stored messages.
    private let records: ChatRecordBook
    private weak var host: (any ChatRunnerHost)?
    private let conversation: Conversation
    private let model: AppModel
    private let toolbox: (any ChatToolbox)?
    /// A backstop far above any real task, not a limit on how much the
    /// model may look up (`ChatViewModel.maxToolRounds`).
    private let maxToolRounds: Int
    private let carriedSteps: [ChatStep]
    private let carriedCitations: [ChatCitation]
    private var carried: CarriedThinking?

    // MARK: State of this answer

    /// What the current round streamed (kept if the answer is stopped).
    private var roundContent = ""
    private var roundReasoning = ""
    /// "Answer now" was pressed (or the answer started without tools).
    private var answerNowRequested: Bool
    /// Tools withdrawn in this answer (`ToolOutcome.withdrawnTools`), and
    /// whether that left none.
    private var withdrawnToolNames: Set<String> = []
    private var toolUseEnded = false
    /// The result of the call that withdrew the last tools.
    private var toolUseEndedBy = ""
    /// The session stopped making progress (`ToolRoundGuard`), or the
    /// model's context is full of results: the model answers now.
    private var toolSessionEnded = false
    /// The answer was sent back once to search before citing.
    private var askedToSearch = false
    /// Cuts short the tool call in progress (it returns what it has).
    private var cancelToolWork: (() -> Void)?
    /// Cuts short a round in which the model may still call tools.
    private var cancelToolRound: (() -> Void)?
    /// This answer's numbers for the metrics row.
    private(set) var stats = AnswerStats()
    private let clock = ContinuousClock()

    /// `withoutTools` writes the answer from the tool results already in the
    /// chat (Answer from what it read), carrying their `steps` and
    /// `citations`; `carried` starts from a cut-off answer's thinking
    /// ("Answer now"), and its steps and sources replace those.
    init(service: any EngineServicing, store: ConversationStore, records: ChatRecordBook, host: any ChatRunnerHost,
         conversation: Conversation, model: AppModel, toolbox: (any ChatToolbox)?, maxToolRounds: Int,
         withoutTools: Bool, steps: [ChatStep], citations: [ChatCitation], carrying carried: CarriedThinking?) {
        self.service = service
        self.store = store
        self.records = records
        self.host = host
        self.conversation = conversation
        self.model = model
        self.toolbox = toolbox
        self.maxToolRounds = maxToolRounds
        self.carriedSteps = steps
        self.carriedCitations = citations
        self.carried = carried
        self.answerNowRequested = withoutTools
        self.toolSessionEnded = carried?.toolsEnded ?? false
    }

    private func now() -> Date { host?.now() ?? .now }

    /// "Answer now" while it works: stops searching and reading and has the
    /// model write the answer from what the tools returned so far.
    func answerNow() {
        answerNowRequested = true
        host?.updateProgress { $0.canAnswerNow = false }
        cancelToolWork?()
        cancelToolRound?()
    }

    // MARK: The answer loop

    /// Writes the answer and saves it, however it ends. Cancelling the task
    /// that runs it is Stop: what was written so far is kept.
    func run() async {
        let conversation = self.conversation
        let model = self.model
        let toolbox = self.toolbox
        var steps = carriedSteps
        var citations = carriedCitations
        var round = carried?.round ?? 0
        let startedAt = now()
        // How the thinking ended without an answer, while the answer request
        // is under way: stopped or failed before any text, the answer is
        // saved as it was (with "Answer now"), not as stopped or failed.
        var cutOff: ChatFinish?
        // Calls the model made that have no tool result yet; a stop answers
        // them with "Stopped." so the history stays well formed.
        var unanswered: [ToolCall] = []
        // Whether any tool call actually ran (not just "Not run").
        var ranTool = false
        // Ends a runaway session (no fixed round count).
        var progress = ToolRoundGuard(steps: steps, citations: citations)
        // The answer has a tool session: tools offered, or tool results it
        // writes from (Answer from what it read, with the web turned off
        // since). A stray tool call in a chat with neither stays an error.
        let toolSession = toolbox != nil || steps.contains { $0.kind != .elapsed }
        // Divides the characters of tool results a request holds, after a
        // request the model's context could not take.
        var resultShrink = 1
        // How often a round was asked again after a call to a tool no
        // toolbox has (the engine cannot read such a call).
        var undeclaredCallRetries = 0
        // Rounds after tool use ended in which the model called tools anyway.
        var closedToolRounds = 0
        // The answer sent back to search first: kept if the second try is
        // stopped or fails before it writes anything or runs a tool.
        var firstTry: GenerationSummary?
        defer { host?.finishGeneration(conversationID: conversation.id) }
        // Runs before the one above: whether this answer ended with its
        // tool use over.
        defer {
            host?.answerEnded(toolsEnded: toolSession && toolsWithdrawn(round: round),
                              conversationID: conversation.id)
        }

        do {
            // What the person asked Mference to remember (Settings > Memory),
            // read once per answer.
            let memory = ChatMemoryPrompt.text(facts: store.rememberedFacts())
            // The app's own models get a request that only grows (the chat's
            // record, `ChatRequestBuilder`); Apple's model, which keeps no
            // prompt cache and trims its own history, the chat as before.
            if usesRecord { prepareRecord(memory: memory) }
            while true {
                let offerTools = toolbox != nil && !toolsWithdrawn(round: round)
                let hasResults = ranTool || steps.contains { $0.kind != .elapsed }
                // Without a toolbox, Answer from what it read still writes
                // from the tool results in the chat (Web or Offline mode may
                // have changed since the stop).
                var withdrawn: String? = (toolbox != nil && !offerTools)
                    || (toolbox == nil && (answerNowRequested || toolSessionEnded))
                    ? (toolUseEnded ? Self.toolsEndedNote(after: toolUseEndedBy)
                        : hasResults ? Self.toolsWithdrawnNote : Self.noToolResultsNote) : nil
                // Answer now: a short answer, with thinking off where the
                // model allows it.
                let quickly = withdrawn != nil && answerNowRequested
                if quickly, let note = withdrawn { withdrawn = note + " " + Self.shortAnswerNote }
                // Sent back to search: said on this request.
                let searchNote = askedToSearch && offerTools && !ranTool ? Self.searchBeforeCitingNote : nil
                let note = withdrawn ?? searchNote
                let budget = ToolResultBudget.characters(
                    for: model, listed: host?.option(for: model)?.contextLength ?? 0,
                    maximumCompletionTokens: GenerationOptions().maximumCompletionTokens)
                let turns = usesRecord ? recordTurns(note: note, characters: budget, shrink: resultShrink)
                                       : storedTurns(memory: memory, note: note, characters: budget, shrink: resultShrink)
                // Every request of the answer lists the same tools, also once
                // tool use has ended (the note above says so): the template
                // renders them at the top of the prompt, so a changed list
                // would make the engine read the whole prompt again. A call
                // after the end, or to a withdrawn tool, is answered "Not run".
                let options = GenerationOptions(thinking: quickly && model.supportsThinking ? false : nil,
                                                tools: toolbox?.definitions ?? [])
                host?.updateProgress { $0.canAnswerNow = offerTools; $0.isWriting = false; $0.activity = nil }

                cutOff = nil
                var summary: GenerationSummary
                do {
                    if let carrying = carried {
                        // "Answer now" on a cut-off answer: straight to the
                        // answer, from the cut-off thinking (kept for a retry
                        // until that request goes through).
                        cutOff = carrying.finish
                        summary = try await answerAfterThinking(turns: turns, options: options,
                                                                thinking: carrying.thinking, mayCallTools: offerTools)
                        carried = nil
                    } else {
                        summary = try await generateRound(turns: turns, options: options, mayCallTools: offerTools)
                        if ChatThinkingCutoff.endedWithoutAnswer(summary) {
                            cutOff = ChatFinish(summary.finish)
                            let thinkingTokens = summary.completionTokens
                            summary = try await answerAfterThinking(turns: turns, options: options,
                                                                    thinking: roundReasoning, mayCallTools: offerTools)
                            summary.completionTokens += thinkingTokens
                        }
                    }
                } catch is CancellationError where offerTools && answerNowRequested && !Task.isCancelled {
                    // Answer now while the model was deciding what to look
                    // up: drop that round and write the answer without tools.
                    discardRound()
                    continue
                } catch EngineServiceError.requestTooLarge
                            where hasResults && resultShrink < 16 && !Task.isCancelled {
                    // The results outgrew the model's context: shorten them
                    // further and answer from what was gathered.
                    resultShrink *= 2
                    toolSessionEnded = true
                    discardRound()
                    continue
                } catch EngineServiceError.generationFailed(let message)
                            where toolSession && Self.isUndeclaredToolCall(message)
                                && undeclaredCallRetries < Self.maxUndeclaredCallRetries && !Task.isCancelled {
                    // A call to a tool the request does not list: every
                    // request lists the answer's tools, so a name no toolbox
                    // has. Asked again as it was.
                    undeclaredCallRetries += 1
                    discardRound()
                    continue
                }
                // Still no text: it says it ran out of room if either request did.
                if cutOff == .length, ChatThinkingCutoff.endedWithoutAnswer(summary) { summary.finish = .length }

                // Calls after tool use ended are stored and answered "Not run".
                if let toolbox, summary.finish == .toolCalls, !summary.toolCalls.isEmpty {
                    // An answer request that called tools did act: a stop from
                    // here on is an ordinary stop, not a cut-off answer.
                    cutOff = nil
                    try store.append(to: conversation, role: .assistant, content: summary.content,
                                     reasoning: summary.reasoning, model: model, now: now()) {
                        $0.toolCalls = summary.toolCalls
                        $0.finishRawValue = ChatFinish.toolCalls.rawValue
                    }
                    // Stored with the calls: a stop from here on saves none of it again.
                    roundContent = ""
                    roundReasoning = ""
                    unanswered = summary.toolCalls
                    // The step card again (a preamble had switched it to the
                    // text), with Answer now while the tools run.
                    host?.updateStreaming { $0.content = "" }
                    let canAnswerNow = !answerNowRequested && !toolUseEnded
                    host?.updateProgress {
                        $0.isWriting = false
                        $0.canAnswerNow = canAnswerNow
                    }
                    for call in summary.toolCalls {
                        try Task.checkCancellation()
                        // After Answer now or a runaway, the rest are not run.
                        let outcome: ToolOutcome
                        if withdrawnToolNames.contains(call.name) || toolUseEnded {
                            outcome = ToolOutcome(content: Self.toolNoLongerAvailableNote)
                        } else if toolsWithdrawn(round: round) {
                            outcome = ToolOutcome(content: Self.notRunNote)
                        } else {
                            progress.record(call)
                            outcome = await runTool(call, in: toolbox, after: steps)
                            progress.record(outcome)
                            ranTool = true
                            // Web search is unavailable, or keeps finding
                            // nothing: those tools go; with none left, the
                            // model answers now.
                            withdrawnToolNames.formUnion(outcome.withdrawnTools)
                            if offered(toolbox).isEmpty {
                                toolUseEnded = true
                                toolUseEndedBy = outcome.content
                            }
                        }
                        try store.append(to: conversation, role: .tool, content: outcome.content, now: now()) {
                            $0.toolCallID = call.id
                            $0.toolName = call.name
                        }
                        unanswered.removeFirst()
                        steps += outcome.steps
                        Self.merge(outcome.citations, into: &citations)
                        let shownSteps = steps
                        let shownCitations = citations
                        host?.updateStreaming { $0.steps = shownSteps; $0.citations = shownCitations }
                    }
                    try Task.checkCancellation()
                    if offerTools {
                        progress.endRound()
                        if progress.shouldEndToolUse { toolSessionEnded = true }
                    } else {
                        // Told to answer and calling tools again: past the
                        // guard, the answer ends cut off with Answer now.
                        closedToolRounds += 1
                        if closedToolRounds > Self.maxClosedToolRounds { throw ChatRunnerEnd.keptCallingTools }
                    }
                    round += 1
                    host?.updateStreaming { $0.content = ""; $0.reasoning = nil }
                    continue
                }

                // Source numbers with web search offered and nothing searched:
                // once, the answer is dropped and the model searches first.
                if offerTools, !askedToSearch, !ranTool, citations.isEmpty,
                   offered(toolbox).contains(where: { $0.name == "web_search" }),
                   CitationMarkers.removingUnknown(summary.content, valid: []) != summary.content {
                    askedToSearch = true
                    firstTry = summary
                    discardRound()
                    continue
                }
                // A cut-off answer has no text to cite from yet: it keeps every
                // source, for the answer "Answer now" writes. Whitespace alone
                // is no answer text: stored empty.
                let noAnswer = ChatThinkingCutoff.endedWithoutAnswer(summary)
                // With tools in this answer, numbers with no source are removed.
                let content = noAnswer ? "" : toolbox == nil ? summary.content
                    : CitationMarkers.removingUnknown(summary.content, valid: Set(citations.map(\.number)))
                let sources = noAnswer ? citations : Self.shown(citations, in: content)
                let finalSteps = withElapsed(steps, since: startedAt)
                let saved = try store.append(to: conversation, role: .assistant, content: content,
                                             reasoning: summary.reasoning, model: model, now: now()) {
                    $0.steps = finalSteps
                    $0.citations = sources
                    $0.finishRawValue = ChatFinish(summary.finish).rawValue
                    $0.promptTokens = summary.promptTokens
                    $0.completionTokens = summary.completionTokens
                }
                host?.appendFinished(saved, conversationID: conversation.id)
                if summary.historyTrimmed { host?.answerTrimmedHistory(conversationID: conversation.id) }
                return
            }
        } catch {
            let cancelled = error is CancellationError || Task.isCancelled
            answerUnanswered(unanswered, with: cancelled ? "Stopped." : "Failed.")
            // The model kept calling tools after tool use ended (or tools
            // no toolbox has): the answer is left cut off with "Answer now"
            // (a line it wrote before the call is no answer; an answer sent
            // back to search first is kept), never an error. Other failures show.
            let failedAfterTools = if error is ChatRunnerEnd { true }
                else if case EngineServiceError.generationFailed(let message) = error,
                        toolSession, !cancelled, Self.isUndeclaredToolCall(message) { true }
                else { false }
            if failedAfterTools { toolSessionEnded = true }
            let first = firstTry.flatMap { (roundContent.isEmpty || failedAfterTools) && !ranTool ? $0 : nil }
            // A line written before a call that could not be read is no answer.
            let partial = failedAfterTools && first == nil ? ""
                : first.map { CitationMarkers.removingUnknown($0.content, valid: []) } ?? roundContent
            // An answer request the chat is too long for would fail again:
            // that answer is failed (the error says why), with no "Answer now".
            let tooLong = if case EngineServiceError.requestTooLarge = error { true } else { false }
            let keepsCutOff = !tooLong && partial.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            // Stopped after a tool ran in this answer, even one that reported
            // no step (stopped during its first call): the answer keeps its
            // time, so the chat shows it stopped instead of nothing.
            let stoppedInTool = cancelled && ranTool
            savePartial(content: partial,
                        reasoning: first?.reasoning ?? roundReasoning,
                        steps: withElapsed(steps, since: startedAt, always: stoppedInTool), citations: citations,
                        finish: (keepsCutOff ? cutOff : nil) ?? (failedAfterTools ? .stop
                            : cancelled ? .cancelled : .failed))
            if !cancelled, !failedAfterTools {
                host?.answerFailed(error, conversationID: conversation.id)
            }
        }
    }

    /// Requests on the app's own models are rendered from the chat's record.
    private var usesRecord: Bool { model.isEngineModel }

    /// Before the answer's first request: the record takes the system
    /// turn's sections, the date and the memory as they are now.
    private func prepareRecord(memory: String?) {
        let ordered = conversation.orderedMessages
        let base = ChatSystemPrompt.base(model: model)
        let tools = toolbox?.systemPrompt(now: now())
        let date = ChatSystemPrompt.dateNote(now: now())
        let context = ordered.filter { $0.role == .system }.map(\.content)
        let question = ordered.last { $0.role == .user }?.index
        records.update(conversation.id) {
            $0.prepare(base: base, tools: tools, memory: memory, context: context, date: date, anchor: question)
        }
    }

    /// A request on the app's own models: `note` (tools ended, search
    /// first) is logged on the newest message, and the turns are rendered
    /// from the stored messages and the record.
    private func recordTurns(note: String?, characters budget: Int, shrink: Int) -> [ChatTurn] {
        let ordered = conversation.orderedMessages
        if let note, let last = ordered.last(where: { $0.role != .system }) {
            records.update(conversation.id) { $0.add(note, after: last.index) }
        }
        let request = ChatRequestBuilder.request(messages: ordered, record: records[conversation.id] ?? ChatRecord(),
                                                 model: model, seesImages: host?.option(for: model)?.seesImages ?? false,
                                                 characters: budget, shrink: shrink)
        if let reason = request.shortened { records.update(conversation.id) { $0.expectChange(reason) } }
        return request.turns
    }

    /// A request on Apple's model, as the chat always built it: one system
    /// turn with the date, earlier answers without their tool rounds, the
    /// note for this request only on the last turn.
    private func storedTurns(memory: String?, note: String?, characters budget: Int, shrink: Int) -> [ChatTurn] {
        var turns = store.turns(for: conversation, seesImages: host?.option(for: model)?.seesImages ?? false)
        // One system turn, first: the base prompt every model gets, then the
        // tools', the memory, and hidden context stored with the chat.
        let stored = turns.filter { $0.role == .system }.compactMap(\.content)
        turns.removeAll { $0.role == .system }
        let system = [ChatSystemPrompt.text(model: model, now: now()),
                      toolbox?.systemPrompt(now: now()), memory].compactMap { $0 } + stored
        turns.insert(ChatTurn(role: .system, content: system.joined(separator: "\n\n")), at: 0)
        // Many rounds of results: the oldest are shortened to fit (also
        // without a toolbox: Answer from what it read with the web turned
        // off since).
        turns = ToolResultBudget.fit(turns, characters: budget, shrink: shrink)
        if let note, let last = turns.indices.last {
            turns[last].content = [turns[last].content, note].compactMap { $0 }.joined(separator: "\n\n")
        }
        return turns
    }

    /// The toolbox's tools still offered in this answer.
    private func offered(_ toolbox: (any ChatToolbox)?) -> [ToolDefinition] {
        (toolbox?.definitions ?? []).filter { !withdrawnToolNames.contains($0.name) }
    }

    /// Answer now, a runaway session (`ToolRoundGuard`), a full context or
    /// the backstop has ended tool use. There is no time limit: each tool
    /// call has its own (a page read, a search), and the person ends a long
    /// session with Answer now or Stop.
    private func toolsWithdrawn(round: Int) -> Bool {
        answerNowRequested || toolUseEnded || toolSessionEnded || round >= maxToolRounds
    }

    /// Steps plus how long the answer took, when it used tools (`always`:
    /// also when a tool was stopped before it reported a step).
    private func withElapsed(_ steps: [ChatStep], since startedAt: Date, always: Bool = false) -> [ChatStep] {
        guard always || steps.contains(where: { $0.kind != .elapsed }) else { return steps }
        let earlier = steps.last { $0.kind == .elapsed }?.seconds ?? 0
        let seconds = earlier + Int(max(0, now().timeIntervalSince(startedAt)).rounded())
        return steps.filter { $0.kind != .elapsed } + [.elapsed(seconds: seconds)]
    }

    /// Streams one round. A round that may call tools can be cut short by
    /// Answer now (it throws `CancellationError` with the answer still
    /// running). `thinking` is reasoning the round continues from (the
    /// answer request after a cut-off).
    private func generateRound(turns: [ChatTurn], options: GenerationOptions,
                               mayCallTools: Bool, thinking: String = "") async throws -> GenerationSummary {
        roundContent = ""
        roundReasoning = thinking
        if usesRecord {
            records.update(conversation.id) { $0.sent(turns: turns, tools: options.tools.map(\.name)) }
        }
        let stream = service.generate(model: model, turns: turns, options: options)
        let clock = self.clock
        let started = clock.now
        let round = Task { [weak self] () async throws -> (GenerationSummary?, Duration?) in
            var summary: GenerationSummary?
            var firstToken: Duration?
            for try await update in stream {
                guard let self, let host = self.host else { break }
                switch update {
                case .content, .reasoning, .toolCall:
                    if firstToken == nil { firstToken = clock.now - started }
                case .prepared, .completed:
                    break
                }
                switch update {
                case .prepared, .toolCall:
                    break
                case .content(let text):
                    self.roundContent += text
                    host.enqueue(content: text, reasoning: "")
                    if host.answerProgress?.isWriting == false {
                        host.updateProgress { $0.isWriting = true; $0.canAnswerNow = false }
                    }
                case .reasoning(let text):
                    self.roundReasoning += text
                    host.enqueue(content: "", reasoning: text)
                case .completed(let done):
                    summary = done
                }
            }
            try Task.checkCancellation()
            return (summary, firstToken)
        }
        if mayCallTools {
            cancelToolRound = { round.cancel() }
            if answerNowRequested { round.cancel() }
        }
        defer { cancelToolRound = nil }
        let (summary, firstToken) = try await withTaskCancellationHandler {
            try await round.value
        } onCancel: {
            round.cancel()
        }
        try Task.checkCancellation()
        guard let summary else { throw ChatError.endedEarly }
        host?.flushNow()
        stats.add(summary, elapsed: clock.now - started, firstToken: firstToken)
        host?.answerStatsChanged(stats, conversationID: conversation.id)
        return summary
    }

    /// Drops what a cut-short round streamed.
    private func discardRound() {
        roundContent = ""
        roundReasoning = ""
        host?.discardStreamed()
    }

    /// Runs one tool call, showing its progress on the answer's step list.
    /// Answer now cancels only the call, which returns what it
    /// has; Stop cancels the whole answer.
    private func runTool(_ call: ToolCall, in toolbox: any ChatToolbox, after steps: [ChatStep]) async -> ToolOutcome {
        let (events, continuation) = AsyncStream<ToolProgress>.makeStream()
        let consumer = Task { [weak self] in
            var live = steps
            for await event in events {
                guard let host = self?.host else { continue }
                switch event {
                case .started(let activity):
                    host.updateProgress { $0.activity = activity }
                case .finished(let step):
                    live.append(step)
                    let shown = live
                    host.updateStreaming { $0.steps = shown }
                }
            }
        }
        let started = clock.now
        let work = Task { await toolbox.run(call) { continuation.yield($0) } }
        cancelToolWork = { work.cancel() }
        if answerNowRequested { work.cancel() }
        let outcome = await withTaskCancellationHandler {
            await work.value
        } onCancel: {
            work.cancel()
        }
        cancelToolWork = nil
        continuation.finish()
        await consumer.value
        host?.updateProgress { $0.activity = nil }
        stats.toolCalls += 1
        stats.toolTime += clock.now - started
        host?.answerStatsChanged(stats, conversationID: conversation.id)
        return outcome
    }

    /// The thinking ended before any answer text: ask once more with
    /// thinking off and the same tools, its end given as notes
    /// (`ChatThinkingCutoff`). The thinking stays on the answer. If this also
    /// ends without text, the answer shows "Answer now".
    private func answerAfterThinking(turns: [ChatTurn], options: GenerationOptions,
                                     thinking: String, mayCallTools: Bool) async throws -> GenerationSummary {
        // Whitespace the first request wrote before the cap is no answer.
        roundContent = ""
        roundReasoning = thinking
        try Task.checkCancellation()
        host?.flushNow()
        host?.updateStreaming { $0.content = "" }
        // Its notes are for this request only: the next one, if any, leaves them out.
        defer {
            if usesRecord { records.update(conversation.id) { $0.expectChange(Self.thinkingNotesDropped) } }
        }
        var answer = try await generateRound(turns: ChatThinkingCutoff.answerTurns(turns, thinking: thinking),
                                             options: ChatThinkingCutoff.answerOptions(after: options),
                                             mayCallTools: mayCallTools, thinking: thinking)
        answer.reasoning = roundReasoning.isEmpty ? nil : roundReasoning
        return answer
    }

    private func answerUnanswered(_ calls: [ToolCall], with text: String) {
        for call in calls {
            _ = try? store.append(to: conversation, role: .tool, content: text, now: now()) {
                $0.toolCallID = call.id
                $0.toolName = call.name
            }
        }
    }

    private func savePartial(content: String, reasoning: String,
                             steps: [ChatStep], citations: [ChatCitation], finish: ChatFinish) {
        host?.flushNow()
        // A cut-off answer is saved even when empty, so "Answer now" stays.
        guard !content.isEmpty || !reasoning.isEmpty || !steps.isEmpty || finish == .length || finish == .stop
        else { return }
        guard let saved = try? store.append(to: conversation, role: .assistant, content: content,
                                            reasoning: reasoning, model: model, now: now(), configure: {
                                                $0.steps = steps
                                                $0.citations = citations
                                                $0.finishRawValue = finish.rawValue
                                            }) else { return }
        host?.appendFinished(saved, conversationID: conversation.id)
    }

    // MARK: Helpers

    static func merge(_ new: [ChatCitation], into citations: inout [ChatCitation]) {
        for citation in new {
            guard let index = citations.firstIndex(where: { $0.number == citation.number }) else {
                citations.append(citation)
                continue
            }
            // The same source again: a later call may have read it.
            if citation.isRead { citations[index].wasRead = true }
            if citations[index].snippet == nil { citations[index].snippet = citation.snippet }
        }
        citations.sort { $0.number < $1.number }
    }

    /// The sources an answer shows: those it cites and the pages it read,
    /// in number order. Numbers stay as the model saw them, so "[3]" still
    /// opens source 3.
    static func shown(_ citations: [ChatCitation], in answer: String) -> [ChatCitation] {
        let valid = Set(citations.map(\.number))
        var used: Set<Int> = []
        for segment in CitationMarkers.segments(answer, valid: valid) {
            if case .citation(let number) = segment { used.insert(number) }
        }
        return citations.filter { used.contains($0.number) || $0.isRead }
    }
}

/// How the runner ends an answer early on its own.
enum ChatRunnerEnd: Error {
    /// Tool use had ended and the model kept calling tools.
    case keptCallingTools
}

enum ChatError: Error {
    case endedEarly

    var userMessage: String {
        switch self {
        case .endedEarly: "The answer ended before it was finished. Try again."
        }
    }
}
