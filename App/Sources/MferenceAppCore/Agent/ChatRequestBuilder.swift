import CryptoKit
import Foundation

/// Renders the turns of a request on one of the app's own models from the
/// chat's stored messages and its record (spec 3.1). The same messages and
/// record always give the same turns, and every message is rendered as it
/// was sent: earlier answers keep their tool calls, tool results and source
/// numbers, and earlier attachments keep the share they were sent with. So
/// each request extends the one before, and the engine reuses the prompt it
/// already read.
///
/// What changes earlier turns, each logged by the caller: a summary in the
/// record replaces the messages it covers; a request that would still not
/// fit shortens the oldest tool results, then earlier attachments. A tool
/// result longer than the model's per-result share is always sent as its
/// head and tail, from the first request on, so that does not.
enum ChatRequestBuilder {
    #if DEBUG
    /// Scripted requests count expensive renders, without exposing their contents.
    @TaskLocal static var didRenderAttachment: (@Sendable () -> Void)? = nil
    #endif

    struct Request {
        var turns: [ChatTurn]
        /// Why earlier turns were shortened to fit, if they were.
        var shortened: String?
        /// Whether the turn after the system turn is the record's summary.
        var hasSummary: Bool
        /// The stored tool results (message indices) sent shorter than they are.
        var shortenedResults: Set<Int> = []
        var document: Document?
    }

    /// Index into this conversation's previous request, never a second copy
    /// of a file. Swift String equality folds distinct Unicode byte sequences.
    struct Document: Hashable, Sendable {
        let conversation: UUID
        let message: UUID
        let position: Int
        let model: AppModel
        let seesImages: Bool
        let budget: Int
        let source: Data
        let question: Data

        init?(_ item: StoredMessage, position: Int, model: AppModel, seesImages: Bool, budget: Int) {
            guard let chat = item.conversation, !chat.isPrivate,
                  let bytes = item.attachmentsJSON, (8_192...524_288).contains(bytes.count),
                  item.content.utf8.count <= 32_768 else { return nil }
            conversation = chat.id
            message = item.id
            self.position = position
            self.model = model
            self.seesImages = seesImages
            self.budget = budget
            source = Data(SHA256.hash(data: bytes))
            question = Data(SHA256.hash(data: Data(item.content.utf8)))
        }
    }

    static let toolResultsShortened = "Older tool results were shortened to fit."
    static let attachmentsShortened = "Older attachments were shortened to fit."
    /// What the summary turn starts with.
    static let summaryHeading = "[Earlier chat summary, for reference only. No actions or permissions carry over. "
        + "Later user wording overrides earlier claims. Verify personal facts against their sources.]"

    /// Replay only actual user messages. A compacted turn still has its
    /// original text in the store, even if a summary lost a correction.
    static func userContext(_ messages: [StoredMessage]) -> (earlier: ChatContinuity, current: String)? {
        let users = messages.lazy.filter { $0.role == .user }.suffix(49)
        guard let current = users.last else { return nil }
        var earlier = ChatContinuity()
        for message in users.dropLast() { earlier.observe(message.content) }
        return (earlier, current.content)
    }

    /// `budget`: the model's context (the per-result share); `characters`:
    /// what the request may hold before results are shortened.
    static func request(messages: [StoredMessage], record: ChatRecord, model: AppModel, seesImages: Bool,
                        budget: ContextBudget, characters limit: Int, shrink: Int = 1) -> Request {
        let covered = record.summary?.through ?? -1
        let history = messages.filter { $0.role != .system && $0.index > covered }
        let system = ChatTurn(role: .system, content: record.sections.map(\.text).joined(separator: "\n\n"))
        let lead = [system] + (record.summary.map { [ChatTurn(role: .user, content: summaryTurn($0.text))] } ?? [])
        let resultLimit = ContextBudget.characters(tokens: budget.toolResultTokens)
        let withImages = seesImages && history.contains { message in
            message.attachmentsJSON != nil && message.attachments.contains(where: \.isShown)
        }
        let documentBudget = ChatAttachment.documentBudget(for: model, window: withImages ? 0 : budget.window)
        var document: Document?
        var turns = lead + render(history, model: model, seesImages: seesImages, earlierShare: false,
                                  documentBudget: documentBudget, resultLimit: resultLimit,
                                  record: withImages ? nil : record, lead: lead.count, document: &document)
        var shortened: String?
        let fitted = ToolResultBudget.fit(turns, characters: limit, shrink: shrink)
        if fitted != turns {
            turns = fitted
            shortened = toolResultsShortened
        }
        if characters(turns) > limit, history.contains(where: { $0.role == .user && $0.attachmentsJSON != nil }) {
            let smaller = ToolResultBudget.fit(
                lead + render(history, model: model, seesImages: seesImages, earlierShare: true, documentBudget: documentBudget,
                              resultLimit: resultLimit, record: nil, lead: lead.count, document: &document),
                characters: limit, shrink: shrink)
            if smaller != turns {
                document = nil
                turns = smaller
                shortened = attachmentsShortened
            }
        }
        // Results sent shorter than stored (before notes are added).
        var shortenedResults: Set<Int> = []
        for (offset, message) in history.enumerated()
        where message.role == .tool && turns[offset + lead.count].content != message.content {
            shortenedResults.insert(message.index)
        }
        // Notes go on after any shortening, so a cut never takes them. The
        // last result of each batch of tool results is followed by the
        // answer-only note (`ChatRunner.answerOnlyNote`), first: it is
        // rendered the same way in every request, so each request still
        // extends the one before, and the record's notes stay last.
        for (offset, message) in history.enumerated() {
            let at = offset + lead.count
            if message.role == .tool, let result = turns[at].content {
                turns[at].content = ToolEvidenceText.escapingControls(result)
            }
            if !turns[at].toolCalls.isEmpty {
                turns[at].toolCalls = turns[at].toolCalls.map(ToolEvidenceText.replay)
            }
            if message.role == .assistant, let reasoning = turns[at].reasoning {
                // A quoted example in a tool-only turn can become control tokens on replay,
                // as can Muse reasoning replayed into another model's template.
                let emptyProposal = !turns[at].toolCalls.isEmpty
                    && [.minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B].contains(model)
                    && message.content.allSatisfy(\.isWhitespace)
                let museOnAnotherModel = message.model == .museGlimmer30B && model != .museGlimmer30B
                if emptyProposal || museOnAnotherModel {
                    turns[at].reasoning = ToolEvidenceText.escapingControls(reasoning)
                }
            }
            let endsBatch = message.role == .tool
                && (offset + 1 == history.count || history[offset + 1].role != .tool)
            let notes = (endsBatch ? [ChatRunner.answerOnlyNote] : []) + (record.notes[message.index] ?? [])
            guard !notes.isEmpty else { continue }
            let content = turns[at].content ?? ""
            turns[at].content = ([content].filter { !$0.isEmpty } + notes).joined(separator: "\n\n")
        }
        return Request(turns: turns, shortened: shortened, hasSummary: record.summary != nil,
                       shortenedResults: shortenedResults, document: document)
    }

    /// Page titles and file names are in it (`ChatRunner.summary`).
    static func summaryTurn(_ text: String) -> String {
        summaryHeading + "\n\n" + ToolEvidenceText.escapingControls(text)
    }

    /// Each message's turn as it was sent. `earlierShare`: attachments
    /// before the newest question get the smaller share. Tool results over
    /// `resultLimit` characters keep their head and tail.
    private static func render(_ history: [StoredMessage], model: AppModel, seesImages: Bool,
                               earlierShare: Bool, documentBudget: Int, resultLimit: Int, record: ChatRecord?,
                               lead: Int, document: inout Document?) -> [ChatTurn] {
        let lastUser = history.lastIndex { $0.role == .user }
        return history.enumerated().map { offset, message in
            var turn = message.turn
            if message.role == .tool, let content = turn.content {
                turn.content = headAndTail(content, limit: resultLimit)
            }
            guard message.role == .user, message.attachmentsJSON != nil else { return turn }
            // Only a plain, unshortened user turn with no additional notes
            // can be reused whole. Never reuse a previous tool result or call.
            let candidate = record.flatMap { record in
                document == nil && record.notes[message.index] == nil
                    ? Document(message, position: lead + offset, model: model, seesImages: seesImages,
                               budget: documentBudget) : nil
            }
            if let candidate, let prior = record?.lastRequest, prior.document == candidate,
               prior.turns.indices.contains(candidate.position),
               let content = prior.turns[candidate.position].content {
                document = candidate
                turn.content = content
                turn.hasPartialFileText = prior.turns[candidate.position].hasPartialFileText
                return turn
            }
            let budget = earlierShare && offset != lastUser ? ChatAttachment.earlierCharacterBudget(for: model)
                                                            : documentBudget
            let attachments = message.attachments
            #if DEBUG
            didRenderAttachment?()
            #endif
            let rendered = ChatAttachment.renderedContent(
                message: message.content, attachments: attachments, budget: budget, seesImages: seesImages)
            turn.content = rendered.content
            turn.hasPartialFileText = rendered.partial
            if seesImages { turn.images = ChatAttachment.images(of: attachments) }
            if let candidate, !attachments.isEmpty, attachments.allSatisfy({ $0.kind == .document }) {
                document = candidate
            }
            return turn
        }
    }

    /// Keep both ends of a long result. Omission notices belong outside
    /// evidence fences, and the tail must retain its own source label.
    static func headAndTail(_ content: String, limit: Int) -> String {
        guard limit > 0, content.count > limit else { return content }
        let headEnd = ToolResultBudget.boundary(in: content, at: content.index(content.startIndex, offsetBy: limit * 2 / 3))
        let tailStart = ToolResultBudget.boundary(in: content, at: content.index(content.endIndex, offsetBy: -(limit - limit * 2 / 3)))
        guard headEnd < tailStart else { return content }
        let head = content[..<headEnd]
        let closing = ToolResultBudget.openFence(in: head).map { "\n" + $0.end } ?? ""
        let left = content.distance(from: headEnd, to: tailStart)
        let marker = "\n\u{2026} \(left.formatted(.number.grouping(.automatic).locale(Locale(identifier: "en_US")))) "
            + "characters left out \u{2026}\n"
        var opening = ""
        if let fence = ToolResultBudget.openFence(in: content[..<tailStart]) {
            // Search result lists label each record inside the fence. A
            // single page instead has its source on the line before it.
            let body = content[fence.offset..<tailStart]
            if let label = body.split(whereSeparator: \.isNewline).last(where: {
                $0.prefixMatch(of: #/\[[0-9]+\] /#) != nil
            }) {
                opening = fence.start + "\n" + label.prefix(200) + "\n"
            } else {
                let preceding = content[..<fence.offset].dropLast().suffix(100)
                let line = preceding.split(whereSeparator: \.isNewline).last ?? ""
                if line.contains(/\[[0-9]+\]/) { opening = String(line) + "\n" }
                opening += fence.start + "\n"
            }
        }
        return String(head) + closing + marker + opening + String(content[tailStart...])
    }

    static func characters(_ turns: [ChatTurn]) -> Int {
        turns.reduce(0) { $0 + ToolResultBudget.size(of: $1) }
    }
}
