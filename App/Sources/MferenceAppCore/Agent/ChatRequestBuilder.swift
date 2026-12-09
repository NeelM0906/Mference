import Foundation

/// Renders the turns of a request on one of the app's own models from the
/// chat's stored messages and its record (spec 3.1). The same messages and
/// record always give the same turns, and every message is rendered as it
/// was sent: earlier answers keep their tool calls, tool results and source
/// numbers, and earlier attachments keep the share they were sent with. So
/// each request extends the one before, and the engine reuses the prompt it
/// already read. Only a request that would not fit changes earlier turns:
/// the oldest tool results are shortened first, then earlier attachments,
/// and the caller logs that as a rewrite.
enum ChatRequestBuilder {
    struct Request {
        var turns: [ChatTurn]
        /// Why earlier turns were shortened to fit, if they were.
        var shortened: String?
    }

    static let toolResultsShortened = "Older tool results were shortened to fit."
    static let attachmentsShortened = "Older attachments were shortened to fit."

    /// `characters`: what the request may hold (`ToolResultBudget`).
    static func request(messages: [StoredMessage], record: ChatRecord, model: AppModel, seesImages: Bool,
                        characters budget: Int, shrink: Int = 1) -> Request {
        let history = messages.filter { $0.role != .system }
        let system = ChatTurn(role: .system, content: record.sections.map(\.text).joined(separator: "\n\n"))
        var turns = [system] + render(history, model: model, seesImages: seesImages, earlierShare: false)
        var shortened: String?
        let fitted = ToolResultBudget.fit(turns, characters: budget, shrink: shrink)
        if fitted != turns {
            turns = fitted
            shortened = toolResultsShortened
        }
        if characters(turns) > budget, history.contains(where: { $0.role == .user && $0.attachmentsJSON != nil }) {
            let smaller = ToolResultBudget.fit(
                [system] + render(history, model: model, seesImages: seesImages, earlierShare: true),
                characters: budget, shrink: shrink)
            if smaller != turns {
                turns = smaller
                shortened = attachmentsShortened
            }
        }
        // Notes go on after any shortening, so a cut never takes them.
        for (offset, message) in history.enumerated() {
            guard let notes = record.notes[message.index], !notes.isEmpty else { continue }
            let content = turns[offset + 1].content ?? ""
            turns[offset + 1].content = ([content].filter { !$0.isEmpty } + notes).joined(separator: "\n\n")
        }
        return Request(turns: turns, shortened: shortened)
    }

    /// Each message's turn as it was sent. `earlierShare`: attachments
    /// before the newest question get the smaller share.
    private static func render(_ history: [StoredMessage], model: AppModel, seesImages: Bool,
                               earlierShare: Bool) -> [ChatTurn] {
        let lastUser = history.lastIndex { $0.role == .user }
        return history.enumerated().map { offset, message in
            var turn = message.turn
            guard message.role == .user, message.attachmentsJSON != nil else { return turn }
            let budget = earlierShare && offset != lastUser ? ChatAttachment.earlierCharacterBudget(for: model)
                                                            : ChatAttachment.characterBudget(for: model)
            let attachments = message.attachments
            turn.content = ChatAttachment.modelContent(message: message.content, attachments: attachments,
                                                       budget: budget, seesImages: seesImages)
            if seesImages { turn.images = ChatAttachment.images(of: attachments) }
            return turn
        }
    }

    private static func characters(_ turns: [ChatTurn]) -> Int {
        turns.reduce(0) { $0 + ToolResultBudget.size(of: $1) }
    }
}
