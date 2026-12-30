import Foundation

/// A reasoning model can end a turn before it writes a word of the answer:
/// it spends the whole token cap thinking (finish `length`), or it ends the
/// turn right after its thinking (finish `stop`). The chat then asks once
/// more, with thinking off (or reduced to `low` for Muse, which always
/// thinks), giving the model the end of what it thought as notes, so the
/// person still gets an answer. The round's tools stay offered: the system
/// turn still describes them, and a call to a tool that is not offered fails
/// in the engine, so a search the thinking was heading for runs as an
/// ordinary tool round.
public enum ChatThinkingCutoff {
    /// The most characters of cut-off thinking carried into the answer
    /// request (about 1,500 tokens): the end, where the thinking got to.
    public static let notesLimit = 6_000

    /// The generation ended, at the cap or on its own, with no answer text
    /// and no tool calls.
    static func endedWithoutAnswer(_ summary: GenerationSummary) -> Bool {
        summary.finish != .toolCalls
            && summary.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && summary.toolCalls.isEmpty
    }

    /// Options for the answer request: thinking off (mapped to `low` for Muse
    /// by `EngineService`); the same tools and explicit cap.
    static func answerOptions(after options: GenerationOptions) -> GenerationOptions {
        var answer = options
        answer.thinking = false
        answer.allowsReasoningHeadroom = false
        return answer
    }

    /// `turns` with the notes in a user turn at the end, for this one
    /// request (never stored): added to the person's question when that is
    /// the last turn, else a user turn of their own, so a tool result
    /// reaches the model as the tool returned it. The system turn and the
    /// tools are left as they are, so the prompt prefix the first request
    /// cached still matches up to the last turn.
    static func answerTurns(_ turns: [ChatTurn], thinking: String, for model: AppModel? = nil) -> [ChatTurn] {
        var turns = turns
        let note = note(thinking: thinking, for: model)
        if let index = turns.indices.last, turns[index].role == .user {
            let content = turns[index].content ?? ""
            turns[index].content = content.isEmpty ? note : content + "\n\n" + note
        } else {
            turns.append(ChatTurn(role: .user, content: note))
        }
        return turns
    }

    static func note(thinking: String, for model: AppModel? = nil) -> String {
        let trimmed = thinking.trimmingCharacters(in: .whitespacesAndNewlines)
        let isMuse = model == .museGlimmer30B
        guard !trimmed.isEmpty else {
            return isMuse
                ? "(Your earlier try at this ended without an answer. Keep your reasoning brief and write the answer directly now.)"
                : "(Your earlier try at this ended without an answer. Write the answer now, without thinking.)"
        }
        let notes = trimmed.count > notesLimit ? "…" + String(trimmed.suffix(notesLimit)) : trimmed
        let closing = isMuse
            ? "Keep your reasoning brief and write the answer directly from these notes now.)"
            : "Write the answer now from these notes, without thinking further.)"
        return """
        (Your thinking about this ended before you wrote an answer. \
        The end of your notes so far:
        <notes>
        \(ToolEvidenceText.escapingControls(notes))
        </notes>
        \(closing)
        """
    }
}
