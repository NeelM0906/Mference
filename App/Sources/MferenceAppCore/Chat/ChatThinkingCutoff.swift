import Foundation

/// A reasoning model can end a turn before it writes a word of the answer:
/// it spends the whole token cap thinking (finish `length`), or it ends the
/// turn right after its thinking (finish `stop`). The chat then asks once
/// more, with thinking off and no tools, giving the model the end of what it
/// thought as notes, so the person still gets an answer.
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

    /// Options for the answer request: thinking off, no tools, the same cap.
    static func answerOptions(after options: GenerationOptions) -> GenerationOptions {
        var answer = options
        answer.thinking = false
        answer.tools = []
        return answer
    }

    /// `turns` with the notes in a user turn at the end, for this one
    /// request (never stored): added to the person's question when that is
    /// the last turn, else a user turn of their own, so a tool result
    /// reaches the model as the tool returned it. The system turn is left as
    /// it is, so without tools the prompt prefix the first request cached
    /// still matches; when tools were offered, their template block goes
    /// with them and the prompt is read again.
    static func answerTurns(_ turns: [ChatTurn], thinking: String) -> [ChatTurn] {
        var turns = turns
        let note = note(thinking: thinking)
        if let index = turns.indices.last, turns[index].role == .user {
            let content = turns[index].content ?? ""
            turns[index].content = content.isEmpty ? note : content + "\n\n" + note
        } else {
            turns.append(ChatTurn(role: .user, content: note))
        }
        return turns
    }

    static func note(thinking: String) -> String {
        let trimmed = thinking.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return "(Your earlier try at this ended without an answer. Write the answer now, without thinking.)"
        }
        let notes = trimmed.count > notesLimit ? "…" + String(trimmed.suffix(notesLimit)) : trimmed
        return """
        (Your thinking about this ended before you wrote an answer. \
        The end of your notes so far:
        <notes>
        \(notes)
        </notes>
        Write the answer now from these notes, without thinking further.)
        """
    }
}
