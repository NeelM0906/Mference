import Foundation

/// A reasoning model can spend a turn's whole token cap thinking and stop
/// before it writes a word of the answer. The chat then asks once more,
/// with thinking off and no tools, giving the model the end of what it
/// thought as notes, so the person still gets an answer.
public enum ChatThinkingCutoff {
    /// The most characters of cut-off thinking carried into the answer
    /// request (about 1,500 tokens): the end, where the thinking got to.
    public static let notesLimit = 6_000

    /// The generation reached its cap while thinking, before any answer text.
    static func ranOut(_ summary: GenerationSummary) -> Bool {
        summary.finish == .length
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

    /// `turns` with the notes added to the last turn's text, for this one
    /// request (never stored). The system turn is left as it is, so the
    /// prompt prefix the first request cached still matches.
    static func answerTurns(_ turns: [ChatTurn], thinking: String) -> [ChatTurn] {
        var turns = turns
        guard let index = turns.indices.last else { return turns }
        let note = note(thinking: thinking)
        let content = turns[index].content ?? ""
        turns[index].content = content.isEmpty ? note : content + "\n\n" + note
        return turns
    }

    static func note(thinking: String) -> String {
        let trimmed = thinking.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return "(Your earlier try at this reached the length limit. Write the answer now, without thinking.)"
        }
        let notes = trimmed.count > notesLimit ? "…" + String(trimmed.suffix(notesLimit)) : trimmed
        return """
        (Your thinking about this reached the length limit before you wrote an answer. \
        The end of your notes so far:
        <notes>
        \(notes)
        </notes>
        Write the answer now from these notes, without thinking further.)
        """
    }
}
