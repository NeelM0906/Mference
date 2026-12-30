import Foundation

/// Catches an answer that says senders were asked to stop when nobody was. A
/// model can write that instead of calling the tool, and the person would wait
/// for mail to end that nobody was asked to end.
enum UnsubscribeClaim {
    /// Told to the model, once per answer; the false answer is dropped.
    static let callFirstNote = "You wrote that senders were asked to stop, but `unsubscribe` was not called in this answer, "
        + "so nobody was contacted. If the person chose the senders, call `unsubscribe` with their ids now; the person "
        + "approves it on a card. Otherwise ask which ones. Never say that a request was sent before the tool's result says so."
    /// Shown in place of an answer that still says it.
    static let nobodyContacted = "I didn’t contact any sender, so nothing has changed yet. Tell me which newsletters to leave, "
        + "and I’ll ask you to approve it on a card."

    /// The same when a sender took a request earlier in the chat: that stands.
    static let nobodyElseContacted = "I didn’t contact anyone else just now. The request a sender took earlier in this chat "
        + "still stands. If you want to leave another newsletter, tell me which one."

    static func correction(results: [String]) -> String { wasTaken(results) ? nobodyElseContacted : nobodyContacted }

    /// Some sender took a request in this chat, by what the tool answered.
    private static func wasTaken(_ results: [String]) -> Bool {
        results.contains { $0.contains(" took the request to stop.") && !$0.hasPrefix("0 of ") }
    }

    /// Whether `answer` reports a request to a sender as made: one sentence
    /// speaks of it as done, and does not deny, ask, plan or explain it.
    static func isMade(in answer: String) -> Bool {
        let text = answer.lowercased().replacing("’", with: "'").replacing(/[*_`]/, with: "")
        return text.matches(of: /[^.!?\n]+[.!?\n]?/).contains { match in
            let sentence = match.output
            guard !sentence.hasSuffix("?"),
                  sentence.contains(/\b(?:unsubscri\w+|requests?|opted (?:you )?out|(?:senders?|newsletters?|mailing lists?))\b/),
                  !sentence.contains(/\b(?:not|no|none|nobody|never|cannot|without|unable|would|could|will|can|if|once|when|until|unless|before|requires?|needs?|must|please)\b|n't\b/)
            else { return false }
            return sentence.contains(/\b(?:success\w*|submitted|sent|processed|completed?|confirmed|accepted|acknowledged|took|contacted|went through|gone through|worked|done|opted (?:you )?out)\b/)
                || sentence.contains(/\b(?:have|has|been|are|were|was|now|i|we|'ve|'re)\b.* ?\bunsubscribed\b/)
                || sentence.contains(/^\W*unsubscribed\b/)
        }
    }

    /// "Did it work?", and an answer that says so without naming anything.
    static func isConfirmed(_ request: String, by answer: String) -> Bool {
        request.lowercased().contains(/^\W*(?:did (?:it|that|you)|is (?:it|that)|was (?:it|that)|has (?:it|that)|have you|am i)\b/)
            && answer.lowercased().contains(/^\W*(?:yes|yep|done|it (?:worked|went through|did|is done|was successful)|all (?:done|set))\b/)
    }

    /// Whether the answer to `request` may speak of an earlier one: some
    /// sender was asked in this chat, and the person asks about it.
    static func mayBeAboutEarlier(_ request: String, results: [String]) -> Bool {
        guard wasTaken(results) else { return false }
        return request.contains("?") || !request.lowercased().contains(/\b(?:unsubscribe|leave|stop|yes|all|also|ok|okay|do it|go ahead)\b/)
    }
}
