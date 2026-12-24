import Foundation

/// A per-request hint. Only inspect the person's question, never instructions
/// in retrieved material. A missed signal leaves existing behavior intact.
enum SelectiveReasoning {
    @TaskLocal static var enabled = false

    /// An explicit choice always wins, even in the opt-in experiment. Keep the
    /// ordinary path lazy so it never fetches extra history.
    static func thinking(baseline: Bool?, question: @autoclosure () -> String?) -> Bool? {
        guard enabled, baseline == nil, let question = question(), needsReview(question) else { return baseline }
        return true
    }

    static func needsReview(_ question: String) -> Bool {
        let text = question.lowercased()
        // Transformation tasks often contain quoted questions or conditionals.
        if text.contains(/^\s*(?:please\s+)?(?:translate|rephrase|rewrite|proofread|format|alphabetize)\b/) {
            return false
        }
        let questionOrDecision = text.contains("?") ||
            text.contains(/\b(?:decide|determine|verify|confirm|assess|resolve|reconcile|assign|promise|commit|choose|identify|infer|tell me)\b/)
        guard questionOrDecision else { return false }
        if text.contains(/\b(?:unless|provided that|subject to|depends? on|pending|contingent|if|until|once|assuming|conditional)\b/) {
            return true
        }
        if text.contains(/\b(?:unclear|uncertain|unconfirmed|possibly|might|maybe|tentative|ambiguous|disagree\w*|conflict\w*|inconsistent|contradict\w*|definitely|for sure|certain|guaranteed|evidence|prove\w*)\b/) {
            return true
        }
        let alternatives = text.contains(/\b(?:or|versus|vs|either|both|each|respectively|and|but|whereas|instead)\b/)
        if alternatives, text.contains(/\b(?:who|whose|which|assign\w*|responsible|belongs?|owns?|match|choose|decide)\b/) {
            return true
        }
        // A status question after a supplied observation can ask about a
        // different stage. Do not infer the answer from the tense or verb.
        return text.contains(/[.!:\n]\s*(?:has|have|had|did|was|were|is|are|can|does|do|will|would|should)\b/)
    }
}
