import Foundation

/// Omit the Mac action schemas only for unambiguously conversational turns.
/// This never authorizes a tool. Keep the full set after any uncertain turn,
/// including across a relaunch, without consulting model output or documents.
enum ChatActionContext {
    static func isPlainText(_ request: String) -> Bool {
        guard !request.isEmpty, request.utf8.count <= 2_048 else { return false }
        if request.contains(where: \.isNumber), request.contains(where: { "+-*/×÷^%".contains($0) }),
           request.allSatisfy({ $0.isNumber || $0.isWhitespace || "+-*/×÷^%=.,()?".contains($0) }) {
            return true
        }
        // Unknown phrasing and other languages keep the usual tools.
        guard !request.contains(where: { $0.isLetter && !$0.isASCII }) else { return false }
        let text = ChatWriteIntent.words(request)
        switch text {
        case "hi", "hello", "hey", "hi there", "hello there", "thanks", "thank you",
             "good morning", "good evening", "good afternoon":
            return true
        default: break
        }
        let writing = text.contains(/^(?:explain|describe|define|rewrite|rephrase|translate|proofread|summarize|calculate)\b/)
        let question = text.contains(/^(?:what (?:is|are|does|day)|how (?:do|does|many|much)|why (?:is|are|do|does))\b/)
        let composition = text.contains(/^(?:draft|write) (?:a |an |the )?(?:text|paragraph|story|poem|essay)\b/)
        guard writing || question || composition else { return false }
        // Mixed requests and personal scheduling questions may need data
        // even when they start as an ordinary explanation or a rewrite.
        if question && text.contains(/\b(?:i|me|we|look like|is on|are on|happening)\b/)
            || text.contains(/\b(?:my|mine|our|calendar|events?|meetings?|appointments?|schedule|plans?|bookings?)\b/)
            || text.contains(/\b(?:available|availability|busy|free|conflicts?|clash|today|tomorrow|tonight|next|upcoming|coming up|agenda)\b/)
            || text.contains(/\b(?:remind|reminders?|notes?|e ?mails?|inbox|reply|send|save|add|put|create|edit|move|delete|cancel|reschedule|invite)\b/) {
            return false
        }
        return true
    }
}
