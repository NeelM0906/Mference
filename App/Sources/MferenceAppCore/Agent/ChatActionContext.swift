import Foundation

/// Omit the Mac action schemas only for unambiguously conversational turns.
/// This never authorizes a tool. Keep the full set after any uncertain turn,
/// including across a relaunch, without consulting model output or documents.
enum ChatActionContext {
    static func isPlainText(_ request: String) -> Bool {
        if let sourceOnly = markedSourceRequest(request) { return sourceOnly }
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
        if question && text.contains(/\b(?:i|me|we|look like|is on|are on|happening)\b/) { return false }
        return !mayNeedActions(text)
    }

    private static func mayNeedActions(_ text: String) -> Bool {
        text.contains(/\b(?:my|mine|our|calendar|events?|meetings?|appointments?|schedule|plans?|bookings?)\b/)
            || text.contains(/\b(?:available|availability|busy|free|conflicts?|clash|today|tomorrow|tonight|next|upcoming|coming up|agenda)\b/)
            || text.contains(/\b(?:remind|reminders?|notes?|e ?mails?|inbox|mail|newsletters?|subscriptions?|receipts?|charges?|breaches?|leaks?|unsubscribe|unpay|skills?|reply|send|save|add|put|create|edit|move|delete|cancel|reschedule|invite)\b/)
    }

    /// A pasted conversation can mention every Mac action. Only ignore those
    /// mentions when the instruction asks for text and the rest is visibly
    /// attributed or quoted. An extra paragraph may be another instruction.
    private static func markedSourceRequest(_ request: String) -> Bool? {
        guard let end = request.firstIndex(where: \.isNewline), request[..<end].utf8.count <= 2_048 else { return nil }
        let instruction = ChatWriteIntent.words(String(request[..<end]))
        guard instruction.contains(/^(?:summari[sz]e|extract|list|turn|outline|identify|résumez?|dressez?|listez?|extrais|extrayez)\b/),
              instruction.contains(/\b(?:transcripts?|notes|minutes|tasks?|source|échanges|tâches|transcription)\b/)
        else { return nil }
        let intent = instruction.replacingOccurrences(
            of: #"\b(?:meeting (?:notes|minutes|tasks|transcript)|notes)\b"#, with: "source", options: .regularExpression)
        let command = #"(?:check|draft|compose|book|make|set|write|store|post|mail|notify|schedule|remind|send|save|add|put|create|edit|move|delete|cancel|reschedule|invite|ajoutez?|envoyez?|envoie|créez?|enregistrez?|planifiez?|modifiez?|supprimez?)\b"#
        func needsTools(_ words: String) -> Bool {
            mayNeedActions(words) || words.contains(/\b(?:rappels?|calendrier|courriels?|mon|mes)\b/)
                || words.range(of: #"\b"# + command, options: .regularExpression) != nil
        }
        guard !needsTools(intent) else { return false }

        var speakers = 0
        var quoted = false
        var fence: String?
        for (index, part) in request[end...].split(whereSeparator: \.isNewline).enumerated() {
            let line = part.trimmingCharacters(in: .whitespaces)
            if line.isEmpty { continue }
            if let closing = fence {
                if line == closing { fence = nil }
                continue
            }
            if line.hasPrefix("```") || line.hasPrefix("~~~") {
                fence = String(line.prefix(3))
                quoted = true
            } else if line.hasPrefix(">") {
                quoted = true
            } else if let speaker = line.range(
                of: #"^[\p{Lu}\p{Lo}][\p{L}\h.'’–-]{0,40}[:：]\h*(?=[^/\s])"#, options: .regularExpression) {
                // “Also: add a reminder” looks like dialogue. A direct
                // command after a label is ambiguous, even with a name.
                let speech = ChatWriteIntent.words(String(line[speaker.upperBound...].prefix(128)))
                if speech.range(of: "^" + command, options: .regularExpression) != nil { return false }
                speakers += 1
            } else if index == 0, line.utf8.count <= 512, !line.contains("?") {
                // A meeting title or dateline may precede the speakers.
                let heading = ChatWriteIntent.words(line)
                guard heading.contains(/\bmeeting\b/),
                      !needsTools(heading.replacingOccurrences(of: "meeting", with: "")) else { return false }
            } else {
                return false
            }
        }
        return fence == nil && (quoted || speakers >= 2)
    }
}
