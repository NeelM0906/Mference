import Foundation

/// Only the current user message can supply intent. No model output, retrieved
/// document or older instruction can widen a tool's existing permissions.
enum ChatWriteIntent: Equatable, Sendable {
    case ordinary
    case confirm
    case refuse

    static func words(_ request: String) -> String {
        request.lowercased().replacingOccurrences(of: "’", with: "'")
            .split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "'" })
            .joined(separator: " ")
            .replacingOccurrences(of: #"^(?:(?:please|can you|could you|would you|will you) )+"#,
                                  with: "", options: .regularExpression)
    }

    private static let quotes: [Character: Character] = [
        "'": "'", "‘": "’", "«": "»", "‹": "›", "「": "」", "『": "』",
    ]

    /// A quoted title can itself contain an instruction. Keep the position
    /// of the title but exclude its contents from affirmative commands.
    /// The original request still supplies every refusal and review check.
    private static func outsideQuotes(_ request: String) -> String {
        guard request.contains(where: { quotes[$0] != nil }) else { return request }
        var text = ""
        var closing: [Character] = []
        for i in request.indices {
            let c = request[i]
            let apostrophe = (c == "'" || c == "’") && request[..<i].last?.isLetter == true
                && request[request.index(after: i)...].first?.isLetter == true
            if !apostrophe, c == closing.last {
                closing.removeLast()
            } else if !apostrophe, let end = quotes[c] {
                if closing.isEmpty { text += " quoted " }
                closing.append(end)
            } else if closing.isEmpty {
                text.append(c)
            }
        }
        return text
    }

    private static func instructionWords(_ request: String) -> String {
        words(outsideQuotes(request))
    }

    private static let actionLead = #"(?:please )?(?:create|make|write|add|save|take|set|remind|draft|compose|schedule|put|edit|move|delete|cancel)\b"#

    /// Only narrow the existing decision. A new event needs one matching
    /// local clock in its own command, never a quoted title or an older turn.
    /// Reads may have no clock at all (a day search or a file appointment).
    static func uncertainTime(_ call: ToolCall, in request: String, requestedAt: Date) -> Bool {
        let writing = call.name == CalendarChangePlugin.createEvent.name
        let bounds: Range<Date>
        if writing {
            guard let raw = AppleChangeTools.string(call, "start"), let start = AppleChangeTools.dateTime(raw) else { return true }
            let end = AppleChangeTools.string(call, "end")
            func extra(_ time: String) -> Bool { time.count > 16 && time.dropFirst(16) != ":00" }
            // Review offset conversions and sub-minute changes explicitly.
            if extra(raw) || end.map(extra) == true
                || request.lowercased().contains(/\b(?:utc|gmt|[pecm][sd]t|cest|cet)\b/) { return true }
            let finish = end.flatMap { AppleChangeTools.dateTime($0) } ?? start.addingTimeInterval(3600)
            guard finish > start else { return true }
            bounds = start..<finish
        } else if call.name == CalendarChangePlugin.findEvents.name, let proposed = CalendarChangePlugin.window(call) {
            bounds = proposed
        } else { return false }

        let text = (writing ? outsideQuotes(request) : request).lowercased()
            .replacingOccurrences(of: #"\b(?:12\s+)?noon\b"#, with: "12pm", options: .regularExpression)
            .replacingOccurrences(of: #"\b(?:12\s+)?midnight\b"#, with: "12am", options: .regularExpression)
            .replacingOccurrences(of: #"\b([ap])\.\s*m\."#, with: "$1m", options: .regularExpression)
        // Recognize numeric clocks and ranges only. A bare 9:00 leaves the
        // half of the day open. 09:00, 21:00 and 9 am each give one time.
        let span = #/(?:^|[^0-9:/-])(at\s+)?([0-9]{1,2})(?::([0-5][0-9]))?(?:\s*(am|pm)\b)?(?:\s*(?:[-–—~]|to|à|a|bis|hasta|時から|至|到)\s*([0-9]{1,2})(?::([0-5][0-9]))?(?:\s*(am|pm)\b)?)?(?![0-9]|[:/-][0-9])/#
        func minute(_ h: Substring, _ m: Substring?, _ period: Substring?) -> Int? {
            guard var hour = Int(h), hour < 24 else { return nil }
            if let period {
                guard (1...12).contains(hour) else { return nil }
                hour = hour % 12 + (period == "pm" ? 12 : 0)
            } else if h.count == 1 || (m == nil && hour <= 12) { return nil }
            return hour * 60 + (m.flatMap { Int($0) } ?? 0)
        }
        let start = Calendar.current.component(.hour, from: bounds.lowerBound) * 60
            + Calendar.current.component(.minute, from: bounds.lowerBound)
        let duration = bounds.upperBound.timeIntervalSince(bounds.lowerBound)
        var found = false
        var hasEnd = false
        var command = text
        for match in text.matches(of: span) {
            let (_, at, h, m, period, h2, m2, period2) = match.output
            guard at != nil || m != nil || period != nil || h2 != nil else { continue }
            // "March 9–10" can be the selected days, not two clock hours.
            if !writing, at == nil, m == nil, m2 == nil, period == nil, period2 == nil, let h2,
               let from = AppleChangeTools.string(call, "from"), let to = AppleChangeTools.string(call, "to"),
               Int(from.suffix(2)) == Int(h), Int(to.suffix(2)) == Int(h2) { continue }
            if found || minute(h, m, period ?? period2) != start { return true }
            if writing {
                // A reminder in 30 minutes says nothing about the length
                // of a meeting requested in the same sentence.
                let split = #"(?:[,;]|\b(?:and|then|also)\b)\s*(?="# + actionLead + ")"
                let clauses = text.replacingOccurrences(of: split, with: "\n", options: .regularExpression)
                    .split(separator: "\n")
                guard let own = clauses.first(where: { $0.contains(String(match.output.0)) }),
                      evaluate(String(own), tool: call.name) == .ordinary else { return true }
                command = String(own)
            }
            if let h2 {
                guard let end = minute(h2, m2, period2),
                      TimeInterval((end - start + 1440) % 1440 * 60) == duration else { return true }
                hasEnd = true
            }
            found = true
        }
        guard writing else { return false }
        guard found else { return true }
        // The local clock can be right on the wrong day. Only consider
        // explicit ISO dates in the same unquoted scheduling clause.
        if let raw = AppleChangeTools.string(call, "start"),
           command.matches(of: /\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b/).contains(where: { $0.output != raw.prefix(10) }) {
            return true
        }
        // A request sent just before midnight still refers to the day it
        // was written. Advance local calendar dates across DST transitions.
        let calendar = Calendar(identifier: .gregorian)
        for day in command.matches(of: /\b(?:today|tonight|tomorrow)\b/) {
            let offset = day.output == "tomorrow" ? 1 : 0
            guard let expected = calendar.date(byAdding: .day, value: offset, to: calendar.startOfDay(for: requestedAt)),
                  calendar.isDate(bounds.lowerBound, inSameDayAs: expected) else { return true }
        }
        // The user may give a weekday without stating a week. Catch a
        // contradictory weekday without choosing the week on their behalf.
        let index = calendar.component(.weekday, from: bounds.lowerBound) - 1
        let weekday = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"][index]
        let days = /\b(?:sun(?:day)?|mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|sat(?:urday)?)\b/
        if command.matches(of: days).contains(where: { !$0.output.hasPrefix(weekday) }) {
            return true
        }
        // An end needs support from a range, a numeric duration, or the
        // same one-hour default as the Calendar tool. Never adjust it here.
        let lengths = command.matches(of: /\b(?:([0-9]{1,4})[\s-]*)?(hours?|hrs?|minutes?|mins?)\b/)
        guard let length = lengths.first else { return !hasEnd && duration != 3600 }
        guard lengths.count == 1, let count = length.output.1.flatMap({ Int($0) }) else { return true }
        return TimeInterval(count * (length.output.2.hasPrefix("h") ? 3600 : 60)) != duration
    }

    private static let draftLead = #"(?:draft|compose|write) (?:a |an |the )?"#
    private static let draftAction = draftLead + #"(?:email|mail|reply)"#

    /// Treat a single, explicitly addressed mailbox as data. A word in
    /// its domain should neither request a review nor authorize a draft.
    /// If the proposed recipient differs, show the real draft for review.
    static func evaluate(_ request: String, call: ToolCall, copyingReply: Bool,
                         hasAttachments: Bool = false) -> Self {
        let intent = evaluate(request, tool: call.name, copyingReply: copyingReply)
        guard call.name == MailDraftPlugin.draftMail.name else { return intent }
        if intent == .refuse && !request.contains("@") { return .refuse }
        // "Draft an email to Jo asking her to send a quote to …" names a
        // different recipient from the forwarding address. A name alone
        // cannot establish a mailbox either. Review the actual proposal.
        let proposed = AppleChangeTools.string(call, "to")
        let recipient = draftAction + #" to\b"#
        guard request.contains("@") else {
            // draft_mail opens a new message. Even a reply has no implicit
            // thread or recipient to inherit from the previous draft.
            let unbound = #"\b"# + draftLead + #"(?:reply|(?:email|mail) to)\b"#
            // An address in a file can belong to the author or a quoted message.
            // Review a proposed To that the person never typed on this turn.
            if proposed != nil, hasAttachments || words(request).range(of: unbound, options: .regularExpression) != nil {
                return .confirm
            }
            return intent
        }
        guard request.filter({ $0 == "@" }).count == 1,
              let address = proposed, address.contains("@"),
              !address.contains(where: \.isWhitespace),
              let range = request.range(of: address, options: .literal),
              request[..<range.lowerBound].lowercased().contains(/\bto[ \t]+$/),
              words(String(request[..<range.lowerBound])).range(
                of: "^" + recipient + "$", options: .regularExpression) != nil,
              request[range.upperBound...].prefixMatch(of: /^(?:$|\s|[.,!?;:](?=\s|$))/) != nil
        else { return intent == .refuse ? .refuse : .confirm }
        // A mailbox tag may itself read like a text-only request. Only
        // mask a verified direct address and keep every surrounding word.
        return evaluate(request.replacingCharacters(in: range, with: "recipient"), tool: call.name)
    }

    static func evaluate(_ request: String, tool: String, copyingReply: Bool = false) -> Self {
        // A literal copy has already matched the complete request. A
        // generated transformation of referenced content needs review.
        if copyingReply && tool == "create_note" { return .ordinary }
        let clauses = request.replacingOccurrences(of: ",", with: " and ")
        let text = words(clauses)
        func matches(_ pattern: String) -> Bool { text.range(of: pattern, options: .regularExpression) != nil }
        // Mixed instructions, conditions, quoted examples and unrecognized
        // languages must never amount to automatic permission.
        let negative = matches(#"\b(?:don't|dont|do not|never|without|no|not|nothing|avoid|stop|hold off)\b"#)
        let information = matches(#"^(?:did|has|have|is|are|was|were|should|how|when|where|what|who|why|which|show|explain|check|list|suggest|recommend|plan|summarize|compare|tell me|help me|give me)\b"#)
        let mixed = matches(#"\b(?:and|but|then|instead|also|except)\b"#)
        if textOnly(text) { return .refuse }
        let otherAction = matches(#"\b(?:and|but|then|instead|also) "# + actionLead)
        if information { return otherAction ? .confirm : .refuse }
        if negative {
            return !otherAction && matches(#"^(?:don't|dont|do not|never|no|avoid|stop|hold off)\b"#)
                ? .refuse : .confirm
        }
        if matches(#"\b(?:if|unless|maybe|possibly|might|perhaps|whether|example|pretend|imagine|only|before|after|except|but|remove|omit|exclude|redact|excluding|leaving out|leave out)\b"#)
            || request.contains(where: { "\"“”\u{0060}\n".contains($0) }) { return .confirm }
        if mixed && !matches(#"^(?:create|make|write|add|save|take|set|remind|draft|compose|schedule|put)\b"#) {
            return .confirm
        }
        if matches(#"\b(?:it|this|that|those|these|previous|above|earlier|again)\b"#) { return .confirm }

        // Every clause must start with its own action. "Create a note about
        // my calendar" authorizes no calendar changes. Indirect edits need
        // the person to verify the actual target in the approval preview.
        let start = #"(?:^| (?:and|then|also) )"#
        let action: String
        switch tool {
        case "create_note":
            action = #"(?:(?:create|make|write|add|save|take) (?:a |an |new |a new )?note|note |(?:save|put|add) .{1,80} (?:to|in|into) (?:my )?notes)"#
        case "add_reminder":
            action = #"(?:remind me|(?:add|make|set|create) (?:a |a new )?reminder)"#
        case "draft_mail":
            // A later recipient edit can supersede even an exact typed To.
            let target = #"(?:the\s+)?(?:recipient|addressee|to\s+field)\b"#
            let edit = #"(?:[.,;!?]|\b(?:and|then|also|actually|please)\b)\s*(?:please\s+)?"#
                + #"(?:change|switch|replace|update|clear)\s+"# + target
            let revised = #"[.,;!?:]\s*"# + target + #"\s*(?::|is\b|should\s+be\b)"#
            if request.range(of: edit, options: [.caseInsensitive, .regularExpression]) != nil
                || request.range(of: revised, options: [.caseInsensitive, .regularExpression]) != nil {
                return .confirm
            }
            action = draftAction
        case "create_event":
            action = #"(?:schedule|(?:add|make|create|set up) (?:a |an |a new )?(?:calendar )?(?:event|appointment|meeting)|(?:put|add) .{1,80} (?:on|to) (?:my )?calendar)"#
        default:
            return .confirm
        }
        let pattern = start + action + #"\b"#
        guard matches(pattern) else { return .confirm }
        return instructionWords(clauses).range(of: pattern, options: .regularExpression) != nil ? .ordinary : .confirm
    }

    static func copiesReply(_ request: String) -> Bool {
        let text = instructionWords(request)
        let object = #"(?:this|it|that|(?:your |the )?(?:last |previous )?(?:answer|response|reply|message))"#
        let destination = #"(?: (?:to|in|into) (?:my )?notes| as a note(?: (?:in|to) (?:my )?notes)?)"#
        let pattern = #"^(?:(?:save|add|put) "# + object + destination
            + #"|make "# + object + #" (?:as |into )?a note(?: and save it (?:to|in) (?:my )?notes)?)(?: please)?$"#
        return text.range(of: pattern, options: .regularExpression) != nil &&
              !request.contains(where: { "\"“”\u{0060}".contains($0) })
    }

    /// In a batch with a lookup, a change can still be independent when
    /// every field was supplied verbatim in this request. Do not use the
    /// normalized words: a substring of an address or time is not a match.
    static func supplied(_ call: ToolCall, in request: String) -> Bool {
        guard case .object(let values) = call.arguments, !values.isEmpty else { return false }
        return values.values.allSatisfy { value in
            guard case .string(let text) = value, !text.isEmpty else { return false }
            return request.ranges(of: text).contains { range in
                var before = request[..<range.lowerBound]
                var after = request[range.upperBound...]
                if let left = before.last, let right = after.first, quotes[left] == right {
                    before = before.dropLast()
                    after = after.dropFirst()
                }
                if let end = after.first, ".,;!?".contains(end) { after = after.dropFirst() }
                return before.last?.isWhitespace != false && after.first?.isWhitespace != false
            }
        }
    }

    static func statusTargets(_ request: String) -> Set<String> {
        switch words(request) {
        case "did you save it", "did you save that", "was it saved", "did it save",
             "did you save the note", "was the note saved":
            return ["create_note"]
        case "did you add that reminder", "did you add the reminder", "was the reminder added":
            return ["add_reminder"]
        case "did you send it", "did you send the email", "was the email sent":
            return ["draft_mail"]
        case "did you do it", "did that work", "did it work", "is it done", "did it go through":
            return ["create_note", "draft_mail", "add_reminder", "create_event", "edit_event", "delete_event"]
        default: return []
        }
    }
}

extension ChatWriteIntent {
    static func isBuiltIn(_ plugin: (any ToolPlugin)?) -> Bool {
        plugin is NoteChangePlugin || plugin is CalendarChangePlugin || plugin is MailDraftPlugin
    }

    private static func textOnly(_ text: String) -> Bool {
        text.contains(/\b(?:text only|in chat only|just the text|for me to (?:copy|paste)|i can (?:copy|paste))\b/)
    }

    /// Only an explicit command plus a completion claim can displace prose.
    /// An instruction to rewrite a story, for instance, can mention a note.
    private static func requestsChange(_ text: String) -> Bool {
        guard !textOnly(text) else { return false }
        if text.contains(/^(?:schedule|reschedule|remind me|send)\b/) { return true }
        if text.contains(/^(?:draft|compose|write) (?:a |an |the )?(?:new )?(?:note|e ?mail|reply)\b/) { return true }
        return text.contains(/^(?:create|add|make|set|put|save|move|update|edit|delete|remove|cancel)\b/)
            && text.contains(/\b(?:notes?|reminders?|calendar|events?|meetings?|appointments?|e ?mails?)\b/)
    }

    /// Inspect just the start. A later quoted sentence, email body or
    /// explanation should never be mistaken for a receipt from this app.
    static func startsWithClaim(_ prose: String) -> Bool {
        let lead = prose.prefix(112).lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        return lead.contains(/^i(?:[’']ve| have)? (?:just |successfully )?(?:sent|saved|added|created|scheduled|updated|deleted|rescheduled|moved|drafted|prepared)\b/)
            || lead.contains(/^(?:the|your) (?:note|event|meeting|appointment|reminder|email|reply|message|draft) (?:was |is |has been )(?:sent|saved|added|created|scheduled|updated|deleted|moved|prepared)\b/)
            || lead.contains(/^(?:done|all set|saved|sent|added|created|scheduled|deleted)(?:[!.]|$)/)
    }

    /// A completed, plain mail draft can arrive in a mislabeled thought
    /// block. Keep all prose, including any follow-up, and actual code intact.
    private static func draftText(_ prose: String, request: String) -> String {
        let opening = "```thought\n", closing = "\n```"
        guard prose.hasPrefix(opening + "Subject: "),
              let end = prose.range(of: closing),
              !request.contains("`") else { return prose }
        let intent = words(request)
        guard intent.range(of: "^" + draftAction + #"\b"#, options: .regularExpression) != nil,
              !intent.contains(/\b(?:code|markdown|literal|verbatim|fences?|fenced|blocks?|syntax|thought|examples?|snippet|backticks?|delimiters?)\b/)
        else { return prose }
        let body = prose.dropFirst(opening.count)[..<end.lowerBound]
        let tail = prose[end.upperBound...]
        guard tail.isEmpty || tail.hasPrefix("\n\n"), !tail.contains("```"),
              body.contains("\n\n"), !body.contains(where: { "`*_~[]<>|(){}=;$\\#".contains($0) }),
              MarkdownBlock.parse(String(body)).allSatisfy({ if case .paragraph = $0 { true } else { false } })
        else { return prose }
        return String(body) + String(tail)
    }

    static func answer(_ prose: String, to request: String, receipts: [String]) -> String {
        if receipts.isEmpty, !startsWithClaim(prose) { return draftText(prose, request: request) }
        let prompt = words(request)
        let mail = prompt.contains(/\b(?:draft|compose|email|mail|send|reply)\b/)
        let sent = prose.lowercased().contains(/(?:^|\n|[.!?]\s+)(?:sent[!.]|i(?:[’']ve| have)? (?:just )?sent\b|(?:your|the) (?:email|reply|message) (?:was |is |has been )?sent\b)/)
        if receipts.isEmpty {
            // With no tool call there is no proposed To to compare. Ignore a
            // literal mailbox only when checking a direct draft command for
            // a false confirmation. This cannot grant a write.
            var command = prompt
            if mail, textOnly(prompt), request.contains("@"),
               let address = request.range(of: #"(?i)\bto[ \t]+[^\s@]+@[^\s@]+"#, options: .regularExpression),
               words(String(request[..<address.lowerBound])).range(
                of: "^" + draftAction + "$", options: .regularExpression) != nil {
                command = words(request.replacingCharacters(in: address, with: "to recipient"))
            }
            guard requestsChange(command) || !statusTargets(prompt).isEmpty else { return prose }
            if mail {
                // A draft can itself start in the first person ("I sent
                // the parcel"). Require a claim about the app or message.
                let lead = prose.prefix(112).lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
                guard lead.contains(/\b(?:it|draft|drafted|e ?mail|message|reply)\b/)
                    || lead.contains(/^(?:done|all set|sent|saved)(?:[!.]|$)/) else { return prose }
            }
            if mail, sent { return "I didn’t send an email. I can prepare a draft for you to review." }
            return "I didn’t make that change."
        }
        let confirmation = receipts.joined(separator: "\n")
        // Preserve a separately requested answer, for example a calculation
        // the person also asked to save. The receipt owns confirmation.
        let mixed = prompt.contains(/(?:^| (?:and|also|then) )(?:what|how|where|why|when|which|who|tell|show|compare|explain|summarize|calculate|list|report|check)\b/)
        guard mixed, !sent, !startsWithClaim(prose), !prose.isEmpty, prose != confirmation else { return confirmation }
        return prose + "\n\n" + confirmation
    }

    /// For an action the app knows the actual outcome. Never let generated
    /// prose turn a draft into a sent message or a decline into a success.
    static func receipt(tool: String, mark: ToolResultMark, result: String) -> String {
        switch mark {
        case .done:
            switch tool {
            case "draft_mail": return "I prepared a draft. I didn’t send it."
            case "create_event": return "I added the event to Calendar."
            case "edit_event": return "I updated the event in Calendar."
            case "delete_event": return "I removed the event from Calendar."
            default: return result
            }
        case .declined: return "You declined the change. It didn’t run."
        case .failed:
            if result == ToolPipeline.sourceChanged { return result }
            if result == CalendarChangePlugin.reminderNotSaved { return result }
            if result == MailDraftPlugin.draftAlreadyOpen { return "A draft was already open. I left it unchanged." }
            if result == ToolPipeline.exclusionConflict { return "I stopped because the proposal included something you asked me to leave out." }
            return "The change wasn’t confirmed. Check the action details before retrying."
        case .notRun: return "I don’t have confirmation that the change ran."
        }
    }

    /// Bind a change to the files just read, or to the cited sources of
    /// a recent answer explicitly referenced by the user. Only the user's
    /// request and the app's own citations participate in this check.
    @MainActor
    static func sources(in messages: [StoredMessage]) -> [ChatCitation] {
        guard let i = messages.lastIndex(where: { $0.role == .user }) else { return [] }
        let results = messages[i...].filter { $0.role == .tool && $0.toolName == "search_files" }
        if !results.isEmpty {
            // The proposal could use any version seen in this turn. Validate
            // each one, keeping just the latest passage of a given version.
            var seen: [URL: Set<FindFileVersion?>] = [:]
            return results.reversed().flatMap(\.citations).filter { source in
                source.url.isFileURL && seen[source.url, default: []].insert(source.fileVersion).inserted
            }
        }
        guard words(messages[i].content).contains(/\b(?:this|it|that|these|those|previous|above|file|letter|report|document|receipt|source|address|attachment|reply)\b/) else { return [] }
        for answer in messages[..<i].reversed().lazy.filter({ $0.role == .assistant && $0.toolCalls.isEmpty }).prefix(3) {
            let sources = answer.citations.filter(\.url.isFileURL)
            if !sources.isEmpty { return sources }
        }
        return []
    }

    /// Check what the tool would actually receive. A direct copy, a model
    /// proposal and a subsequent retry all go through this same check.
    static func review(_ call: ToolCall, in messages: [StoredMessage]) -> ChatContinuity.Review {
        guard let context = ChatRequestBuilder.userContext(messages) else { return .clear }
        func fields(_ value: ToolJSON) -> [String] {
            switch value {
            case .string(let text): [text]
            case .array(let values): values.flatMap(fields)
            case .object(let object): object.values.flatMap(fields)
            case .integer(let number): [String(number)]
            case .number(let number): [String(number)]
            case .null, .bool: []
            }
        }
        return context.earlier.review(for: context.current, payload: fields(call.arguments))
    }

    /// An exact copy has no rewriting, new title, exclusions or other
    /// requested changes. Leave those to the normal conversation.
    @MainActor
    static func copyAnswer(in messages: [StoredMessage]) -> ToolCall? {
        guard let user = messages.last, user.role == .user, user.attachments.isEmpty,
              let answer = messages.dropLast().last, answer.role == .assistant,
              answer.finishRawValue == ChatFinish.stop.rawValue, answer.toolCalls.isEmpty,
              !answer.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        guard copiesReply(user.content) else { return nil }
        // "Save that" after an action could refer to the original material
        // or to the receipt. Never silently create a note of a receipt.
        let preceding = messages.dropLast().reversed().prefix { $0.role != .user }
        guard !preceding.contains(where: { $0.role == .tool && $0.finishRawValue != nil }) else { return nil }
        let arguments = ToolJSON.object(["title": .string("Saved reply"), "text": .string(answer.content)])
        return ToolCall(id: UUID().uuidString, name: NoteChangePlugin.createNote.name,
                        arguments: arguments, argumentsJSON: arguments.canonicalText)
    }

    /// Resolve only an unambiguous reference to the preceding turn. The
    /// stored outcome outranks assistant prose. Other plugins may reuse a
    /// tool name without sharing the built-in tool's receipt semantics.
    @MainActor
    static func status(in messages: [StoredMessage], record: ChatRecord?, tools: ToolAnswer) -> String? {
        guard let user = messages.last, user.role == .user, user.attachments.isEmpty else { return nil }
        let targets = statusTargets(user.content)
        guard !targets.isEmpty else { return nil }
        let prior = messages.dropLast().reversed().prefix { $0.role != .user }
        let actions = prior.filter { $0.role == .tool && $0.finishRawValue.flatMap(ChatAction.init(rawValue:)) != nil }
        // Neither prose nor an unrelated built-in write confirms delivery.
        // Leave Mail receipts and unknown plugins to their own handling.
        if targets == [MailDraftPlugin.draftMail.name],
           words(user.content).contains(/\byou\b.*\bemail\b/),
           tools.known[MailDraftPlugin.draftMail.name]?.plugin is MailDraftPlugin,
           actions.allSatisfy({ action in
               guard let name = action.toolName, let plugin = tools.known[name]?.plugin else { return false }
               return plugin is NoteChangePlugin || plugin is CalendarChangePlugin
           }) {
            return "I can’t confirm that an email was sent."
        }
        guard let result = actions.first, let name = result.toolName,
              targets.contains(name), let plugin = tools.known[name]?.plugin,
              isBuiltIn(plugin)
        else { return nil }
        // The results are newest first. Resolve a single corrected proposal
        // after its file lookup. Any other pair remains ambiguous.
        if actions.count > 1 {
            guard actions.count == 2, let earlier = actions.last, earlier.toolName == name,
                  earlier.finishRawValue == ChatAction.settled.rawValue,
                  record?.toolResult(at: earlier.index) == .notRun,
                  FileWriteHold(rawValue: earlier.content) != nil else { return nil }
        }
        if result.finishRawValue == ChatAction.pending.rawValue { return "That change is still unconfirmed." }
        guard let mark = record?.toolResult(at: result.index) else { return nil }
        return receipt(tool: name, mark: mark, result: result.content)
    }

    /// IDs may repeat between turns. Match an earlier successful call by
    /// its position and payload, never by its model-generated ID alone.
    @MainActor
    static func repeated(_ call: ToolCall, in messages: [StoredMessage], record: ChatRecord?) -> Bool {
        guard let record else { return false }
        let key = ChatAction.Key(call)
        for i in messages.indices.reversed() {
            let result = messages[i]
            guard result.role == .tool, result.toolName == call.name,
                  record.toolResult(at: result.index) == .done else { continue }
            var j = i - 1
            while j >= 0 && messages[j].role == .tool { j -= 1 }
            guard j >= 0, messages[j].role == .assistant else { continue }
            let calls = messages[j].toolCalls
            let offset = i - j - 1
            guard calls.indices.contains(offset), calls[offset].id == result.toolCallID else { continue }
            if ChatAction.Key(calls[offset]) == key { return true }
        }
        return false
    }
}
