import AppKit
import Foundation

/// A reply the person reviews; sent only when they click Send.
public struct MailDraft: Sendable, Hashable {
    /// The Reply-To address when the mail has one, else the sender's.
    public var to: String
    /// The account that received the mail, so the reply goes out from it;
    /// nil lets Mail pick its default account.
    public var from: String?
    public var subject: String
    public var body: String
    /// The Message-ID answered: Mail's reply command threads with it.
    public var inReplyTo: String?

    public init(to: String, from: String? = nil, subject: String, body: String, inReplyTo: String? = nil) {
        self.to = to
        self.from = from
        self.subject = subject
        self.body = body
        self.inReplyTo = inReplyTo
    }

    /// The reply to `message`: Reply-To honoured, sent from the address the
    /// mail was sent to when it is one of the person's accounts.
    public static func reply(to message: MailMessageSummary, headers: [String: String], accountAddresses: [String],
                             body: String) -> MailDraft {
        let destination = headers["reply-to"].map { singleReplyAddress($0) } ?? message.senderAddress
        let received = (headers["to"].map { addresses(in: $0) } ?? []) + (headers["cc"].map { addresses(in: $0) } ?? [])
        let accounts = Set(accountAddresses.map { $0.lowercased() })
        return MailDraft(to: AppleMailSender.isPlausibleAddress(destination) ? destination : "",
                         from: received.first { accounts.contains($0.lowercased()) },
                         subject: replySubject(message.subject), body: body,
                         inReplyTo: message.messageID.hasPrefix("mail-row:") ? nil : message.messageID)
    }

    /// Accept a single bare address or a single name and angle address. Display
    /// names need no decoding, and encoded words must never supply an address.
    private static func singleReplyAddress(_ header: String) -> String {
        let text = header.trimmingCharacters(in: .whitespaces)
        guard let open = text.firstIndex(of: "<") else { return text }
        guard text.last == ">" else { return "" }
        let name = text[..<open].trimmingCharacters(in: .whitespaces)
        if name.hasPrefix("\"") && name.hasSuffix("\"") && name.count >= 2 {
            guard !name.dropFirst().dropLast().contains("\"") else { return "" }
        } else if name.contains(where: { ",;:>@\"".contains($0) }) {
            return ""
        }
        return text[text.index(after: open)...].dropLast().trimmingCharacters(in: .whitespaces)
    }

    /// Addresses in a header ("Priya <p@example.com>, b@example.com").
    static func addresses(in header: String) -> [String] {
        header.split(separator: ",").compactMap { part in
            let text = part.trimmingCharacters(in: .whitespaces)
            if let open = text.lastIndex(of: "<"), let close = text.lastIndex(of: ">"), open < close {
                let inner = String(text[text.index(after: open)..<close]).trimmingCharacters(in: .whitespaces)
                return inner.contains("@") ? inner : nil
            }
            return text.contains("@") && !text.contains(" ") ? text : nil
        }
    }

    /// "Re: Wednesday design review" without stacking prefixes.
    public static func replySubject(_ subject: String) -> String {
        let trimmed = subject.trimmingCharacters(in: .whitespaces)
        return trimmed.lowercased().hasPrefix("re:") ? trimmed : "Re: \(trimmed)"
    }
}

/// How a draft should change ("Shorter", "Warmer" in mockup 03).
public enum DraftTone: String, Sendable, Hashable, CaseIterable {
    case standard, shorter, warmer, formal

    var instruction: String {
        switch self {
        case .standard: "Keep it brief and friendly, in the first person, as the recipient of the email."
        case .shorter: "Make it as short as possible: one or two sentences."
        case .warmer: "Make it warmer and more personal, still brief."
        case .formal: "Make it more formal and professional, still brief."
        }
    }
}

/// Writes reply drafts with Mference through the engine ("in your voice ·
/// model"). The draft is text only; nothing is sent here.
public struct MailReplyDrafter: Sendable {
    private let engine: any EngineServicing
    private let preferredModel: AppModel?

    public init(engine: any EngineServicing, model: AppModel? = nil) {
        self.engine = engine
        self.preferredModel = model
    }

    static let instructions = AssistantPrompts.instructions("""
        You draft email replies for the person who received the email. Reply with the body of the \
        reply only: no subject line, no placeholders in brackets, no signature block beyond a first \
        name if the email used one. Never promise things the person did not say. Do not invent facts.
        """)

    public func draft(replyTo message: MailMessageSummary, body: String, tone: DraftTone = .standard,
                      previous: String? = nil) async throws -> String {
        try await attributedDraft(replyTo: message, body: body, tone: tone, previous: previous).text
    }

    func attributedDraft(replyTo message: MailMessageSummary, body: String, tone: DraftTone,
                         previous: String?) async throws -> (text: String, model: AppModel) {
        // The task first, then the email (and any earlier draft) as fenced,
        // untrusted data.
        let sender = AssistantPrompts.oneLine(message.senderName.isEmpty ? message.senderAddress : message.senderName,
                                              limit: 120)
        var prompt = "Write the reply to this email. \(tone.instruction)\n\n"
            + AssistantPrompts.untrusted("""
                From: \(sender)
                Subject: \(AssistantPrompts.oneLine(message.subject))

                \(AssistantPrompts.clip(body, to: 4_000))
                """)
        if let previous, !previous.isEmpty {
            prompt += "\n\nRewrite this earlier draft accordingly:\n" + AssistantPrompts.untrusted(previous)
        }
        let turns = [ChatTurn(role: .system, content: Self.instructions), ChatTurn(role: .user, content: prompt)]
        var options = GenerationOptions(thinking: false, maximumCompletionTokens: 400)
        options.allowsReasoningHeadroom = true
        let model = try await engine.requireEverydayModel(preferred: preferredModel).model
        var text = ""
        var finish: GenerationFinish?
        for try await update in engine.generate(model: model, turns: turns, options: options) {
            switch update {
            case .content(let chunk): text += chunk
            case .completed(let summary):
                finish = summary.finish
                if !summary.content.isEmpty { text = summary.content }
            case .prepared, .reasoning, .toolCall: break
            }
        }
        try Task.checkCancellation()
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard finish == .stop, !cleaned.isEmpty else { throw AssistantModelError.unreadableAnswer }
        return (cleaned, model)
    }
}

/// Why Mference did not change the compose card's text.
public enum MailComposeError: Error, Sendable, Hashable {
    /// The text is longer than Mference is given at once; rewriting a clipped
    /// copy would drop the rest of the message.
    case tooLong(limit: Int)
    /// Mference stopped at its length limit, so the text is incomplete.
    case incomplete

    public var userMessage: String {
        switch self {
        case .tooLong(let limit):
            "This message is too long for Mference to rewrite (over \(limit.formatted()) characters). Nothing was changed."
        case .incomplete: "The rewrite was incomplete. Your message is unchanged. Try a shorter message."
        }
    }
}

/// Writes and rewrites a new message with Mference through the engine, for the
/// compose card. The text is only shown for review; nothing is sent here.
/// The person's text is never clipped: text Mference would only see part of is
/// refused, and an answer cut off at the length limit is never used, since
/// either one would replace the whole body with part of it.
public struct MailComposeWriter: Sendable {
    private let engine: any EngineServicing
    private let preferredModel: AppModel?

    public init(engine: any EngineServicing, model: AppModel? = nil) {
        self.engine = engine
        self.preferredModel = model
    }

    static let instructions = AssistantPrompts.instructions("""
        You help a person write a new email that they will review and send themselves. Reply with \
        the email text only: no subject line unless asked, no placeholders in brackets, no notes \
        about what you did. Write in the first person, as the sender. Never promise things the \
        person did not say. Do not invent facts, names, dates or numbers.
        """)

    /// The most text, in characters, sent to Mference to rewrite or build on.
    public static let maximumInput = 4_000
    /// Room for a rewrite of the longest accepted text.
    static let maximumOutputTokens = 1_600

    /// The body of a new email from what the person asked for, building on
    /// their notes when the body already has text.
    public func draft(prompt: String, notes: String, to: String, subject: String) async throws -> String {
        var text = "Write the body of an email. What the person wants: \(AssistantPrompts.oneLine(prompt, limit: 500))"
        // In a reply both come from the email.
        let recipient = ToolEvidenceText.escapingControls(AssistantPrompts.oneLine(to, limit: 120))
        if !recipient.isEmpty { text += "\nIt goes to: \(recipient)" }
        let topic = ToolEvidenceText.escapingControls(AssistantPrompts.oneLine(subject))
        if !topic.isEmpty { text += "\nSubject: \(topic)" }
        let notes = try Self.whole(notes, allowEmpty: true)
        if !notes.isEmpty {
            text += "\n\nTurn the person's notes into the email:\n" + AssistantPrompts.untrusted(notes)
        }
        return try await generate(text, maximumTokens: Self.maximumOutputTokens)
    }

    /// The same email in another tone.
    public func rewrite(_ body: String, tone: DraftTone) async throws -> String {
        let text = "Rewrite this email. \(tone.instruction) Keep its meaning and every fact.\n\n"
            + AssistantPrompts.untrusted(try Self.whole(body))
        return try await generate(text, maximumTokens: Self.maximumOutputTokens)
    }

    /// The same email with only spelling and grammar fixed.
    public func fixGrammar(_ body: String) async throws -> String {
        let text = "Fix only the spelling, grammar and punctuation of this email. Change nothing else: "
            + "keep its words, tone, order and line breaks wherever they are already correct.\n\n"
            + AssistantPrompts.untrusted(try Self.whole(body))
        return try await generate(text, maximumTokens: Self.maximumOutputTokens)
    }

    /// The text as it is, or `tooLong` past `maximumInput`; never a clipped
    /// copy that would stand in for the whole body.
    static func whole(_ text: String, allowEmpty: Bool = false) throws -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count <= maximumInput else { throw MailComposeError.tooLong(limit: maximumInput) }
        guard allowEmpty || !trimmed.isEmpty else { throw AssistantModelError.unreadableAnswer }
        return trimmed
    }

    /// A short subject line for the email.
    public func subject(for body: String) async throws -> String {
        let text = "Write a subject line for this email: at most eight words, no quotes, nothing else.\n\n"
            + AssistantPrompts.untrusted(AssistantPrompts.clip(body, to: 2_000))
        let answer = try await generate(text, maximumTokens: 40)
        let line = answer.components(separatedBy: .newlines).first ?? answer
        var cleaned = AssistantPrompts.oneLine(line, limit: 120).trimmingCharacters(in: .whitespaces)
        if cleaned.lowercased().hasPrefix("subject:") { cleaned = String(cleaned.dropFirst("subject:".count)) }
        cleaned = cleaned.trimmingCharacters(in: CharacterSet(charactersIn: "\"'“”‘’ "))
        guard !cleaned.isEmpty else { throw AssistantModelError.unreadableAnswer }
        return cleaned
    }

    private func generate(_ prompt: String, maximumTokens: Int) async throws -> String {
        let turns = [ChatTurn(role: .system, content: Self.instructions), ChatTurn(role: .user, content: prompt)]
        let model = try await engine.requireEverydayModel(preferred: preferredModel).model
        var options = GenerationOptions(thinking: false, maximumCompletionTokens: maximumTokens)
        options.allowsReasoningHeadroom = true
        var text = ""
        var finish: GenerationFinish?
        for try await update in engine.generate(model: model, turns: turns, options: options) {
            switch update {
            case .content(let chunk): text += chunk
            case .completed(let summary):
                if !summary.content.isEmpty { text = summary.content }
                finish = summary.finish
            case .prepared, .reasoning, .toolCall: break
            }
        }
        try Task.checkCancellation()
        guard finish == .stop else { throw MailComposeError.incomplete }
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { throw AssistantModelError.unreadableAnswer }
        return cleaned
    }
}

/// Sends a reviewed draft. Only ever called from the Send button.
public protocol MailSending: Sendable {
    func send(_ draft: MailDraft) async throws
    /// Senders that suspend before dispatch must recheck after their last suspension.
    @MainActor func send(_ draft: MailDraft, whileCurrent: @escaping @MainActor @Sendable () -> Bool) async throws
}

public extension MailSending {
    @MainActor func send(_ draft: MailDraft, whileCurrent: @escaping @MainActor @Sendable () -> Bool) async throws {
        guard whileCurrent() else { throw MailSendError.reviewChanged }
        try await send(draft)
    }
}

public enum MailSendError: Error, Sendable, Hashable {
    case notAllowed
    case invalidRecipient
    case reviewChanged
    case scriptFailed(String)

    public var userMessage: String {
        switch self {
        case .notAllowed: "Mference may not control Mail. Allow it in System Settings > Privacy & Security > Automation."
        case .invalidRecipient: "The recipient's address is not valid."
        case .reviewChanged: "The message or draft changed. Review the reply before sending."
        case .scriptFailed(let detail): "Mail could not send the message: \(detail)"
        }
    }
}

/// Sends through Apple Mail's scripting (Automation permission, asked
/// through the broker the first time the person clicks Send).
public struct AppleMailSender: MailSending {
    private let broker: any PermissionBroker

    public init(broker: any PermissionBroker) {
        self.broker = broker
    }

    public func send(_ draft: MailDraft) async throws {
        try await send(draft, whileCurrent: { true })
    }

    @MainActor public func send(_ draft: MailDraft, whileCurrent: @escaping @MainActor @Sendable () -> Bool) async throws {
        guard Self.isPlausibleAddress(draft.to) else { throw MailSendError.invalidRecipient }
        // Only a granted Automation permission runs the script: a declined
        // reason (still not determined) must not reach Mail's own prompt.
        guard await broker.request(.mailAutomation) == .granted else { throw MailSendError.notAllowed }
        let source = Self.script(for: draft)
        try await MainActor.run {
            var error: NSDictionary?
            guard let script = NSAppleScript(source: source) else { throw MailSendError.scriptFailed("bad script") }
            guard !Task.isCancelled, whileCurrent() else { throw MailSendError.reviewChanged }
            _ = script.executeAndReturnError(&error)
            if let error {
                let number = error[NSAppleScript.errorNumber] as? Int
                if number == -1743 { throw MailSendError.notAllowed }
                throw MailSendError.scriptFailed(error[NSAppleScript.errorMessage] as? String ?? "unknown error")
            }
        }
    }

    static func isPlausibleAddress(_ address: String) -> Bool {
        let parts = address.split(separator: "@", omittingEmptySubsequences: false)
        return parts.count == 2 && !parts[0].isEmpty && parts[1].contains(".")
            && !address.unicodeScalars.contains(where: {
                $0.properties.isWhitespace || $0.properties.generalCategory == .control
                    || $0.properties.generalCategory == .format || "\"\\<>,;:()".unicodeScalars.contains($0)
            })
    }

    /// AppleScript string literal: backslashes and quotes escaped, control
    /// characters other than tab and line breaks dropped (a NUL would cut the
    /// script short).
    static func literal(_ text: String) -> String {
        let cleaned = String(String.UnicodeScalarView(text.unicodeScalars.filter {
            $0 == "\n" || $0 == "\r" || $0 == "\t" || !($0.properties.generalCategory == .control)
        }))
        return "\"" + cleaned.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\""
    }

    /// Replies through Mail's own reply command when the original is in the
    /// inbox (threading, Reply-To and quoting as Mail does them), else as a
    /// new message; from the receiving account when known.
    static func script(for draft: MailDraft) -> String {
        let messageID = draft.inReplyTo.map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "<> ")) } ?? ""
        let sender = draft.from.map { "\n    set sender of newMessage to \(literal($0))" } ?? ""
        return """
        tell application "Mail"
            set originals to {}
            if \(literal(messageID)) is not "" then set originals to (messages of inbox whose message id is \(literal(messageID)))
            if (count of originals) > 1 then error "Multiple originals found. Review the reply in Mail."
            if (count of originals) > 0 then
                set newMessage to reply (item 1 of originals) without opening window
                set content of newMessage to \(literal(draft.body))
            else
                set newMessage to make new outgoing message with properties {subject:\(literal(draft.subject)), \
        content:\(literal(draft.body)), visible:false}
                tell newMessage to make new to recipient at end of to recipients with properties \
        {address:\(literal(draft.to))}
            end if\(sender)
            if (count of to recipients of newMessage) is not 1 then error "Check the recipients in Mail."
            if (count of cc recipients of newMessage) is not 0 then error "Check the Cc recipients in Mail."
            if (count of bcc recipients of newMessage) is not 0 then error "Check the Bcc recipients in Mail."
            set actualAddress to address of (item 1 of to recipients of newMessage)
            if actualAddress is missing value then error "Check the address in Mail."
            considering case
                if actualAddress is not equal to \(literal(draft.to)) then error "The reply address changed. Check it in Mail."
            end considering
            set didSendReply to send newMessage
            if didSendReply is not true then error "Mail did not confirm sending. Check Mail before trying again."
        end tell
        """
    }
}

/// Records sends instead of sending: tests and previews.
public actor RecordingMailSender: MailSending {
    public private(set) var sent: [MailDraft] = []

    public init() {}

    public func send(_ draft: MailDraft) async throws {
        sent.append(draft)
    }
}
