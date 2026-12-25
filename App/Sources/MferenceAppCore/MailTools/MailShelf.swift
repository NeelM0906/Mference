import CryptoKit
import Foundation
import Synchronization

/// Apple Mail as one answer's mail tools see it: asks for access once, takes
/// one fresh look at the store, and finds messages by the short ids the model
/// uses. Read-only, over `MailSource`.
///
/// Give it a source of its own, not the Mail screen's: `AppleMailSource`
/// remembers the message it read last for that screen.
final class MailShelf: Sendable {
    /// Why nothing can be read. The text is for the model.
    struct Unavailable: Error { let message: String }

    /// The newest messages of a mailbox.
    struct Listing {
        var messages: [MailMessageSummary]
        /// Set when older messages than this were not looked at.
        var since: Date?
    }

    /// Messages looked at per search, newest first. The index is read, not
    /// the messages themselves.
    static let depth = 10_000
    /// Looked at in each of Drafts, Junk and Trash, to know what to leave out.
    static let deepest = 40_000
    /// Where mail is looked for unless a mailbox is named: not in Drafts,
    /// Junk or Trash.
    static let everyday: Set<MailboxRef.Kind> = [.inbox, .important, .sent, .archive, .other]

    private let source: any MailSource
    private let permissions: (any PermissionBroker)?
    private let state = Mutex(State())
    private struct State {
        var looked = false
        var asked = false
        /// Messages listed in this answer, by id.
        var listed: [String: MailMessageSummary] = [:]
    }

    /// `permissions` nil never asks for access (an approval card).
    init(source: any MailSource, permissions: (any PermissionBroker)?) {
        self.source = source
        self.permissions = permissions
    }

    // MARK: Access

    /// Throws `Unavailable` unless Mail can be read. Asks for Full Disk
    /// Access the first time an answer needs it, and not again in that answer.
    func open() async throws {
        if state.withLock({ state in defer { state.looked = true }; return !state.looked }) { await source.reload() }
        var status = await source.status()
        if status == .needsFullDiskAccess, let permissions,
           state.withLock({ state in defer { state.asked = true }; return !state.asked }) {
            _ = await permissions.request(.fullDiskAccess)
            await source.reload()
            status = await source.status()
        }
        if let message = Self.message(for: status) { throw Unavailable(message: message) }
    }

    static let noAccess = "Mail was not read: Mference does not have Full Disk Access."

    private static func message(for status: MailStoreStatus) -> String? {
        switch status {
        case .available: nil
        case .needsFullDiskAccess:
            noAccess + " The person can turn it on in System "
                + "Settings › Privacy & Security › Full Disk Access, then quit and reopen Mference. Tell them "
                + "that, and do not guess what their mail says."
        case .notFound:
            "Mail was not read: Apple Mail is not set up on this Mac. Mference reads only the mail Apple Mail "
                + "keeps here. Tell the person that."
        case .unsupported:
            "Mail was not read: this version of Apple Mail stores mail in a way Mference cannot read yet. Tell "
                + "the person that."
        }
    }

    // MARK: Messages

    /// The newest messages of `kind`, or with nil of every mailbox but
    /// Drafts, Junk and Trash.
    func messages(in kind: MailboxRef.Kind?) async throws -> Listing {
        try await open()
        let found = try await source.messages(in: kind.map { [$0] } ?? Self.everyday, limit: Self.depth)
        try Task.checkCancellation()
        let aside = Set(MailboxRef.Kind.allCases).subtracting(Self.everyday)
        if let kind, aside.contains(kind) {
            // Only one folder of an account has the role; a second "Spam" is
            // listed with the person's own folders.
            let more = try await source.messages(in: [.other], limit: Self.depth)
            return Listing(messages: (found + more.filter { $0.mailbox.kind == kind }).sorted { $0.date > $1.date },
                           since: [found, more].compactMap(Self.cut).max())
        }
        // By the folder's name for the same reason, and by its row, as Gmail
        // keeps drafts in All Mail too, under a label.
        var left: Set<MailMessageSummary.Occurrence> = []
        var unknown: Date?
        if let oldest = found.last?.date {
            for kind in aside {
                let (known, end) = try await occurrences(in: kind, since: oldest)
                left.formUnion(known)
                unknown = [unknown, end].compactMap(\.self).max()
            }
        }
        let messages = found.filter {
            !aside.contains($0.mailbox.kind) && !left.contains($0.occurrence) && $0.date > unknown ?? .distantPast
        }
        return Listing(messages: messages, since: [Self.cut(found), unknown].compactMap(\.self).max())
    }

    /// The date of the last message when there may be more after it.
    private static func cut(_ found: [MailMessageSummary]) -> Date? { found.count < depth ? nil : found.last?.date }

    /// The messages of `kind` back to `oldest`, or in a very full folder to
    /// `end`: nobody knows whether mail as old as that is one of them, so it
    /// must not pass for everyday mail.
    private func occurrences(in kind: MailboxRef.Kind, since oldest: Date) async throws
        -> (known: [MailMessageSummary.Occurrence], end: Date?) {
        var found: [MailMessageSummary] = []
        for limit in [Self.depth, Self.deepest] {
            try Task.checkCancellation()
            found = try await source.messages(in: [kind], limit: limit)
            guard found.count >= limit, let last = found.last?.date, last >= oldest else { return (found.map(\.occurrence), nil) }
        }
        return (found.map(\.occurrence), found.last?.date)
    }

    /// The message `id` names, from this answer or an earlier one; nil when
    /// there is none now.
    func message(_ id: String) async throws -> MailMessageSummary? {
        if let known = state.withLock({ $0.listed[id] }) { return known }
        try await open()
        // A made-up id needs no search.
        let parts = id.split(separator: "-")
        guard parts.count == 2, let row = Int64(parts[0]), let mark = UInt32(parts[1], radix: 16) else { return nil }
        return try await first(marked: mark) { $0.rowID == row }
    }

    /// The message with this mark that `isIt` says yes to, or else the newest
    /// with the mark: Mail gave it another row when it moved it.
    private func first(marked mark: UInt32, where isIt: (MailMessageSummary) -> Bool) async throws -> MailMessageSummary? {
        var moved: MailMessageSummary?
        // One mailbox alone reaches further back than all of them together.
        for kinds in [Self.everyday] + MailboxRef.Kind.allCases.map({ [$0] }) {
            try Task.checkCancellation()
            let found = try await source.messages(in: kinds, limit: Self.depth)
                .filter { Self.mark(of: $0) == mark }
            if let message = found.first(where: isIt) { return message }
            moved = moved ?? found.first
        }
        return moved
    }

    /// The message `id` names and its text: the only way to a text. Mail may
    /// have moved the message since it was listed, deleted it, or given its
    /// row to another one. Nil when it is gone; throws when it is there but
    /// its text is not on this Mac, or not certain to be its own.
    func read(_ id: String) async throws -> (message: MailMessageSummary, body: MailBody)? {
        guard var message = try await message(id) else { return nil }
        var file = try await file(of: message)
        if file.text == nil {
            await source.reload()
            let isElsewhere = { [message] (now: MailMessageSummary) in !Self.isSamePlace(now, message) }
            guard let now = try await first(marked: Self.mark(of: message), where: isElsewhere) else { return nil }
            if isElsewhere(now) { (message, file) = (now, try await self.file(of: now)) }
        }
        switch file {
        case .its(let body):
            state.withLock { $0.listed[id] = message }
            return (message, body)
        case .missing: throw MailSourceError.messageNotFound
        case .unproven: throw Unproven()
        }
    }

    /// The file where a message is listed holds, or may hold, another one.
    struct Unproven: Error {}

    private enum File {
        case its(MailBody), missing, unproven
        var text: MailBody? { if case .its(let body) = self { body } else { nil } }
    }

    /// Files are named after the row, so the file itself has to show whose
    /// text it is: by the Message-ID in the list or, when the list has none,
    /// by the same sender and subject. Whatever is missing or unclear is not
    /// the same.
    private func file(of message: MailMessageSummary) async throws -> File {
        let body: MailBody
        do { body = try await source.body(of: message) } catch MailSourceError.messageNotFound { return .missing }
        if let id = Self.messageID(of: message) {
            return body.headers["message-id"].map(Self.bare) == id ? .its(body) : .unproven
        }
        let plain = { (subject: String) in subject.filter { !$0.isWhitespace }.lowercased() }
        guard let sender = body.headers["from"].flatMap(Self.address), sender == message.senderAddress.lowercased(),
              plain(MailMessageParser.decodeHeader(body.headers["subject"] ?? "")) == plain(message.subject)
        else { return .unproven }
        // Two messages can share both. The file says when it was sent, only
        // the list when it came, so the list must still have this one here.
        await source.reload()
        let now = try await first(marked: Self.mark(of: message)) { Self.isSamePlace($0, message) }
        return now.map { Self.isSamePlace($0, message) } == true ? .its(body) : .unproven
    }

    /// Where a file is: a row can move to another folder and keep its number.
    private static func isSamePlace(_ one: MailMessageSummary, _ other: MailMessageSummary) -> Bool {
        (one.rowID, one.mailbox) == (other.rowID, other.mailbox)
    }

    /// The Message-ID in Mail's list, if it has one.
    private static func messageID(of message: MailMessageSummary) -> Substring? {
        let id = bare(message.messageID)
        return id.isEmpty || id.hasPrefix("mail-row:") ? nil : id
    }

    /// The id itself: it may be folded, in brackets or not, and followed by a
    /// remark.
    private static func bare(_ id: String) -> Substring {
        let id = id.filter { !$0.isWhitespace }
        return id.firstMatch(of: /<([^>]*)>/)?.output.1 ?? id[...]
    }

    /// The one address in a From line; nil when there is none, or more than
    /// one. What stands in quotes, in parentheses or before the brackets is a
    /// name or a remark, whatever it looks like.
    static func address(in from: String) -> String? {
        let unquoted = from.replacing(/"(?:[^"\\]|\\.)*"/, with: " ")
        let plain = unquoted.replacing(/\([^()]*\)/, with: " ")
        // A quote or a remark that is not closed, or only seems to be.
        guard !unquoted.contains("\\"), !plain.contains(where: { "\"()".contains($0) }) else { return nil }
        let brackets = plain.matches(of: /<([^<>]*)>/)
        var address = plain[...]
        if let first = brackets.first {
            let around = plain.replacing(/<[^<>]*>/, with: "")
            guard brackets.count == 1, !(around.contains("@") && around.contains(where: { ",;".contains($0) })) else { return nil }
            address = first.output.1
        }
        let found = address.trimmingCharacters(in: .whitespaces)
        return found.wholeMatch(of: /[^\s@,;:<>]+@[^\s@,;:<>]+/) == nil ? nil : found.lowercased()
    }

    /// Notes messages shown to the model; true when one of them is new.
    func note(_ messages: [MailMessageSummary]) -> Bool {
        state.withLock { state in
            messages.reduce(false) { state.listed.updateValue($1, forKey: Self.id(of: $1)) == nil || $0 }
        }
    }

    /// Short enough to repeat, the same in every answer. A row Mail gave to
    /// another message after rebuilding its index does not pass for this one,
    /// and the mark finds the message when Mail gave it another row.
    static func id(of message: MailMessageSummary) -> String {
        "\(message.rowID)-" + String(format: "%08x", mark(of: message))
    }

    /// Made from the message itself, not from where it is. Without a
    /// Message-ID its row and the time it came stand for one.
    private static func mark(of message: MailMessageSummary) -> UInt32 {
        let id = messageID(of: message).map(String.init) ?? "\(message.rowID) \(message.date.timeIntervalSince1970)"
        let text = [message.mailbox.accountKey, id, message.senderAddress, message.subject]
            .map { "\($0.utf8.count):\($0)" }.joined()
        return SHA256.hash(data: Data(text.utf8)).prefix(4).reduce(0) { $0 << 8 | UInt32($1) }
    }

    /// What the model reads when `error` ended a call.
    static func message(for error: any Error) -> String {
        switch error {
        case let error as Unavailable: error.message
        case MailSourceError.unavailable(let status): message(for: status) ?? "Mail could not be read just now."
        case MailSourceError.messageNotFound:
            "Apple Mail has not downloaded this message to this Mac, so its text was not read. The person can open "
                + "it in Mail first."
        case is Unproven:
            "This message has changed in Apple Mail, so its text was not read: the file kept for it does not show that "
                + "it is the same message. Search for it again. If that does not help, the person can open it in Mail."
        default: "Mail could not be read just now. Say so, and do not guess what it says."
        }
    }
}
