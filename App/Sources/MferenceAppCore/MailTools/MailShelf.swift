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

    private static func message(for status: MailStoreStatus) -> String? {
        switch status {
        case .available: nil
        case .needsFullDiskAccess:
            "Mail was not read: Mference does not have Full Disk Access. The person can turn it on in System "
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
        guard let row = id.split(separator: "-").first.flatMap({ Int64($0) }) else { return nil }
        return try await first { $0.rowID == row && Self.id(of: $0) == id }
    }

    private func first(where matches: (MailMessageSummary) -> Bool) async throws -> MailMessageSummary? {
        // One mailbox alone reaches further back than all of them together.
        for kinds in [Self.everyday] + MailboxRef.Kind.allCases.map({ [$0] }) {
            try Task.checkCancellation()
            let found = try await source.messages(in: kinds, limit: Self.depth)
            if let message = found.first(where: matches) { return message }
        }
        return nil
    }

    /// The message's text, and the message as it is now: Mail may have moved
    /// it to another folder since it was listed, with its row or as a new one.
    func read(_ message: MailMessageSummary) async throws -> (message: MailMessageSummary, body: MailBody) {
        do { return (message, try await source.body(of: message)) } catch MailSourceError.messageNotFound {
            await source.reload()
            guard let now = try await first(where: {
                $0.messageID == message.messageID && $0.senderAddress == message.senderAddress
                    && $0.mailbox.accountKey == message.mailbox.accountKey
                    && ($0.rowID, $0.mailbox) != (message.rowID, message.mailbox)
            }) else { throw MailSourceError.messageNotFound }
            let body = try await source.body(of: now)
            state.withLock { $0.listed[Self.id(of: message)] = now }
            return (now, body)
        }
    }

    /// Notes messages shown to the model; true when one of them is new.
    func note(_ messages: [MailMessageSummary]) -> Bool {
        state.withLock { state in
            messages.reduce(false) { state.listed.updateValue($1, forKey: Self.id(of: $1)) == nil || $0 }
        }
    }

    /// Short enough to repeat, the same in every answer and after Mail moves
    /// the message. The letters come from the message itself, so a row Mail
    /// gave to another one after rebuilding its index does not pass for it.
    static func id(of message: MailMessageSummary) -> String {
        let check = SHA256.hash(data: Data(message.occurrence.plannerKey.utf8)).prefix(2)
        return "\(message.rowID)-" + check.map { String(format: "%02x", $0) }.joined()
    }

    /// What the model reads when `error` ended a call.
    static func message(for error: any Error) -> String {
        switch error {
        case let error as Unavailable: error.message
        case MailSourceError.unavailable(let status): message(for: status) ?? "Mail could not be read just now."
        case MailSourceError.messageNotFound:
            "Apple Mail has not downloaded this message to this Mac, so its text was not read. The person can open "
                + "it in Mail first."
        default: "Mail could not be read just now. Say so, and do not guess what it says."
        }
    }
}
