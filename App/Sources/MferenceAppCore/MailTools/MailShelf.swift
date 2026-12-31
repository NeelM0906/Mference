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
            let known = Set(found.map(\.occurrence))
            let others = more.filter { Self.kind(of: $0.mailbox) == kind && !known.contains($0.occurrence) }
            return Listing(messages: (found + others).sorted { $0.date > $1.date },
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
            !aside.contains(Self.kind(of: $0.mailbox)) && !left.contains($0.occurrence) && $0.date > unknown ?? .distantPast
        }
        return Listing(messages: messages, since: [Self.cut(found), unknown].compactMap(\.self).max())
    }

    /// The date of the last message when there may be more after it.
    private static func cut(_ found: [MailMessageSummary]) -> Date? { found.count < depth ? nil : found.last?.date }

    /// Who has mail in Junk, and the accounts (`MailboxRef.accountKey`) where
    /// that is the whole answer.
    struct Junk: Sendable {
        var senders: Set<String> = []
        var accounts: Set<String> = []
        /// Senders in a folder that may be Junk, for all anybody here knows.
        var unsure: Set<String> = []
    }

    /// Every Junk folder, read whole. An account without one that is known is
    /// left out: any of its folders may be Junk under a name nobody here knows,
    /// so who has mail in one is not certain in the other accounts either. Mail
    /// kept On My Mac can come from any account, and needs them all. When
    /// a folder is too full to be read whole, anybody could be in it unseen, so
    /// no account counts. `again` takes a fresh look at the store.
    func junk(again: Bool = false) async throws -> Junk {
        if again {
            await source.reload()
            state.withLock { $0.looked = true }
        }
        var junk = Junk(), isWhole = true
        let boxes = try await source.mailboxes().mailboxes
        junk.accounts = Set(boxes.map(\.ref).filter { Self.kind(of: $0) == .junk }.map(\.accountKey))
        for box in boxes.map(\.ref) {
            let isJunk = Self.kind(of: box) == .junk
            guard isJunk || Self.kind(of: box) == .other && !junk.accounts.contains(box.accountKey) else { continue }
            try Task.checkCancellation()
            let found = try await source.messages(in: .mailbox(box.url), limit: Self.deepest)
            let senders = found.map { $0.senderAddress.lowercased() }
            if isJunk { junk.senders.formUnion(senders) } else { junk.unsure.formUnion(senders) }
            if found.count >= Self.deepest { isWhole = false }
        }
        if !isWhole { junk.accounts = [] }
        if !junk.accounts.union(["local"]).isSuperset(of: boxes.map(\.ref.accountKey)) { junk.accounts.remove("local") }
        return junk
    }

    /// What the person's accounts are called, by `MailboxRef.accountKey`.
    func accountNames() async throws -> [String: String] {
        Dictionary([("local", "mail kept on this Mac")] + (try await source.accounts()).map { ($0.id, $0.name) },
                   uniquingKeysWith: { first, _ in first })
    }

    /// `MailboxRef.kind` knows Junk by its English names only.
    static func kind(of mailbox: MailboxRef) -> MailboxRef.Kind {
        guard mailbox.kind == .other, let name = mailbox.path.last, junkNames.contains(plain(name)) else { return mailbox.kind }
        return .junk
    }

    private static let junkNames = Set([
        "Junk Mail", "Junk-E-Mail", "Spamverdacht", "Unerwünscht", "Courrier indésirable", "Indésirables", "Pourriel",
        "Correo no deseado", "No deseado", "Posta indesiderata", "Indesiderata", "Lixo eletrônico", "Correio não solicitado",
        "Ongewenste e-mail", "Ongewenst", "Skräppost", "Uønsket mail", "Uønsket e-post", "Søppelpost", "Roskaposti",
        "Wiadomości-śmieci", "Nevyžádaná pošta", "Önemsiz E-posta", "Нежелательная почта", "Спам", "迷惑メール",
        "垃圾邮件", "垃圾郵件", "스팸", "스팸함", "정크 메일",
    ].map(plain))

    /// Letters only, without case and accents.
    private static func plain(_ name: String) -> String {
        name.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: nil).filter(\.isLetter)
    }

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

    private func file(of message: MailMessageSummary) async throws -> File {
        let body: MailBody
        do { body = try await source.body(of: message) } catch MailSourceError.messageNotFound { return .missing }
        guard Self.shows(MailHeaders(body.headers), message) else { return .unproven }
        if Self.messageID(of: message) != nil { return .its(body) }
        // Two messages can share both. The file says when it was sent, only
        // the list when it came, so the list must still have this one here.
        await source.reload()
        let now = try await first(marked: Self.mark(of: message)) { Self.isSamePlace($0, message) }
        return now.map { Self.isSamePlace($0, message) } == true ? .its(body) : .unproven
    }

    /// The mail server's own check says the sender may not be who it claims to be.
    struct Forged: Error {}

    /// The text of `message` when it is in its usual place, shows whose it is
    /// and did not fail the mail server's checks. For a read over many messages,
    /// as looking for a missing one everywhere is slow. Ask `areStillThere`
    /// about them when the read is done.
    func storedBody(of message: MailMessageSummary) async throws -> MailBody {
        // Every header, as a body keeps the first of each name.
        guard let headers = try await headers(of: message) else { throw MailSourceError.messageNotFound }
        guard !SenderChecks(headers).haveFailed else { throw Forged() }
        let body = try await source.body(of: message)
        guard Self.shows(MailHeaders(body.headers), message) else { throw Unproven() }
        return body
    }

    /// Which of `messages` had their own text when `storedBody` read them. Two
    /// can share sender and subject, as every month's receipt does, so one
    /// without a Message-ID must still be listed where it was.
    func areStillThere(_ messages: [MailMessageSummary]) async -> [Bool] {
        struct Place: Hashable {
            var mark: UInt32, row: Int64, mailbox: MailboxRef
            init(_ message: MailMessageSummary) { (mark, row, mailbox) = (MailShelf.mark(of: message), message.rowID, message.mailbox) }
        }
        var now: Set<Place> = []
        if messages.contains(where: { Self.messageID(of: $0) == nil }) {
            await source.reload()
            now = Set(((try? await self.messages(in: nil))?.messages ?? []).map(Place.init))
        }
        return messages.map { Self.messageID(of: $0) != nil || now.contains(Place($0)) }
    }

    /// Files are named after the row, so the file itself has to show whose it
    /// is: by the Message-ID in the list or, when the list has none, by the
    /// same sender and subject. Whatever is missing or unclear is not the same.
    private static func shows(_ headers: MailHeaders, _ message: MailMessageSummary) -> Bool {
        if let id = messageID(of: message) { return headers["message-id"].map(bare) == id }
        let plain = { (subject: String) in subject.filter { !$0.isWhitespace }.lowercased() }
        return headers.all("from").count == 1 && headers["from"].flatMap(address) == message.senderAddress.lowercased()
            && plain(MailMessageParser.decodeHeader(headers["subject"] ?? "")) == plain(message.subject)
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
        // Far longer than any: not worth a search that takes seconds.
        guard from.utf8.count <= 2_000 else { return nil }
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

    /// The message's own header fields; nil when they are not on this Mac, or
    /// the file does not show whose they are: one sender's way out must never
    /// pass for another's.
    func headers(of message: MailMessageSummary) async throws -> MailHeaders? {
        let headers = if let apple = source as? AppleMailSource { try await apple.headers(of: message) }
            else { MailHeaders(try await source.body(of: message).headers) as MailHeaders? }
        return headers.flatMap { Self.shows($0, message) ? $0 : nil }
    }

    /// The person's own addresses, one per account that has one.
    func accounts() async throws -> [String] { try await source.accounts().compactMap(\.address) }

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
    fileprivate static func mark(of message: MailMessageSummary) -> UInt32 {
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
