import CryptoKit
import Foundation

/// One list the person gets mail from.
struct Newsletter: Sendable, Hashable {
    /// What the model names it by. It stands for this sender, this account,
    /// this list and this way out, so it can never come to mean another address.
    var id: String
    /// As the newest message gives it.
    var name: String
    var address: String
    /// The sender, the account and the list, whatever way out the newest issue
    /// names: many put a new link in every one.
    var subscription: String
    /// The person's account it comes to (`MailboxRef.accountKey`).
    var accountKey: String
    /// What that is called, only when the address writes to more than one:
    /// leaving ends the mail to one of them.
    var account: String?
    /// The list's own name, only when the address sends more than one.
    var list: String?
    /// What its mail calls its lists, to be searched.
    var listNames: [String] = []
    /// One entry for mail under several list names, so leaving may not end
    /// all of it.
    var hasSeveralLists = false
    /// It offers one click, but whether the sender itself does is not known,
    /// so `way` does not have it.
    var isUnconfirmed = false
    var count: Int
    var unread: Int
    var newest: Date
    var way: UnsubscribeWay
    /// Why the sender is never contacted, whatever its headers offer.
    var doubt: Doubt?

    enum Doubt: Sendable, Hashable {
        /// Some of its mail is in Junk: an answer tells a spammer that
        /// somebody reads this address.
        case inJunk
        /// The mail server's own check says the sender may not be who it
        /// claims to be.
        case failedChecks
    }
}

/// The newsletters in a set of messages: those whose headers name a way to
/// unsubscribe, one entry per sender and list, the busiest first.
struct NewsletterScan: Sendable {
    /// The newest messages looked at, and how far back.
    static let maximumMessages = 2_000
    static let months = 12
    /// Progress is told every so many messages.
    static let step = 50

    var newsletters: [Newsletter] = []
    /// Messages in the range, and how many of them were looked at (fewer when
    /// the person stopped it).
    var total = 0
    var checked = 0
    /// Of those, the ones whose text is not on this Mac.
    var missing = 0
    var oldest: Date?
    var isStopped: Bool { checked < total }

    /// `messages` newest first. Only mail to `junk.accounts` can be left with
    /// one click, and nobody in `junk.senders` is contacted, nor, as nobody can
    /// tell, in `junk.unsure`. `headers` reads
    /// one message's fields, nil when it is not on this Mac. Cancelling keeps
    /// what it has so far.
    static func run(over messages: [MailMessageSummary], junk: MailShelf.Junk,
                    accountNames: [String: String] = [:], now: Date = .now, headers: @Sendable (MailMessageSummary) async throws -> MailHeaders?,
                    progress: @Sendable (_ done: Int, _ total: Int) -> Void = { _, _ in }) async -> NewsletterScan {
        let start = Calendar.current.date(byAdding: .month, value: -months, to: now) ?? now
        let range = Array(messages.lazy.filter { !$0.isOutgoing && $0.date >= start }.prefix(maximumMessages))
        var scan = NewsletterScan()
        scan.total = range.count
        var found: [Found] = []
        for message in range {
            if Task.isCancelled { break }
            if scan.checked.isMultiple(of: step) { progress(scan.checked, scan.total) }
            // One message that cannot be read does not end the search.
            if let fields = try? await headers(message) {
                if fields["list-unsubscribe"] != nil {
                    let checks = SenderChecks(fields)
                    let allowsOneClick = junk.accounts.contains(message.mailbox.accountKey)
                        && !junk.unsure.contains(message.senderAddress.lowercased()) && checks.prove(
                        ["list-unsubscribe", "list-unsubscribe-post"], writtenBy: message.senderAddress)
                    if let way = UnsubscribeWay(headers: fields, allowsOneClick: allowsOneClick) {
                        found.append(Found(
                            message: message, list: ListName(fields), way: way,
                            isUnconfirmed: UnsubscribeWay(headers: fields, allowsOneClick: true) != way,
                            isProven: fields.all("list-unsubscribe").count == 1
                                && checks.prove(["list-unsubscribe"], writtenBy: message.senderAddress),
                            failedChecks: checks.haveFailed))
                    }
                }
            } else {
                scan.missing += 1
            }
            scan.checked += 1
            scan.oldest = message.date
        }
        scan.newsletters = group(found, junkSenders: junk.senders, accountNames: accountNames)
        return scan
    }

    private struct Found {
        var message: MailMessageSummary
        var list: ListName?
        var way: UnsubscribeWay
        var isUnconfirmed: Bool
        /// The sender itself named the way out.
        var isProven: Bool
        var failedChecks: Bool
    }

    /// `List-ID: Weekly tips <tips.shop.example>` (RFC 2919).
    struct ListName: Hashable {
        var id: String
        var label: String

        init?(_ headers: MailHeaders) {
            guard let field = headers["list-id"] else { return nil }
            let text = MailMessageParser.decodeHeader(field)
            let id = text.firstMatch(of: /<([^<>]+)>/).map { String($0.output.1) } ?? text
            self.id = id.filter { !$0.isWhitespace }.lowercased()
            guard !self.id.isEmpty else { return nil }
            let name = text.prefix { $0 != "<" }.trimmingCharacters(in: CharacterSet(charactersIn: "\" ").union(.whitespaces))
            label = name.isEmpty ? self.id : name
        }

        static func == (a: ListName, b: ListName) -> Bool { a.id == b.id }
        func hash(into hasher: inout Hasher) { hasher.combine(id) }
    }

    /// An address, and the person's account it writes to.
    private struct Sender: Hashable { var address, account: String }

    private static func group(_ found: [Found], junkSenders: Set<String>, accountNames: [String: String]) -> [Newsletter] {
        var newsletters: [Newsletter] = []
        let senders = Dictionary(grouping: found) {
            Sender(address: $0.message.senderAddress.lowercased(), account: $0.message.mailbox.accountKey)
        }
        let accounts = Dictionary(grouping: senders.keys, by: \.address).mapValues(\.count)
        for (sender, all) in senders where !sender.address.isEmpty {
            let address = sender.address
            // Anyone can write a sender's address: a forged mail must not
            // take the place of the real ones and their way out.
            let sound = all.filter { !$0.failedChecks }
            let sent = sound.isEmpty ? all : sound
            var lists = Dictionary(grouping: sent) { $0.list }
            // Some services give nearly every mailing a name of its own: that
            // is one sender, not a list per message.
            let isOne = lists.count > 3 && lists.values.count { $0.count == 1 } * 2 > lists.count
            if isOne { lists = [nil: sent] }
            for (list, messages) in lists {
                guard let newest = messages.max(by: { $0.message.date < $1.message.date }) else { continue }
                // The way out of the newest message that has the best one, as
                // links in old mail expire. One in a mail that may be forged
                // comes last.
                let recent = messages.sorted { $0.message.date > $1.message.date }
                let best = recent.first { if case .oneClick = $0.way { true } else { false } }
                    ?? recent.first(where: \.isProven) ?? newest
                newsletters.append(Newsletter(
                    id: id(sender, list: list, way: best.way), name: newest.message.senderName,
                    address: newest.message.senderAddress,
                    subscription: [address, sender.account, list?.id ?? ""].joined(separator: "\n"), accountKey: sender.account,
                    account: accounts[address, default: 1] > 1 ? accountNames[sender.account] ?? "another account" : nil,
                    list: lists.count > 1 ? list?.label : nil,
                    listNames: Array(Set(messages.compactMap(\.list).flatMap { [$0.label, $0.id] })),
                    hasSeveralLists: isOne, isUnconfirmed: best.isUnconfirmed, count: messages.count,
                    unread: messages.count { !$0.message.isRead }, newest: newest.message.date, way: best.way,
                    doubt: junkSenders.contains(address) ? .inJunk : sound.isEmpty ? .failedChecks : nil))
            }
        }
        return newsletters.sorted { ($1.count, $1.newest, $0.id) < ($0.count, $0.newest, $1.id) }
    }

    private static func id(_ sender: Sender, list: ListName?, way: UnsubscribeWay) -> String {
        let target = switch way {
        case .oneClick(let url): "1 \(url.absoluteString)"
        case .message(let to): "2 \(to)"
        case .page(let url): "3 \(url.absoluteString)"
        }
        let digest = SHA256.hash(data: Data([sender.address, sender.account, list?.id ?? "", target].joined(separator: "\n").utf8))
        return "n" + digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }
}
