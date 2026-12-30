import Foundation

/// The charges that come back, as the person's receipts tell it. It knows
/// what was mailed, nothing else: not what a bank paid, and not whether a
/// subscription still runs.
struct ChargeReport: Sendable {
    /// Two years and a month, so that a yearly charge is seen twice.
    static let months = 25
    /// Receipts read, the newest first.
    static let maximumReceipts = 500
    static let step = 10
    /// Charges listed, and single ones that may come back.
    static let listed = 40
    static let listedOnce = 10

    var recurring: [RecurringCharge] = []
    /// Seen once, in a mail that speaks of a subscription.
    var once: [MailCharge] = []
    var checked = 0
    var total = 0
    /// Receipts with no clear amount, and ones without a text that is on this
    /// Mac and certain to be theirs.
    var unclear = 0
    var missing = 0
    /// Ones that failed the mail server's own check of who sent them.
    var forged = 0
    /// Ones with an amount that is in none of the lists.
    var others = 0
    var since: Date
    var now: Date
    /// More receipts, or older mail, than were looked at.
    var isCutShort = false

    /// `messages` newest first. Cancelling keeps what was read so far.
    /// `areTheirs`: asked once, after the reading, which texts were their own.
    static func read(_ listing: MailShelf.Listing, now: Date, body: @Sendable (MailMessageSummary) async throws -> MailBody,
                     areTheirs: @Sendable ([MailMessageSummary]) async -> [Bool] = { $0.map { _ in true } },
                     progress: @Sendable (_ done: Int, _ total: Int) -> Void = { _, _ in }) async -> ChargeReport {
        let start = Calendar.current.date(byAdding: .month, value: -months, to: now) ?? now
        let receipts = listing.messages.filter {
            !$0.isOutgoing && $0.date >= start && ChargeReader.looksLikeReceipt(subject: $0.subject, snippet: $0.snippet)
        }
        var report = ChargeReport(total: min(receipts.count, maximumReceipts), since: start, now: now)
        if receipts.count > maximumReceipts {
            report.since = receipts[maximumReceipts - 1].date
            report.isCutShort = true
        } else if let since = listing.since, since > start {
            report.since = since
            report.isCutShort = true
        }
        var texts: [(message: MailMessageSummary, charge: MailCharge?)] = []
        for message in receipts.prefix(maximumReceipts) {
            if Task.isCancelled { break }
            if report.checked.isMultiple(of: step) { progress(report.checked, report.total) }
            do {
                let text = try await body(message).text
                texts.append((message, ChargeReader.money(subject: message.subject, body: text).map {
                    MailCharge(sender: message.senderName, address: message.senderAddress, date: message.date, money: $0,
                               namesSubscription: ChargeReader.namesSubscription(message.subject + "\n" + text),
                               periods: ChargeReader.periods(message.subject + "\n" + text), accountKey: message.mailbox.accountKey)
                }))
            } catch is MailShelf.Forged {
                report.forged += 1
            } catch {
                if Task.isCancelled { break }
                report.missing += 1
            }
            report.checked += 1
        }
        let theirs = zip(texts, await areTheirs(texts.map(\.message))).filter(\.1).map(\.0)
        let charges = theirs.compactMap(\.charge)
        report.missing += texts.count - theirs.count
        report.unclear = theirs.count - charges.count
        report.recurring = RecurringCharges.find(in: charges)
        let counted = Set(report.recurring.flatMap(\.charges))
        let again = Dictionary(grouping: charges, by: \.senderKey)
        report.once = charges.filter {
            $0.namesSubscription && !counted.contains($0) && again[$0.senderKey]?.count == 1
        }
        let named = Set(report.once)
        report.others = charges.count { charge in
            !counted.contains(charge) && !named.contains(charge)
                && !counted.contains { RecurringCharges.isCopy(charge, of: $0) }
        }
        return report
    }

    // MARK: What the model reads

    var text: String {
        var heading = recurring.isEmpty ? "No charge that comes back was found"
            : "\(MailText.count(recurring.count, "charge")) that \(recurring.count == 1 ? "comes" : "come") back"
        heading += " in \(MailText.count(checked, "receipt")) since \(MailText.day(since)). This is what the person's "
            + "mail shows. It was not checked with a bank, and it does not show whether a subscription still runs "
            + "or was cancelled: say so. Only mail that looks like a receipt was read; Junk, Trash and Drafts were not read."
        if checked < total { heading += " Stopped after \(checked) of \(total) receipts, so this is not complete." }
        if isCutShort { heading += " Older receipts were not read." }
        if unclear > 0 { heading += " \(MailText.count(unclear, "receipt")) gave no clear amount and \(isAre(unclear)) not counted." }
        if missing > 0 { heading += " \(MailText.count(missing, "receipt")) could not be read (not on this Mac, or changed meanwhile) and \(isAre(missing)) not counted." }
        if forged > 0 {
            heading += " \(MailText.count(forged, "receipt")) may be forged (failed the mail server's checks) and \(isAre(forged)) not counted."
        }
        if others > 0 {
            heading += " \(MailText.count(others, "more receipt")) \(others == 1 ? "has" : "have") an amount but no rhythm, and "
                + "\(isAre(others)) not in the list or the sums."
        }

        var lines = recurring.prefix(Self.listed).map(line)
        if recurring.count > Self.listed { lines.append("(\(recurring.count - Self.listed) smaller ones are not listed.)") }
        if !once.isEmpty {
            lines += ["", "Seen once, may come back, not in the totals:"] + once.prefix(Self.listedOnce).map {
                "- \(MailText.person(name: $0.sender, address: $0.address)): \($0.money.text) on \(MailText.day($0.date))."
            }
            if once.count > Self.listedOnce { lines.append("(\(once.count - Self.listedOnce) more are not listed.)") }
        }
        guard !lines.isEmpty else { return heading }
        var parts = [heading, MailText.fenced(lines)]
        if !recurring.isEmpty {
            // One charge that two senders tell of is one charge: the one with
            // more receipts, or else the first, counts.
            let single = recurring.enumerated().filter { index, charge in
                !recurring.enumerated().contains { other, twin in
                    RecurringCharges.mayBeOne(twin, charge) && (twin.charges.count, -other) > (charge.charges.count, -index)
                }
            }.map(\.element)
            parts.append("Seen in these receipts: \(Self.sums(single) { $0.total }).")
            if single.count < recurring.count { parts.append("Charges that may be told twice are counted once.") }
            for sign in Set(single.map(\.currency)).sorted() where sign == "$" || sign == "¥" {
                if Set(single.filter { $0.currency == sign }.map { $0.latest.address.lowercased() }).count > 1 {
                    parts.append("\"\(sign)\" can stand for different \(sign == "$" ? "dollars" : "currencies"), so its sums are "
                        + "right only if every sender means the same one: say so.")
                }
            }
            let current = single.filter { !$0.isOverdue(at: now) }
            if !current.isEmpty {
                parts.append("If those with a recent receipt go on at their latest price: "
                    + "\(Self.sums(current, RecurringCharges.yearly)) a year.")
            }
        }
        return parts.joined(separator: "\n")
    }

    private func isAre(_ number: Int) -> String { number == 1 ? "is" : "are" }

    private func line(_ charge: RecurringCharge) -> String {
        let latest = charge.latest, amounts = charge.amounts
        var text = "- \(MailText.person(name: latest.sender, address: latest.address)): \(latest.money.text) "
            + charge.cadence.words
        if amounts.count == 2 {
            text += ", before that \(MailMoney(currency: charge.currency, amount: amounts[0]).text)"
        } else if amounts.count > 2 {
            text += ", the amount changes"
        }
        text += ". \(MailText.count(charge.charges.count, "receipt")) from \(MailText.day(charge.charges[0].date)) to "
            + "\(MailText.day(latest.date)), \(MailMoney(currency: charge.currency, amount: charge.total).text) in all."
        if charge.isOverdue(at: now) { text += " No clear receipt since, though another was due." }
        if let twin = recurring.first(where: { $0 != charge && RecurringCharges.mayBeOne($0, charge) }) {
            text += " Same amounts and days as \(MailText.line(twin.latest.address)): this may be one charge told twice."
        }
        return text
    }

    /// "143.88 USD and 59.94 EUR": one sum per currency, never mixed.
    static func sums(_ charges: [RecurringCharge], _ amount: (RecurringCharge) -> Decimal) -> String {
        let byCurrency = Dictionary(grouping: charges, by: \.currency)
            .mapValues { $0.reduce(Decimal(0)) { $0 + amount($1) } }
        return byCurrency.sorted { ($1.value, $0.key) < ($0.value, $1.key) }
            .map { MailMoney(currency: $0.key, amount: $0.value).text }.formatted(.list(type: .and).locale(Locale(identifier: "en_US")))
    }
}
