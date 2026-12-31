import Foundation

/// How often a charge comes back.
enum ChargeCadence: String, Sendable, Hashable, CaseIterable {
    case weekly, everyTwoWeeks, monthly, quarterly, halfYearly, yearly

    /// Days between two charges. A month is 28 to 31 days, give or take what
    /// a weekend or a late mail adds.
    var days: ClosedRange<Double> {
        switch self {
        case .weekly: 6...8
        case .everyTwoWeeks: 13...15
        case .monthly: 26...35
        case .quarterly: 85...97
        case .halfYearly: 176...189
        case .yearly: 355...376
        }
    }

    /// Whether `next` comes when it is due after `charge`, or `turns` later.
    func fits(_ charge: MailCharge, _ next: MailCharge, turns: Double = 1) -> Bool {
        let gap = next.date.timeIntervalSince(charge.date) / 86_400
        return (days.lowerBound * turns...days.upperBound * turns).contains(gap)
    }

    var perYear: Int {
        switch self {
        case .weekly: 52
        case .everyTwoWeeks: 26
        case .monthly: 12
        case .quarterly: 4
        case .halfYearly: 2
        case .yearly: 1
        }
    }

    var words: String {
        switch self {
        case .weekly: "every week"
        case .everyTwoWeeks: "every two weeks"
        case .monthly: "every month"
        case .quarterly: "every three months"
        case .halfYearly: "every six months"
        case .yearly: "every year"
        }
    }
}

/// Charges from one sender that come back.
struct RecurringCharge: Sendable, Hashable {
    /// Oldest first.
    var charges: [MailCharge]
    var cadence: ChargeCadence

    var latest: MailCharge { charges[charges.count - 1] }
    var currency: String { latest.money.currency }
    /// What the mails add up to.
    var total: Decimal { charges.reduce(0) { $0 + $1.money.amount } }
    /// The price before the latest one, if it changed once.
    var amounts: [Decimal] {
        charges.reduce(into: []) { if $0.last != $1.money.amount { $0.append($1.money.amount) } }
    }

    /// Nothing came when the next one was due, with half a turn to spare.
    /// That does not say why.
    func isOverdue(at now: Date) -> Bool {
        now.timeIntervalSince(latest.date) / 86_400 > cadence.days.upperBound * 1.5
    }
}

enum RecurringCharges {
    /// The charges that come back, the costliest a year first. Three in a
    /// rhythm, or two when the mail itself speaks of a subscription: two
    /// equal purchases a month apart are not one.
    static func find(in charges: [MailCharge]) -> [RecurringCharge] {
        struct Group: Hashable { var sender: MailCharge.SenderKey, currency: String }
        var found: [RecurringCharge] = []
        for sent in Dictionary(grouping: charges, by: { Group(sender: $0.senderKey, currency: $0.money.currency) }).values {
            found += series(in: withoutCopies(sent))
        }
        return found.sorted { a, b in
            let (x, y) = (yearly(a), yearly(b))
            return x == y ? (a.latest.address, a.latest.money.amount) < (b.latest.address, b.latest.money.amount) : x > y
        }
    }

    /// At its latest price.
    static func yearly(_ charge: RecurringCharge) -> Decimal {
        charge.latest.money.amount * Decimal(charge.cadence.perYear)
    }

    /// Two senders that tell of the same amounts on the same days, such as a
    /// shop and the service it takes payments with. A mail or two of one of
    /// them may be missing.
    static func mayBeOne(_ a: RecurringCharge, _ b: RecurringCharge) -> Bool {
        guard a.latest.accountKey == b.latest.accountKey else { return false }
        let (few, many) = a.charges.count <= b.charges.count ? (a.charges, b.charges) : (b.charges, a.charges)
        return a.latest.address.lowercased() != b.latest.address.lowercased() && many.count - few.count <= max(1, many.count / 4)
            && few.allSatisfy { one in
                many.contains { one.money.mayBe($0.money) && abs(one.date.timeIntervalSince($0.date)) < 2 * 86_400 }
            }
    }

    static func isCopy(_ a: MailCharge, of b: MailCharge) -> Bool {
        a.money == b.money && a.senderKey == b.senderKey && abs(a.date.timeIntervalSince(b.date)) < 86_400
    }

    /// A receipt and an invoice for the same charge on the same day are one.
    private static func withoutCopies(_ charges: [MailCharge]) -> [MailCharge] {
        var kept: [MailCharge] = []
        for charge in charges.sorted(by: { $0.date < $1.date }) {
            guard let same = kept.firstIndex(where: { isCopy(charge, of: $0) }) else { kept.append(charge); continue }
            // Either of them may be the one that names the plan.
            kept[same].namesSubscription = kept[same].namesSubscription || charge.namesSubscription
            kept[same].periods.formUnion(charge.periods)
        }
        return kept
    }

    private static func series(in charges: [MailCharge]) -> [RecurringCharge] {
        var found: [RecurringCharge] = []
        var rest: [MailCharge] = []
        // One price at a time: a sender may charge for two things.
        for same in Dictionary(grouping: charges, by: \.money.amount).values {
            // Half of them at least, or a daily coffee would have a weekly
            // rhythm. Half: an invoice for each payment.
            guard let one = longest(in: same), one.charges.count * 2 >= same.count else { rest += same; continue }
            found.append(one)
            rest += same.filter { !one.charges.contains($0) }
        }
        found.sort { ($0.charges[0].date, $0.latest.money.amount) < ($1.charges[0].date, $1.latest.money.amount) }
        // A price that changed goes on where the old one stopped, when only
        // one can.
        var joined = found
        for next in found {
            let before = found.filter { follows($0, next) }
            guard before.count == 1, found.count(where: { follows(before[0], $0) }) == 1,
                  let from = joined.firstIndex(where: { $0.charges.contains(next.charges[0]) }),
                  let to = joined.firstIndex(where: { $0.charges.contains(before[0].charges[0]) }) else { continue }
            joined[to].charges += joined[from].charges
            joined.remove(at: from)
        }
        for charge in rest.sorted(by: { $0.date < $1.date }) {
            // Two could have changed: nobody knows which.
            let places = joined.indices.compactMap { index in place(for: charge, in: joined[index]).map { (index, $0) } }
            guard places.count == 1 else { continue }
            joined[places[0].0].charges.insert(charge, at: places[0].1)
        }
        // The same sender every month, never the same amount (a power bill).
        if joined.isEmpty, let one = longest(in: rest), one.charges.count == rest.count { joined.append(one) }
        return joined
    }

    /// Where a charge of a similar amount goes: into a gap one charge wide, or
    /// after the latest one when its mail speaks of a subscription or the
    /// price is the latest.
    private static func place(for charge: MailCharge, in series: RecurringCharge) -> Int? {
        let after = series.charges.lastIndex { $0.date < charge.date }
        guard let after, series.cadence.fits(series.charges[after], charge) else { return nil }
        let old = series.charges[after].money.amount
        guard charge.money.amount <= old * 2, charge.money.amount * 2 >= old else { return nil }
        guard after + 1 < series.charges.count else {
            return charge.namesSubscription || charge.money == series.latest.money ? after + 1 : nil
        }
        return series.cadence.fits(charge, series.charges[after + 1]) ? after + 1 : nil
    }

    /// The longest run of charges in one rhythm, with at most one in four
    /// missing (a receipt that was deleted): three or more, or two that are
    /// all there is, when the mails speak of a subscription and name no other
    /// period.
    private static func longest(in charges: [MailCharge]) -> RecurringCharge? {
        let charges = charges.sorted { $0.date < $1.date }
        var best: RecurringCharge?
        for cadence in ChargeCadence.allCases {
            for start in charges.indices {
                var run = [charges[start]], missing = 0
                for next in charges[(start + 1)...] {
                    if cadence.fits(run[run.count - 1], next) {
                        run.append(next)
                    } else if cadence.fits(run[run.count - 1], next, turns: 2) {
                        run.append(next)
                        missing += 1
                    }
                }
                let isRhythm = run.count >= 3 || run.count == 2 && charges.count == 2 && run.allSatisfy {
                    $0.namesSubscription && ($0.periods.isEmpty || $0.periods.contains(cadence))
                }
                if isRhythm, missing * 4 < run.count, run.count > best?.charges.count ?? 0 {
                    best = RecurringCharge(charges: run, cadence: cadence)
                }
            }
        }
        return best
    }

    private static func follows(_ old: RecurringCharge, _ new: RecurringCharge) -> Bool {
        old.cadence == new.cadence && old.cadence.fits(old.latest, new.charges[0])
    }
}
