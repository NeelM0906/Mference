import Foundation

/// One charge a mail tells of.
struct MailCharge: Sendable, Hashable {
    var sender: String
    var address: String
    var date: Date
    var money: MailMoney
    /// The mail speaks of a subscription, a plan or a renewal.
    var namesSubscription: Bool
    /// The periods it names ("annual plan").
    var periods: Set<ChargeCadence> = []
    /// The Mail account that received the receipt. Used only for grouping.
    var accountKey: String

    struct SenderKey: Hashable { var account, address: String }
    var senderKey: SenderKey { SenderKey(account: accountKey, address: address.lowercased()) }
}

/// Reads what was charged from one receipt. It never guesses: a mail whose
/// amount is not clear is counted as unclear, not added up.
enum ChargeReader {
    /// Whether the index line of a message looks like a receipt.
    static func looksLikeReceipt(subject: String, snippet: String) -> Bool {
        // A mail about money that did not leave, or has not yet.
        guard !has(notCharged, in: subject), !has(failed, in: snippet), !has(notPaid, in: subject), !has(notPaid, in: snippet)
        else { return false }
        return has(receipt, in: subject) || has(receipt, in: snippet)
    }

    /// What the mail says was charged; nil when it does not say one amount.
    static func money(subject: String, body: String) -> MailMoney? {
        // Far longer than any receipt: not worth a search that takes seconds.
        guard body.utf16.count <= longest else { return nil }
        // A sentence about the next payment says nothing about this one.
        let lines = sentenceEnd.stringByReplacingMatches(in: body, range: NSRange(body.startIndex..., in: body),
                                                         withTemplate: "$1\n").split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        // Whatever amount follows was asked for, came back or came in.
        guard !([subject] + lines).contains(where: { has(notPaid, in: $0) }) else { return nil }
        // A price in an advertisement is no charge: its footer can speak of
        // orders and bills too. So the subject has to name a payment, a
        // sentence has to say that one was made, or the word has to stand with
        // the amount.
        guard has(paid, in: subject) || has(wasPaid, in: subject) || lines.contains(where: { line in
            has(wasPaid, in: line)
                || (has(paid, in: line) || has(labels[0], in: line)) && MailMoney.all(in: line)?.isEmpty == false
        }) else { return nil }
        for (rank, label) in labels.enumerated() {
            var found: Set<MailMoney> = []
            var last = 0, isZero = false
            for (index, line) in lines.enumerated()
            where has(label, in: line) && !has(notTheTotal, in: line) && !has(failed, in: line) {
                guard var amounts = total(in: line) else { return nil }
                // A table often puts the amount alone on the line after its label.
                if amounts.isEmpty, let next = lines.dropFirst(index + 1).first {
                    let letters = next.filter(\.isLetter)
                    if letters.isEmpty || MailMoney.isCurrency(letters) { amounts = MailMoney.all(in: next) ?? [] }
                }
                // "Total after your trial: $9.99".
                if !amounts.isEmpty, has(ahead, in: line) { return nil }
                found.formUnion(amounts.filter { $0.amount > 0 })
                if !amounts.isEmpty { last = index }
                isZero = isZero || amounts.contains { $0.amount == 0 }
            }
            // Two totals: the mail does not say which one was charged.
            if found.count > 1 { return nil }
            if let one = found.first { return rank == 0 || isWhole(one, at: last, in: lines) ? one : nil }
            // "Total $0.00": nothing was charged.
            if isZero { return nil }
        }
        // A price without such a word may be what comes later.
        guard !lines.contains(where: { has(later, in: $0) }) else { return nil }
        var all: Set<MailMoney> = []
        for line in [subject] + lines {
            guard !has(failed, in: line), let amounts = MailMoney.all(in: line),
                  !amounts.contains(where: { $0.amount == 0 }) else { return nil }
            all.formUnion(amounts.filter { $0.amount > 0 })
        }
        return all.count == 1 ? all.first : nil
    }

    /// A total is no smaller than its parts, unless something came off above
    /// it. A larger amount says that the total of something else was read.
    private static func isWhole(_ total: MailMoney, at place: Int, in lines: [String]) -> Bool {
        let larger = lines.lastIndex { line in
            !has(notTheTotal, in: line) && (MailMoney.all(in: line) ?? []).contains {
                $0.currency == total.currency && $0.amount > total.amount
            }
        }
        return larger.map { $0 < place && lines.contains { has(discount, in: $0) } } ?? true
    }

    /// The amounts on a label's line without the tax they hold.
    private static func total(in line: String) -> [MailMoney]? {
        let text = NSMutableString(string: line)
        taxInBrackets.replaceMatches(in: text, range: NSRange(location: 0, length: text.length), withTemplate: " ")
        let rest = text as String
        if let tax = including.firstMatch(in: rest, range: NSRange(rest.startIndex..., in: rest)),
           let range = Range(tax.range, in: rest), let before = MailMoney.all(in: String(rest[..<range.lowerBound])),
           !before.isEmpty { return before }
        return MailMoney.all(in: rest)
    }

    /// The periods a mail names. "Annual plan, billed monthly" names two.
    static func periods(_ text: String) -> Set<ChargeCadence> {
        Set(periodWords.compactMap { has($0.words, in: text) ? $0.cadence : nil })
    }

    static func namesSubscription(_ text: String) -> Bool { has(subscription, in: text) }

    static let longest = 200_000

    /// Not after "incl. VAT".
    private static let sentenceEnd = compiled(#"(?<!\b(?:incl|excl|inkl|exkl|zzgl|no|nr))([.!?])\s+(?=[\p{Lu}\p{Sc}])"#, [])
    private static let receipt = words(#"receipts?|invoices?|payments?|paid|billing|bill|billed|charged|subscriptions?|renew(?:al|ed|s)?|membership|rechnung|quittung|zahlung|facture|reçu|paiement|recibo|factura|pago|ricevuta|fattura"#)
    /// A sentence that says a payment was made.
    private static let wasPaid = words(#"(?:was|were|been|have|has|you|we|['’]ve|successfully) (?:billed|charged|debited|renewed)|payments? (?:received|successful|succeeded|confirm(?:ed|ation)|completed?|processed|accepted|has been|was)|(?:thanks|thank you) for your (?:payment|order|purchase|donation)"#)
    /// Words of a payment, which a footer can hold too.
    private static let paid = words(#"receipts?|invoices?|bill|paid(?! (?:plans?|versions?|tiers?|subscriptions?|subscribers?|memberships?|members?|accounts?|features?|content))|(?:thanks|thank you) for your(?= (?:\p{Sc}|\d))|payments? of|your (?:payment|donation)|rechnung(?:snummer|sbetrag)?|quittung|beleg|bezahlt|abgebucht|zahlung(?:sbestätigung)?|facture|reçu|payée?|paiement|recibo|factura|pagado|pago|ricevuta|fattura|pagato|pagamento"#)
    /// A sentence that says a payment did not arrive, whatever words stand
    /// between, or that money came back or came in. Not "if you have not
    /// received your payment receipt".
    private static let notPaid: NSRegularExpression = {
        // An apostrophe belongs to the word: counted as either, a run of them takes seconds.
        let few = { (most: Int) in #"(?:[^\w'’]{1,3}[\p{L}'’]{1,20}){0,\#(most)}?[^\w'’]{1,3}"# }
        // "Your card has not been charged separately", "if it was not made by you".
        let harmless = "(?! (?:separately|again|twice|extra|by you)\\b)"
        let sum = #"(?:\p{Sc} ?\d|\d[\d.,]{0,12} ?(?:\p{Sc}|(?:usd|eur|gbp|cad|aud|chf)\b)|(?:usd|eur|gbp|cad|aud|chf) ?\d)"#
        let not = #"(?<!\byou (?:(?:have|had|did|do|can|could) )?)\b(?:not|\p{L}{2,6}n['’]t|cannot|(?:yet|unable|failed) to)"#
        let arrive = "(?:receive|process|take|charge|collect|complete)d?|taken|gone through|go through|cleared|successful|made|paid"
        return compiled("\(not)\(few(2))(?:\(arrive))\(few(3))(?:payment|card)\\b\(harmless)"
            + "|\\b(?:payment|card)\(few(3))\(not)\(few(2))(?:\(arrive))\\b\(harmless)"
            + "|\\b(?:has|have|had|was|were|is|are)(?: not|n['’]t)(?: yet)?(?: been)? (?:paid|charged|billed|debited|settled)\\b\(harmless)"
            + #"|(?<!\bbe )(?<!\bare not )(?<!\bnon-)(?<!\b(?:exchanged|returned|cancelled|canceled) or )\b(?:refunded|reversed|voided)\b|\brefund of (?:\p{Lu}{3} ?)?\W{0,3}\d"#
            + #"|\brefunds? (?:has|have|was|were)(?: been)? (?:issued|processed|sent|credited|completed|approved|made)\b|\b(?:issued|processed|sent) (?:you )?(?:a|your) (?:full |partial )?refund\b"#
            + #"|\b(?:unpaid(?!(?: (?:balance|amount))?\W{0,3}(?:\p{Lu}{3} ?)?0[.,]00)|charge ?back|credit (?:note|memo)|gutschrift|storniert(?! werden)|stornorechnung)\b"#
            + #"|\byou(?:['’]ve| have)?(?: just)? (?:received|got) (?:a |the |an? [a-z]{1,20} )?(?:payment|money|transfer)\b|\byou(?:['’]ve| have) been paid\b"#
            + #"|\b(?:sent|paid) you (?:a )?(?:payment|money|transfer|\#(sum))|(?<!\byou )(?<!\byou have )(?<!['’]ve )(?<!^successfully )(?<!\byou successfully )(?<!\byou have successfully )(?<!['’]ve successfully )\bpaid your (?:invoice|bill|request)\b"#
            + #"|\bhas (?:successfully )?paid (?:(?:your|the|an?) )?(?:invoice|bill)\b|\bpayment received from(?! (?:you|your)\b)"#
            + #"|\bno payment (?:(?:was|has been|yet) )?(?:received|made|taken)\b"#
            + #"|\bpayment (?:(?:has|was|of \S{1,20}) )?(?:failed|declined|rejected|unsuccessful)\b"#
            + #"|\bzahlung\#(few(4))(?:fehlgeschlagen|nicht (?:erhalten|eingegangen))\b"#
            + #"|\bpaiement\#(few(3))(?:échoué|refusé)\b|\bpas (?:encore )?reçu (?:votre|le|de) paiement\b"#
            + #"|\bpago\#(few(3))(?:rechazado|fallido)\b|\bno hemos recibido (?:su|tu|el) pago\b"#
            + #"|\bpagamento\#(few(3))(?:fallito|rifiutato)\b|\bnon abbiamo (?:ancora )?ricevuto il (?:tuo |suo )?pagamento\b"#)
    }()
    /// Money that did not leave.
    private static let failed = compiled(#"\b(?:refund(?:ed|s)?|declined|rejected|failed|failure|unsuccessful|unable to|could(?:n['’]t| not)|(?:did|was|were)(?:n['’]t| not)(?! (?:you|make|place|request|order|expect|authori[sz]e|recogni[sz]e|sign|buy|purchase))|not (?:completed|processed)|can(?:['’]t|not) (?:process|charge|take|complete)|(?:problem|issue|trouble) with|fehlgeschlagen|échoué|erstattung|reembolso|rimborso|remboursement)\b"#)
    /// Nor yet.
    private static let notCharged = compiled(failed.pattern + #"|\b(?:past due|overdue|due|unpaid|outstanding|on hold|avoir|payout|payslip|salary|returned|reversal|cash ?back|you(?:['’]ve| have)? received(?! (?:a|your|this) receipt)|(?:missed|late|awaiting|pending) payment|payment (?:pending|required)|(?:payment|billing) (?:problem|issue)|update your (?:payment|billing)|pay your (?:bill|invoice)|upcoming|will (?:be|renew)|renews|to renew|renewal notice|reminder|scheduled|is ready|trial|expir(?:es|ed|ing|y)|cancell?(?:ed|ation)|estimate|quote|action required|zahlungserinnerung|mahnung|rappel|sollecito|recordatorio)\b"#)
    private static let subscription = words(#"subscriptions?|renew(?:al|ed|s)?|membership|recurring|monthly|yearly|annual(?:ly)?|per (?:month|year)|abo|abonnement|suscripción|abbonamento"#)
    /// Best first: what was paid says more than a total.
    private static let labels = [
        words(#"amount (?:paid|charged)|you paid|(?:we|you were|card was|account was) charged|total (?:paid|charged)|payment of|bezahlt|montant payé|importe pagado"#),
        words(#"grand total|order total|total|amount(?: due)?|gesamt(?:betrag)?|summe|(?:rechnungs|end|zahl)?betrag|zu zahlen|montant|(?:net )?à payer|importe|a pagar|totale|da pagare"#),
    ]
    private static let tax = "tax|vat|gst|hst|pst|qst|mwst|ust|tva|iva|moms|btw"
    private static let notTheTotal = compiled(#"\b(?:sub-?total|zwischensumme|sous-total|saved|savings|discount|credit(?!(?:/debit| or debit)? ?cards?\b)|points|before|excl(?:uding|\.)?|balance|next|will|to[- ]date|this year|so far|previous(?:ly)?|already|deposit|bereits|anzahlung|déjà|acompte|già|netto|neto|ht|ex|net(?! à payer)|total (?:taxes|fees?|tips?|\#(tax)))\b|^(?:\#(tax))\b"#)
    private static let discount = words(#"discount|coupon|promo(?:tion)?|voucher|gift card|(?:store|account|promotional|referral) credit|credits? applied|rabatt|gutschein|remise|descuento|sconto"#)
    private static let ahead = words("after|trial|then|starting|begins")
    private static let later = words(#"after|trial|then|starting|begins|will|next|free|from|once|renews|changing|ab dem|danach|kostenlos|ensuite|prochain|gratuit|gratis|después|próximo|dopo|prossimo"#)
    private static let taxInBrackets = compiled(#"\([^()]{0,120}\b(?:\#(tax))\b[^()]{0,120}\)"#)
    private static let including = compiled(#"\b(?:incl(?:uding|udes|\.)?|inkl\.?|davon|dont|of which|di cui)(?=\W)"#)
    private static let periodWords: [(cadence: ChargeCadence, words: NSRegularExpression)] = [
        (.weekly, words(#"weekly|per week|every week|wöchentlich"#)),
        (.everyTwoWeeks, words(#"(?:every|per) (?:two|2) weeks|biweekly|fortnightly"#)),
        (.monthly, words(#"monthly|per month|every month|/ ?mo(?:nth)?|monatlich|mensuel(?:le)?|mensual|mensile"#)),
        (.quarterly, words(#"quarterly|every (?:three|3) months|vierteljährlich|trimestriel(?:le)?"#)),
        (.halfYearly, words(#"every (?:six|6) months|half-yearly|semi-annual(?:ly)?|halbjährlich"#)),
        (.yearly, words(#"yearly|annual(?:ly)?|per year|every year|12 months|jährlich|annuel(?:le)?|anual|annuale"#)),
    ]

    private static func words(_ pattern: String) -> NSRegularExpression { compiled("\\b(?:\(pattern))\\b") }

    /// Once, as a report asks thousands of times.
    static func compiled(_ pattern: String, _ options: NSRegularExpression.Options = .caseInsensitive) -> NSRegularExpression {
        do { return try NSRegularExpression(pattern: pattern, options: options) } catch {
            preconditionFailure("not a pattern: \(pattern)")
        }
    }

    private static func has(_ pattern: NSRegularExpression, in text: String) -> Bool {
        pattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }
}
