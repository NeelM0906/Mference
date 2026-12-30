import Foundation
@testable import MferenceAppCore
import Testing

/// `list_recurring_charges`: what is read from a receipt, which charges come
/// back, and totals that match a hand-made mailbox to the cent.
@MainActor
@Suite struct MailChargesTests {
    nonisolated static let now = MailToolsTests.noon

    static func money(_ text: String) -> [String]? { MailMoney.all(in: text)?.map(\.text) }

    static func charges(_ sender: String, _ amount: String, _ currency: String, daysAgo: [Double],
                        subscription: Bool = false) -> [MailCharge] {
        daysAgo.map { MailCharge(sender: sender, address: "\(sender.lowercased())@example.com",
                                 date: now.addingTimeInterval(-$0 * 86_400),
                                 money: MailMoney(currency: currency, amount: Decimal(string: amount)!),
                                 namesSubscription: subscription, accountKey: MailToolsTests.account) }
    }

    // MARK: Amounts

    @Test func readsAmountsAsTheyAreWritten() {
        #expect(Self.money("Total$12.99") == ["$12.99"])
        #expect(Self.money("US$12.99, $1,299.00 USD") == ["12.99 USD", "1,299.00 USD"])
        #expect(Self.money("9,99 € or €9,99") == ["9.99 EUR", "9.99 EUR"])
        #expect(Self.money("1.299,00 EUR") == ["1,299.00 EUR"])
        #expect(Self.money("CA$5.00 and £7") == ["5.00 CAD", "7.00 GBP"])
        #expect(Self.money("¥1,200") == ["¥1,200"])
        #expect(Self.money("Order 12345 of 2026-12-24, 3 items, v1.2.3") == [], "a number alone is not money")
        #expect(Self.money("Item A7 EUR, version 1.2.30 EUR") == [], "nor is the end of something else")
        #expect(Self.money("12/01/2026 USD 10.00") == ["10.00 USD"], "nor the end of a date")
        #expect(Self.money("-$5.00 and -5.00 EUR") == [], "what comes off is no charge")
        #expect(Self.money("7 USD 10.00") == nil, "the currency could belong to either")
        #expect(Self.money("NT$300") == nil, "a dollar nobody here knows")
        #expect(Self.money("USD 10.00 EUR 9.20") == nil, "or to the next one")
        #expect(Self.money("€10.00 USD 11.00") == nil)
        #expect(Self.money("$10.00 USD") == ["10.00 USD"] && Self.money("¥900 JPY") == ["900 JPY"] && Self.money("₩9,900 KRW") == ["9,900 KRW"])
        #expect(Self.money("€8.40 €10.00") == ["8.40 EUR", "10.00 EUR"])
    }

    /// Anyone can send a mail, and nothing stops a search inside one.
    @Test func hostileTextIsReadInNoTime() {
        // This thread's computing time: a busy Mac does not count.
        for piece in ["111 ", "1,111", "$1.1", "(incl. ", "total ", "paid $", "A. ", "not ", "payment ", "payment not a ", "not a a ",
                      "not ''''''''", "zahlung " + String(repeating: "'", count: 95), "payment " + String(repeating: "’", count: 95)] {
            let start = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            _ = ChargeReader.money(subject: "Your receipt", body: String(repeating: piece, count: 100_000 / piece.count))
            #expect(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - start < 3_000_000_000, "\(piece.prefix(16))")
        }
        let receipt = "Total $9.99\n"
        #expect(ChargeReader.money(subject: "Your receipt", body: receipt)?.text == "$9.99")
        #expect(ChargeReader.money(subject: "Your receipt", body: receipt + String(repeating: "a ", count: 100_000)) == nil)
    }

    @Test(arguments: [
        ("Plan $10.00\nSubtotal $10.00\nTax $0.80\nTotal $10.80\nAmount paid $10.80", "$10.80"),
        ("Total\n€9,99\nTax €1,60", "9.99 EUR"),
        ("Total excl. VAT €8.40\nVAT €1.60\nTotal (incl. VAT) €10.00\nTotal VAT €1.60", "10.00 EUR"),
        ("Your card was charged 12.00 USD. Next payment 13.00 USD on 1 May.", "12.00 USD"),
        ("Amount due $0.00\nTotal $42.10", "$42.10"), ("Total $42.10\nAmount due $0.00", "$42.10"),
        ("You paid $30.00\nOrder total $50.00", "$30.00"),
        ("Thank you for your 5.00 EUR", "5.00 EUR"),
        // Two amounts and no word on which was paid: not guessed.
        ("Thanks. $5.00 for coffee and $3.00 for cake", nil),
        ("Thank you for your order.", nil),
        // The tax in the total is not the total.
        ("Total £11.99 (including £2.00 VAT)", "11.99 GBP"), ("Total: $10.80 (incl. $0.80 tax)", "$10.80"),
        ("Gesamtbetrag 11,90 € (inkl. 1,90 € MwSt.)", "11.90 EUR"), ("Total $10.80 incl. $0.80 tax", "$10.80"),
        ("Total $11.00\nTotal GST $1.00", "$11.00"), ("Total incl. VAT €10.00\nShipping €2.00", "10.00 EUR"),
        ("Total £11.99 (£2.00 VAT)", "11.99 GBP"),
        // The next line is another matter.
        ("Paid on 1 December 2026\nSubtotal $10.00\nTax $0.80\nTotal $10.80", "$10.80"),
        ("Status: Paid\nPro plan $10.00\nTax $0.80\nTotal $10.80", "$10.80"),
        ("Total\nPro plan $10.00\nTax $0.80\nAmount due $10.80", "$10.80"),
        ("Amount paid $10.00\nTotal paid to date $120.00", "$10.00"),
        // Two totals: nobody says which one was charged.
        ("Total $10.00\nTotal $14.00", nil), ("Total $10.00 or $14.00", nil),
        ("You paid $10.00\nAmount paid $14.00", nil),
        ("We couldn’t take your payment of $9.99", nil),
        // Asked for, not paid: what the next line says is no charge.
        ("We haven't received your payment.\nTotal $9.99", nil), ("Your payment hasn’t gone through.\nAmount $9.99", nil),
        ("Hello,\nno payment was received. Please pay soon.\nTotal $9.99", nil), ("Your payment failed.\nTotal $9.99", nil),
        ("If payment is not received by 5 May, your plan ends.\nTotal $9.99", nil),
        ("Wir haben Ihre Zahlung nicht erhalten.\nBetrag 9,99 €", nil),
        ("Nous n’avons pas reçu votre paiement.\nTotal 9,99 €", nil),
        // Came in, came back, or is still open.
        ("Priya Raman sent you a payment of $1,200.00", nil), ("Acme Corp paid your invoice.\nAmount paid $2,000.00", nil),
        ("You received a payment.\nAmount $1,200.00", nil), ("Refunded $9.99\nTotal $9.99", nil), ("Credit note 5\nTotal €99.00", nil),
        ("Invoice total $99.00\nThis invoice is unpaid.", nil), ("Your payment was reversed.\nTotal $9.99", nil),
        ("Total $9.99\nWe sent you this email because you bought something.\nAn order can be refunded within 14 days.", "$9.99"),
        ("You paid your invoice.\nTotal $9.99", "$9.99"),
        // Paid, with a remark that sounds a little like it.
        ("Total $9.99\nIf you have not received your payment receipt within a day, write to us.", "$9.99"),
        ("Total $9.99\nYour card has not been charged separately for tax.", "$9.99"),
        ("Total $9.99\nIf you did not make this payment, write to us.", "$9.99"),
        ("Your payment was received.\nTotal $9.99\nWe do not store your card.", "$9.99"),
        // Not paid, came back or came in, in other words.
        ("Your invoice has not been paid.\nTotal $9.99", nil), ("Your subscription hasn’t been charged.\nTotal $9.99", nil),
        ("A refund has been issued.\nTotal $9.99", nil), ("We have issued a refund.\nTotal $9.99", nil),
        ("Acme Corp has paid invoice 123.\nTotal $2,000.00", nil), ("Rent payment received from Priya Raman\nAmount $1,200.00", nil),
        ("Priya sent you $20.00", nil),
        // Ordinary footers of a receipt.
        ("Total $9.99\nIf this payment was not made by you, write to us.", "$9.99"),
        ("Total $9.99\nItems can be exchanged or refunded within 30 days.", "$9.99"),
        ("Total $9.99\nPurchases are not refunded.", "$9.99"),
        ("Total $9.99\nUnpaid balance: $0.00", "$9.99"), ("You have successfully paid your bill.\nTotal $9.99", "$9.99"),
        ("Total $9.99\nWe will not charge your card again.", "$9.99"), ("Total $9.99\nWe sent you 2 tickets.", "$9.99"),
        ("Rechnungsbetrag 9,99 €\nDie Buchung kann storniert werden.", "9.99 EUR"),
        // Before tax, in the words of several countries.
        ("Summe netto 10,00 €\nzzgl. 19% MwSt 1,90 €\nRechnungsbetrag 11,90 €", "11.90 EUR"),
        ("Total HT 10,00 €\nTVA 20% 2,00 €\nNet à payer 12,00 €", "12.00 EUR"),
        ("Importe neto 10,00 €\nIVA 2,10 €\nA pagar 12,10 €", "12.10 EUR"),
        // Paid, but not all of it, or not this time.
        ("Total $10.80\nSales tax paid $0.80", "$10.80"), ("Total $15.99\nShipping paid $5.00", "$15.99"),
        ("Deposit already paid $50.00\nTotal $20.00", "$20.00"), ("Donation $50.00\nYear-to-date total $600.00", nil),
        ("Amount paid $0.00\nTotal $10.80", nil),
        // A table read by its columns, and a total with a discount.
        ("Subtotal\nTax\nTotal\n$10.00\n$0.80\n$10.80", nil), ("Plan $20.00\nDiscount -$5.00\nTotal $15.00", "$15.00"),
        // A price, not a charge.
        ("Trial period: 1 week\nFree for 1 week, then $9.99/month", nil), ("After your trial you pay $9.99 a month.", nil),
        ("Starting 1 February, your plan costs $15.49 per month.", nil),
        ("A payment of $9.99 will be taken on 5 December.", nil), ("Your plan begins on 5 January.\n$9.99 per month", nil),
        ("Total after your trial: $9.99 per month", nil), ("Amount due after trial: $9.99", nil),
        ("Total $0.00\nPremium $9.99 per month", nil), ("Due today $0.00\nPremium $9.99 per month", nil),
        ("Total $10.00\nTax $0.80\nTotal after tax $10.80", nil),
        // The total of a part, beside a larger amount.
        ("Plan $60.00\nTotal taxes and fees $12.40\nCredit card ending 4242 $72.40", nil),
        ("Subtotal\nTax\nTotal\n$10.00\n$0.80\n$10.80\nCredit card ending 4242", nil),
        ("Fare $20.00\nTotal tip $3.00\nCharged to credit/debit card $23.00", nil),
        ("Discount -$2.00\nTotal tip $3.00\nVisa $21.00", nil), ("A service fee of $1.50 was charged.\nTotal $20.00", "$20.00"),
        ("Your card was charged $20.00", "$20.00"),
        ("Amount $12.40\nCredit card ending 4242 $72.40", nil), ("Credit card ending 4242 $72.40\nAmount $12.40", nil),
        ("Amount $3.00\nCharged to credit/debit card $23.00", nil), ("Plan $60.00\nAmount $12.40", nil),
        ("Coupon -$5.00\nAmount $12.40\nVisa $67.40", nil),
        ("Plan $60.00\nPromo -$5.00\nTotal taxes and fees $12.40\nBalance due $67.40", nil),
        ("Total credit $5.00\nTotal $15.00", "$15.00"), ("Paid by credit card\nTotal $15.00", "$15.00"),
        ("Bereits bezahlt 50,00 €\nRechnungsbetrag 150,00 €", "150.00 EUR"),
        ("Total (ex VAT) £10.00\nVAT £2.00\nBalance paid £12.00", nil),
    ] as [(String, String?)])
    func readsWhatWasCharged(body: String, amount: String?) {
        #expect(ChargeReader.money(subject: "Your receipt", body: body)?.text == amount)
    }

    /// The words of a subscription, but nothing that was paid.
    @Test func anAdvertisementIsNoCharge() {
        for (subject, body) in [("Membership sale", "Membership $29.99 per month. Join now."),
                                ("Renew and save", "Our paid plan: $5.00 a month"),
                                ("Your subscription, upgraded", "Total value $99.00"),
                                // A footer that speaks of orders and bills.
                                ("Winter sale", "Everything from $15.00\nQuestions about your order? Write to us."),
                                ("New plans", "Premium $15.00\nThank you for your interest."),
                                ("Join us", "Premium $15.00\nJoin 5,000 paid subscribers."),
                                ("Save on energy", "Plans from $15.00\nLower your bills today."),
                                ("Try our app", "Send invoices in seconds. $15.00 per month.")] {
            #expect(ChargeReader.money(subject: subject, body: body) == nil, "\(subject)")
        }
        #expect(ChargeReader.money(subject: "Your subscription was renewed", body: "Premium $9.99")?.text == "$9.99")
        #expect(ChargeReader.money(subject: "Premium", body: "Amount paid $9.99")?.text == "$9.99")
        #expect(ChargeReader.money(subject: "Your invoice has not been paid", body: "Total $9.99") == nil)
        #expect(ChargeReader.money(subject: "Premium", body: "Thank you for your payment. Total $9.99")?.text == "$9.99")
    }

    @Test func aMailAboutMoneyThatDidNotLeaveIsNoReceipt() {
        for subject in ["Your receipt from Skyline", "Invoice 123", "Payment received", "Ihre Rechnung"] {
            #expect(ChargeReader.looksLikeReceipt(subject: subject, snippet: ""))
        }
        for subject in ["Payment failed", "Your refund", "Your subscription will renew soon", "Your invoice is overdue",
                        "Your free trial receipt", "Your annual plan renews on 15 January", "Your membership is about to renew",
                        "Renewal notice", "We couldn't process your payment", "We couldn’t process your payment",
                        "Problem with your payment", "Your payment didn't go through", "Your bill is ready",
                        "Payment due 5 December", "Your payment is scheduled", "Zahlungserinnerung zur Rechnung 5"] {
            #expect(!ChargeReader.looksLikeReceipt(subject: subject, snippet: "payment"))
        }
        #expect(ChargeReader.looksLikeReceipt(subject: "Thank you", snippet: "Your payment of $5"))
        #expect(!ChargeReader.looksLikeReceipt(subject: "Lunch?", snippet: "See you there"))
        for snippet in ["We could not charge your card.", "We haven’t received your payment of $50.00.", "Your payment was rejected."] {
            #expect(!ChargeReader.looksLikeReceipt(subject: "Your subscription", snippet: snippet))
        }
        #expect(ChargeReader.looksLikeReceipt(subject: "Your subscription was renewed", snippet: "It will renew on 1 May."))
        for harmless in ["If you did not make this purchase, write to us.", "If this wasn’t you, write to us.",
                         "If you have not received your order, or to update your payment details, write to us."] {
            #expect(ChargeReader.looksLikeReceipt(subject: "Your receipt", snippet: harmless))
        }
        for subject in ["We were not able to process your payment", "We weren't able to charge your card for your subscription",
                        "We didn’t receive your payment", "Your payment was not received", "Payment not completed",
                        "We haven't received your payment", "We have not received your payment",
                        "Your payment has not been received", "Payment problem", "Billing issue", "Your payment was rejected",
                        "Missed payment", "Unpaid invoice 5", "Outstanding invoice", "Update your payment information",
                        "Your payment is on hold", "Pay your bill", "We haven't received payment for invoice 5",
                        "We haven't received your latest payment", "We've not received your payment", "Late payment: invoice 5",
                        "Your payment hasn't gone through", "We have yet to receive your payment", "No payment received",
                        "Awaiting payment", "Payment pending", "You received a payment", "You've been paid",
                        "Credit note for invoice 123", "Gutschrift zur Rechnung 123", "Your payment was reversed", "Your payout is here"] {
            #expect(!ChargeReader.looksLikeReceipt(subject: subject, snippet: "Your invoice"), "\(subject)")
        }
        for subject in ["We have received your payment", "Receipt for your payment", "Thanks for paying your bill"] {
            #expect(ChargeReader.looksLikeReceipt(subject: subject, snippet: "If you have not received your payment receipt, write to us."),
                    "\(subject)")
        }
    }

    // MARK: What comes back

    @Test func findsRhythms() {
        func found(_ charges: [MailCharge]) -> [String] {
            RecurringCharges.find(in: charges).map { "\($0.cadence) \($0.charges.count) \($0.total)" }
        }
        #expect(found(Self.charges("A", "9.99", "USD", daysAgo: [91, 61, 30, 0])) == ["monthly 4 39.96"])
        #expect(found(Self.charges("A", "4.50", "GBP", daysAgo: [21, 14, 7, 0])) == ["weekly 4 18"])
        #expect(found(Self.charges("A", "99.00", "EUR", daysAgo: [365, 0], subscription: true)) == ["yearly 2 198"])
        #expect(found(Self.charges("A", "9.99", "USD", daysAgo: [150, 120, 60, 30, 0])) == ["monthly 5 49.95"],
                "one receipt was deleted")
        #expect(found(Self.charges("A", "20", "USD", daysAgo: [30, 0])).isEmpty, "two purchases are no rhythm")
        #expect(found(Self.charges("A", "20", "USD", daysAgo: [30, 0], subscription: true)) == ["monthly 2 40"])
        #expect(found(Self.charges("A", "5", "USD", daysAgo: [90, 51, 50, 4, 0])).isEmpty)
        #expect(found(Self.charges("A", "9.99", "USD", daysAgo: [61, 30.2, 30, 0.1, 0])) == ["monthly 3 29.97"],
                "a receipt and an invoice on one day are one charge")
        #expect(found(Self.charges("A", "7", "USD", daysAgo: [60.2, 60.1, 60, 30.2, 30.1, 30, 0.2, 0.1, 0])) == ["monthly 3 21"])
        #expect(found(Self.charges("A", "20", "USD", daysAgo: [110, 30, 0], subscription: true)).isEmpty,
                "two of three are no rhythm, whatever the mail says")
    }

    @Test func twoPlansFromOneSenderStayApart() {
        let found = RecurringCharges.find(in: Self.charges("A", "2.99", "USD", daysAgo: [61, 30, 0])
            + Self.charges("A", "10.99", "USD", daysAgo: [64, 33, 3]))
        #expect(found.map(\.total) == [Decimal(string: "32.97")!, Decimal(string: "8.97")!])
    }

    @Test func aNewPriceIsTheSameCharge() throws {
        for later in [[0.0], [61, 30, 0]] {
            let old = Self.charges("A", "9.99", "USD", daysAgo: [152, 122, 91].map { $0 + (later.count == 1 ? -61 : 0) })
            let found = RecurringCharges.find(in: old + Self.charges("A", "11.99", "USD", daysAgo: later, subscription: true))
            #expect(found.count == 1)
            #expect(found.first?.amounts == [Decimal(string: "9.99")!, Decimal(string: "11.99")!])
        }
        // Only one of three mails about the new price names the plan.
        let old = Self.charges("A", "9.99", "USD", daysAgo: [152, 122, 91, 61])
        let named = Self.charges("A", "11.99", "USD", daysAgo: [30], subscription: true)
        let next = Self.charges("A", "11.99", "USD", daysAgo: [0])
        #expect(RecurringCharges.find(in: old + named + next).map(\.charges.count) == [6])
        let invoice = Self.charges("A", "11.99", "USD", daysAgo: [30.2])
        #expect(RecurringCharges.find(in: old + invoice + named + next).map(\.charges.count) == [6])
    }

    /// Two plans, and one new price: nobody knows which of them it is.
    @Test func aNewPriceThatFitsTwoIsNotGuessed() {
        let found = RecurringCharges.find(in: Self.charges("A", "8.99", "USD", daysAgo: [91, 61, 30])
            + Self.charges("A", "10.99", "USD", daysAgo: [91, 61, 30])
            + Self.charges("A", "12.99", "USD", daysAgo: [0], subscription: true))
        #expect(found.map(\.amounts.count) == [1, 1])
    }

    /// A shop that also sells a plan: one purchase is not its new price.
    @Test(arguments: [("120.00", true), ("11.99", false), ("4.00", true)])
    func onePurchaseIsNotANewPrice(amount: String, subscription: Bool) {
        let plan = Self.charges("A", "10.99", "USD", daysAgo: [120, 91, 61, 30], subscription: true)
        let one = RecurringCharges.find(in: plan + Self.charges("A", amount, "USD", daysAgo: [0], subscription: subscription))
        #expect(one.map(\.charges.count) == [4])
        // Nor does it fill a gap in it.
        let gap = Self.charges("A", "10.99", "USD", daysAgo: [150, 120, 91, 30, 0], subscription: true)
        #expect(RecurringCharges.find(in: gap + Self.charges("A", "120.00", "USD", daysAgo: [61])).map(\.charges.count) == [5])
    }

    /// Two pairs of prices that both changed: nobody knows which goes on.
    @Test func twoNewPricesAreNotPaired() {
        let days = [152.0, 122, 91], later = [61.0, 30, 0]
        let found = RecurringCharges.find(in: Self.charges("A", "2.99", "USD", daysAgo: days)
            + Self.charges("A", "10.99", "USD", daysAgo: days) + Self.charges("A", "3.99", "USD", daysAgo: later)
            + Self.charges("A", "11.99", "USD", daysAgo: later))
        #expect(found.map(\.amounts.count) == [1, 1, 1, 1])
        // One became two, or two became one.
        for (old, new) in [(["9.99"], ["3.99", "11.99"]), (["2.99", "10.99"], ["5.99"])] {
            let charges = old.flatMap { Self.charges("A", $0, "USD", daysAgo: days) }
                + new.flatMap { Self.charges("A", $0, "USD", daysAgo: later) }
            #expect(RecurringCharges.find(in: charges).map(\.amounts.count) == [1, 1, 1])
        }
    }

    /// One month cost more: it belongs to the same charge.
    @Test func anOddMonthIsPartOfTheCharge() {
        let months = [243.0, 213, 183, 152, 122, 91, 61, 30, 0]
        let found = RecurringCharges.find(in: Self.charges("P", "40.00", "EUR", daysAgo: months.filter { $0 != 122 })
            + Self.charges("P", "45.20", "EUR", daysAgo: [122]))
        #expect(found.map(\.total) == [Decimal(string: "365.20")!])
        #expect(found.first?.charges.count == 9)
        // Too near to one side to be the missing one.
        let near = RecurringCharges.find(in: Self.charges("P", "40.00", "EUR", daysAgo: [170, 140, 110, 40, 10])
            + Self.charges("P", "45.20", "EUR", daysAgo: [84]))
        #expect(near.map(\.charges.count) == [5])
    }

    /// One more mail in between does not hide the rhythm, and a daily coffee
    /// has none.
    @Test func whatDoesNotFitIsLeftOutNotEverything() {
        let one = RecurringCharges.find(in: Self.charges("A", "9.99", "USD", daysAgo: [152, 122, 91, 61, 33, 30, 0]))
        #expect(one.map(\.charges.count) == [6])
        let bills = RecurringCharges.find(in: Self.charges("I", "60", "EUR", daysAgo: [81, 61, 50, 30, 20, 0]))
        #expect(bills.map(\.charges.count) == [3], "an invoice and its payment are not two charges")
        #expect(RecurringCharges.find(in: Self.charges("C", "5", "USD", daysAgo: (0..<60).map(Double.init))).isEmpty)
    }

    /// A notice and then the yearly receipt are no monthly charge.
    @Test(arguments: [(30.0, false), (7, false), (365, true)])
    func aNamedPeriodDecidesBetweenTwo(gap: Double, isFound: Bool) {
        let two = Self.charges("A", "99.00", "USD", daysAgo: [gap, 0], subscription: true).map {
            var charge = $0
            charge.periods = ChargeReader.periods("Annual plan")
            return charge
        }
        #expect(RecurringCharges.find(in: two).isEmpty == !isFound)
    }

    @Test func twoCurrenciesAreNeverOneCharge() {
        let found = RecurringCharges.find(in: Self.charges("A", "9.99", "USD", daysAgo: [61, 30, 0])
            + Self.charges("A", "9.99", "EUR", daysAgo: [61, 30, 0]))
        #expect(Set(found.map(\.currency)) == ["USD", "EUR"] && found.allSatisfy { $0.charges.count == 3 })
    }

    @Test func aBillThatIsNeverTheSameStillComesBack() {
        let found = RecurringCharges.find(in: Self.charges("P", "50.10", "EUR", daysAgo: [61])
            + Self.charges("P", "61.20", "EUR", daysAgo: [30]) + Self.charges("P", "48.00", "EUR", daysAgo: [0]))
        #expect(found.map(\.total) == [Decimal(string: "159.30")!])
    }

    // MARK: A whole mailbox

    static func receipt(_ row: Int64, _ sender: String, _ address: String, _ subject: String, daysAgo: Double,
                        in folder: String = "INBOX") -> MailMessageSummary {
        MailToolsTests.message(row, sender, address, subject, daysAgo: daysAgo, in: folder)
    }

    /// Hand-made: what comes back is 6 x 9.99 + 2 x 11.99 USD, 5 x 2.99 USD
    /// and 2 x 99.00 EUR. The rest must not be counted.
    static let mailbox: [(message: MailMessageSummary, body: String)] = {
        var row: Int64 = 0
        func next() -> Int64 { row += 1; return row }
        var mail: [(MailMessageSummary, String)] = []
        for (index, ago) in [213.0, 183, 152, 122, 91, 61, 30, 0].enumerated() {
            let price = index < 6 ? "9.99" : "11.99"
            mail.append((receipt(next(), "Skyline Music", "billing@skyline.example", "Your receipt", daysAgo: ago),
                         "Monthly plan\nSubtotal US$\(price)\nTotal US$\(price)\nNext payment US$\(price)"))
        }
        // Stopped in the spring. Written with a comma and another currency word.
        for ago in [260.0, 230, 199, 169, 138] {
            mail.append((receipt(next(), "Cloud Box", "pay@cloudbox.example", "Invoice", daysAgo: ago), "Amount paid 2,99 USD"))
        }
        for ago in [400.0, 35] {
            mail.append((receipt(next(), "Le Journal", "abo@journal.example", "Votre facture", daysAgo: ago),
                         "Abonnement annuel\nTotal 99,00 €"))
        }
        mail += [
            // The invoice for a receipt that is already there.
            (receipt(next(), "Skyline Music", "billing@skyline.example", "Your invoice", daysAgo: 0.2), "Total US$11.99"),
            // One purchase, a refund, a failed payment, an unclear one.
            (receipt(next(), "Shoe Shop", "shop@shoes.example", "Your receipt", daysAgo: 12), "Total US$120.00"),
            (receipt(next(), "Skyline Music", "billing@skyline.example", "Your refund receipt", daysAgo: 29), "Total US$11.99"),
            (receipt(next(), "Cloud Box", "pay@cloudbox.example", "Payment failed", daysAgo: 108), "Amount paid 2,99 USD"),
            (receipt(next(), "Corner Cafe", "hi@cafe.example", "Receipt", daysAgo: 8), "Tea US$3.00\nCake US$5.00"),
            // A scam in Junk that looks like a subscription.
            (receipt(next(), "Prize", "win@prize.example", "Your subscription receipt", daysAgo: 30, in: "Junk"), "Total US$499.00"),
            (receipt(next(), "Prize", "win@prize.example", "Your subscription receipt", daysAgo: 0, in: "Junk"), "Total US$499.00"),
            // A yearly one seen once.
            (receipt(next(), "Domains", "bill@domains.example", "Your receipt", daysAgo: 100), "Annual renewal\nTotal US$14.00"),
        ]
        return mail
    }()

    func report(_ mailbox: [(message: MailMessageSummary, body: String)] = mailbox) async throws -> ToolCallResult {
        let mail = InMemoryMailSource(messages: mailbox.map(\.message), bodies: Dictionary(
            uniqueKeysWithValues: mailbox.map { ($0.message.messageID, Self.body($0.message, $0.body)) }))
        return try await report(mail)
    }

    /// The text with the headers Mail's file has.
    static func body(_ message: MailMessageSummary, _ text: String) -> MailBody {
        MailBody(text: text, headers: ["message-id": message.messageID, "from": message.senderAddress, "subject": message.subject])
    }

    func report(_ mail: any MailSource) async throws -> ToolCallResult {
        let registry = ToolRegistry()
        _ = try registry.register(MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true, now: { Self.now }))
        var areas = ToolAreasInUse()
        areas.use("mail")
        let answer = try #require(registry.openAnswer(for: ToolRequest(conversation: UUID(), settings: MailToolsTests.reading, areas: areas)))
        return await ToolPipeline(asksBeforePrivateTextLeaves: true).run(toolCall("list_recurring_charges"), in: answer)
    }

    @Test func theTotalsAreRightToTheCentInTwoCurrencies() async throws {
        let text = try await report().outcome.content
        #expect(text.hasPrefix("3 charges that come back in 19 receipts since 15 August 2024."))
        #expect(text.contains("- billing@skyline.example (Skyline Music): 11.99 USD every month, before that 9.99 USD. "
                              + "8 receipts from 14 February 2026 to 15 September 2026, 83.92 USD in all."))
        #expect(text.contains("- pay@cloudbox.example (Cloud Box): 2.99 USD every month. 5 receipts from 29 December 2025 "
                              + "to 30 April 2026, 14.95 USD in all. No clear receipt since, though another was due."))
        #expect(text.contains("- abo@journal.example (Le Journal): 99.00 EUR every year. 2 receipts"))
        #expect(text.contains("Seen in these receipts: 198.00 EUR and 98.87 USD."), "83.92 + 14.95")
        #expect(text.contains("at their latest price: 143.88 USD and 99.00 EUR a year."), "without the one that stopped")
        #expect(text.contains("1 receipt gave no clear amount and is not counted."))
        #expect(text.contains("1 more receipt has an amount but no rhythm, and is not in the list or the sums."))
        #expect(text.contains("Junk, Trash and Drafts were not read"))
        #expect(text.contains("may come back, not in the totals:\n- bill@domains.example (Domains): 14.00 USD on 7 June 2026."))
        for absent in ["Prize", "499", "Shoe", "120.00", "Cafe"] { #expect(!text.contains(absent)) }
    }

    /// Files are named after rows, and Mail can give a row to another mail.
    @Test func theReceiptOfAnotherMailIsNotCounted() async throws {
        let mails = [61.0, 30, 0].enumerated().map {
            Self.receipt(Int64($0.offset), "Skyline Music", "billing@skyline.example", "Your receipt", daysAgo: $0.element)
        }
        var bodies = Dictionary(uniqueKeysWithValues: mails.map { ($0.messageID, Self.body($0, "Total US$9.99")) })
        bodies[mails[1].messageID] = Self.body(Self.receipt(9, "Shoe Shop", "shop@shoes.example", "Your receipt", daysAgo: 1), "Total US$120.00")
        let text = try await report(InMemoryMailSource(messages: mails, bodies: bodies)).outcome.content
        #expect(text.contains("1 receipt could not be read (not on this Mac, or changed meanwhile) and is not counted."))
        #expect(!text.contains("120.00"))
    }

    /// Every month's receipt has the same sender and subject. Without a
    /// Message-ID only the list can say that the texts were not swapped.
    @Test(arguments: [false, true])
    func receiptsThatSwapPlacesWhileTheyAreReadAreNotCounted(areSwapped: Bool) async throws {
        var mails = [61.0, 30, 0].enumerated().map {
            Self.receipt(Int64($0.offset), "Skyline Music", "billing@skyline.example", "Your receipt", daysAgo: $0.element)
        }
        for index in mails.indices { mails[index].messageID = "mail-row:\(index)" }
        let mail = InMemoryMailSource(messages: mails, bodies: Dictionary(uniqueKeysWithValues: mails.map {
            ($0.messageID, Self.body($0, "Total US$9.99"))
        }))
        var after = mails
        if areSwapped { (after[0].date, after[1].date) = (mails[1].date, mails[0].date) }
        let text = try await report(RebuildingMailSource(mail, after: after)).outcome.content
        #expect(text.contains("2 receipts could not be read") == areSwapped)
        #expect(text.contains("3 receipts from") == !areSwapped)
    }

    /// Mail cannot show that. It says so, and never the opposite.
    @Test func neverClaimsThatSomethingRunsOrStopped() async throws {
        let text = try await report().outcome.content
        #expect(text.contains("It was not checked with a bank"))
        #expect(text.contains("does not show whether a subscription still runs or was cancelled"))
        #expect(!text.localizedCaseInsensitiveContains("active"))
        #expect(text.components(separatedBy: "cancel").count == 2)
        let none = try await report([]).outcome.content
        #expect(none.hasPrefix("No charge that comes back was found in 0 receipts since"))
        #expect(!none.contains("<<<"))
    }

    /// Matching dates and prices in separate accounts are independent bills.
    @Test(arguments: ["a@shop.example", "b@pay.example"])
    func separateAccountsKeepTheirOwnCharges(_ secondAddress: String) async throws {
        var mail: [(message: MailMessageSummary, body: String)] = []
        for ago in [60.0, 30, 0] {
            let row = Int64(mail.count + 1)
            let first = Self.receipt(row, "Shop", "a@shop.example", "Receipt", daysAgo: ago)
            var second = Self.receipt(row + 1, "Shop", secondAddress, "Receipt", daysAgo: ago)
            second.mailbox = MailboxRef(url: "imap://second-account/INBOX")
            mail.append((first, "Total US$10.00"))
            mail.append((second, "Total US$10.00"))
        }
        // An invoice in another folder of the first account is still a copy.
        mail.append((Self.receipt(7, "Shop", "a@shop.example", "Invoice", daysAgo: 0, in: "Archive"), "Total US$10.00"))
        let text = try await report(mail).outcome.content
        #expect(text.hasPrefix("2 charges that come back in 7 receipts"))
        #expect(text.contains("Seen in these receipts: 60.00 USD."))
        #expect(text.contains("at their latest price: 240.00 USD a year."))
        #expect(!text.contains("told twice"))
        #expect(!text.contains("second-account"))
    }

    @Test func aSingleSubscriptionInAnotherAccountIsStillListed() async throws {
        var mail = [60.0, 30, 0].enumerated().map { index, ago in
            (message: Self.receipt(Int64(index), "Shop", "a@shop.example", "Receipt", daysAgo: ago), body: "Total US$10.00")
        }
        var other = Self.receipt(4, "Shop", "a@shop.example", "Subscription receipt", daysAgo: 0)
        other.mailbox = MailboxRef(url: "imap://second-account/INBOX")
        mail.append((other, "Monthly plan\nTotal US$10.00"))
        let text = try await report(mail).outcome.content
        #expect(text.contains("Seen once, may come back, not in the totals:"))
        #expect(text.contains("Seen in these receipts: 30.00 USD."))
    }

    /// A shop and its payment service both write: both are listed, with a word.
    @Test func oneChargeToldTwiceIsPointedOut() async throws {
        let twice = [60.0, 30, 0].enumerated().flatMap { index, ago in
            [(message: Self.receipt(Int64(index), "Shop", "a@shop.example", "Receipt", daysAgo: ago), body: "Total $8.00"),
             (message: Self.receipt(Int64(index + 50), "PayService", "b@pay.example", "Receipt", daysAgo: ago + 0.5), body: "Total $8.00")]
        }
        let text = try await report(twice).outcome.content
        #expect(text.components(separatedBy: "may be one charge told twice").count == 3)
        #expect(text.contains("Seen in these receipts: $24.00."), "counted once")
        #expect(text.contains("Charges that may be told twice are counted once."))
        // One writes "USD", the other "$".
        let signs = twice.map { (message: $0.message, body: $0.message.senderName == "Shop" ? $0.body : "Total $8.00 USD") }
        #expect(try await report(signs).outcome.content.contains("Charges that may be told twice are counted once."))
    }

    /// One of the payment service's mails is gone.
    @Test func aChargeToldTwiceIsCountedOnceWithAMailMissing() async throws {
        let shop = [91.0, 61, 30, 0].enumerated().map { index, ago in
            (message: Self.receipt(Int64(index), "Shop", "z@shop.example", "Receipt", daysAgo: ago), body: "Total $8.00")
        }
        let service = [61.0, 30, 0].enumerated().map { index, ago in
            (message: Self.receipt(Int64(index + 50), "PayService", "b@pay.example", "Receipt", daysAgo: ago), body: "Total $8.00")
        }
        let text = try await report(shop + service).outcome.content
        #expect(text.contains("Seen in these receipts: $32.00.") && text.contains("Charges that may be told twice are counted once."))
    }

    /// Anyone can write a receipt in anyone's name.
    @Test func aForgedReceiptIsNotCounted() async throws {
        let mails = [60.0, 30, 0].enumerated().map {
            Self.receipt(Int64($0.offset), "Skyline Music", "billing@skyline.example", "Your receipt", daysAgo: $0.element)
        }
        var bodies = Dictionary(uniqueKeysWithValues: mails.map { ($0.messageID, Self.body($0, "Total US$9.99")) })
        bodies[mails[2].messageID]?.headers["authentication-results"] = "mx.example; dkim=fail; dmarc=fail"
        let text = try await report(InMemoryMailSource(messages: mails, bodies: bodies)).outcome.content
        #expect(text.contains("1 receipt may be forged (failed the mail server's checks) and is not counted."))
        #expect(!text.contains("29.97"))
    }

    /// "$" is the sign of many dollars.
    @Test func aSumOfSeveralDollarSignsSaysSo() async throws {
        let gym = [60.0, 30, 0].enumerated().map { index, ago in
            (message: Self.receipt(Int64(index), "Gym", "a@gym.example", "Receipt", daysAgo: ago), body: "Total $50.00")
        }
        let music = [61.0, 31, 1].enumerated().map { index, ago in
            (message: Self.receipt(Int64(index + 50), "Music", "b@music.example", "Receipt", daysAgo: ago), body: "Total $10.00")
        }
        let note = "\"$\" can stand for different dollars"
        #expect(try await report(gym + music).outcome.content.contains(note))
        #expect(!(try await report(gym).outcome.content.contains(note)))
        let otherAccount = gym.map { receipt in
            var message = receipt.message
            message.rowID += 50
            message.messageID = "<\(message.rowID)@example.com>"
            message.mailbox = MailboxRef(url: "imap://second-account/INBOX")
            return (message: message, body: receipt.body)
        }
        #expect(try await report(gym + otherAccount).outcome.content.contains(note))
    }

    @Test func stoppingKeepsWhatWasRead() async throws {
        let many = (0..<100).map { Self.receipt(Int64($0), "A", "a@example.com", "Receipt", daysAgo: Double($0) * 7) }
        let task = Task {
            await ChargeReport.read(MailShelf.Listing(messages: many), now: Self.now, body: { message in
                if message.rowID == 9 { withUnsafeCurrentTask { $0?.cancel() } }
                return MailBody(text: "Total $1.00")
            })
        }
        let report = await task.value
        #expect(report.checked == 10 && report.total == 100)
        #expect(report.recurring.first?.total == 10)
        #expect(report.text.contains("Stopped after 10 of 100 receipts, so this is not complete."))
        // Stopped in the middle of a mail: that one is not missing.
        let cut = Task {
            await ChargeReport.read(MailShelf.Listing(messages: many), now: Self.now, body: { message in
                guard message.rowID == 9 else { return MailBody(text: "Total $1.00") }
                withUnsafeCurrentTask { $0?.cancel() }
                throw CancellationError()
            })
        }
        let rest = await cut.value
        #expect(rest.checked == 9 && rest.missing == 0)
    }
}

/// Mail rebuilds its list while the first text is read.
private actor RebuildingMailSource: MailSource {
    private let source: InMemoryMailSource
    private let after: [MailMessageSummary]
    init(_ source: InMemoryMailSource, after: [MailMessageSummary]) { (self.source, self.after) = (source, after) }

    func reload() async { await source.reload() }
    func status() async -> MailStoreStatus { await source.status() }
    func messages(in selection: MailSelection, limit: Int) async throws -> [MailMessageSummary] {
        try await source.messages(in: selection, limit: limit)
    }
    func mailboxes() async throws -> MailboxListing { try await source.mailboxes() }
    func body(of message: MailMessageSummary) async throws -> MailBody {
        let body = try await source.body(of: message)
        await source.setMessages(after)
        return body
    }
    func accounts() async throws -> [MailAccount] { try await source.accounts() }
    func changeToken() async -> String? { await source.changeToken() }
}
