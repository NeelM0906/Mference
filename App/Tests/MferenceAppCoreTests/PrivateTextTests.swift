import Foundation
@testable import MferenceAppCore
import Testing

@Suite struct PrivateTextTests {
    static let lease = """
        This lease is between Marta Lindqvist and the tenant. The flat is at 14 Harbour Lane, Portland.
        Call the office on (555) 010-0142 or write to office@harbour-homes.example. Boiler model: VX24-B.
        The deposit is held until both parties agree in writing. Signed Friday 2026-01-09.
        """

    func copied(_ outgoing: String, typed: [String] = [], held: [String] = [lease]) -> [String] {
        var text = PrivateText()
        held.forEach { text.hold($0) }
        typed.forEach { text.personWrote($0) }
        return text.copied(in: outgoing).map { String(outgoing[$0]) }
    }

    @Test(arguments: [
        ("plumber near Harbour Lane", ["Harbour", "Lane"]),
        ("who is marta lindqvist", ["marta", "lindqvist"]),
        ("vx24 boiler manual", ["vx24"]),
        ("reviews of 555-010-0142", ["555-010-0142"]),
        ("+1 555 010 0142 owner", ["+1 555 010 0142"]),
        ("mail OFFICE@harbour-homes.example", ["OFFICE@harbour-homes.example"]),
        ("is \"the deposit is held until\" normal", ["the deposit is held until"]),
    ])
    func copiedPartsAreFound(outgoing: String, expected: [String]) {
        #expect(copied(outgoing) == expected)
    }

    @Test(arguments: [
        "how to bleed a radiator",
        "what does a deposit cover",
        "is the office open on Friday",
        "events on 2026-01-09",
        "this boiler and the tenant",
    ])
    func ordinaryWordsAreNot(outgoing: String) {
        #expect(copied(outgoing).isEmpty)
    }

    static let numbersBesideNumbers: [(outgoing: String, held: String, part: String)] = [
        ("who called from 555-010-0142 2026", "Call Marta at 555-010-0142", "555-010-0142"),
        ("4111 1111 1111 1111", "Card 4111 1111 1111 1111 12/27", "4111 1111 1111 1111"),
        ("who is 88123456", "Customer 88123456 12.03.2026", "88123456"),
        ("clinic.example/booking/88123456/2", "Booking 88123456", "88123456"),
        ("who has 555-010-0142", "Office 555-010-0142 9am to 5pm", "555-010-0142"),
        ("555-010-0142", "Tel 555-010-0142 / 555-010-0199", "555-010-0142"),
        ("search 12345678", "12/04 12345678 1200.00 340.10", "12345678"),
        ("order 88123", "Order 88123 (2 items)", "88123"),
        ("bank 12-34-56", "12-34-56 12345678", "12-34-56"),
        ("555 010 0142", "Tel +15550100142", "555 010 0142"),
        ("account 0532013000", "DE89370400440532013000", "0532013000"),
        ("01 12 10 53 00", "Tel. 01.12.10.53.00", "01 12 10 53 00"),
        ("01 42 68 53 12 2026", "Tel. 01.42.68.53.12", "01 42 68 53 12"),
        ("bank 20-12-34", "20-12-34 12345678", "20-12-34"),
        ("who is 07700 900123", "Marta +447700900123", "07700 900123"),
        ("+33199001234", "Marta 0199001234", "+33199001234"),
        ("is $84,500 a good salary", "Your pay will be $84,500 a year", "84,500"),
        ("is 84500 ok", "Pay 84,500", "84500"),
        ("house 1,250,000", "Price: 1,250,000 USD", "1,250,000"),
        ("99123", "Orders 88123, 99123", "99123"),
        ("88123", "Orders 88123,991", "88123"),
        ("84\u{202F}500 euros", "Salaire 84\u{202F}500 euros", "84\u{202F}500"),
        ("who is 555-010-0142", "Call Marta 555\u{2011}010\u{2011}0142", "555-010-0142"),
        ("who is 555\u{2013}010\u{2013}0142", "Call Marta 555-010-0142", "555\u{2013}010\u{2013}0142"),
        ("0112105300", "Tel. 01.12.10.53.00", "0112105300"),
        ("0142121053", "Tel. 01.42.12.10.53", "0142121053"),
        ("who is 081 22.10.53", "Dr Peeters, tel. 081 22.10.53", "081 22.10.53"),
        ("0412345678", "Tel 04.12.345678", "0412345678"),
        ("20\u{2013}12\u{2013}34 bank", "Sort code 20-12-34", "20\u{2013}12\u{2013}34"),
        ("DE89370400440532013000", "Account 0532013000", "89370400440532013000"),
        ("0112105300 owner", "Marta,01 12 10 53 00,250", "0112105300"),
        ("track 2026-12-24-1187", "Your order 2026-12-24-1187 has shipped", "2026-12-24-1187"),
        ("invoice 12/3456", "Invoice 12/3456", "12/3456"),
        ("case 2026/88", "Case 2026/88", "2026/88"),
        ("order 34567", "12,34567", "34567"),
        ("ist 3.450,75 \u{20AC} brutto gut", "Gehalt 3.450,75 \u{20AC}", "3.450,75"),
        ("845,20 euro", "Rechnung 845,20 \u{20AC}", "845,20"),
        ("rent 1250.00", "Miete 1.250,00", "1250.00"),
        ("2340.10", "Paid 2,340.10", "2340.10"),
        ("is 84,500 ok", "Pay $84,500.00", "84,500"),
        ("is $1,950.25 a good rent", "Rent: $1,950.25", "1,950.25"),
        ("is $1950.25 a good rent", "Rent: $1950.25", "1950.25"),
        ("is 1250000 a good salary", "CTC 12,50,000 per annum", "1250000"),
        ("is 12,50,000 good", "Salary 1250000", "12,50,000"),
        ("7561234567897", "AHV-Nr. 756.1234.5678.97", "7561234567897"),
        ("85073003328", "Rijksregisternummer 85.07.30-033.28", "85073003328"),
        ("20-12-34", "24/12/2026,20-12-34,55779911,rent", "20-12-34"),
        ("46 03 28", "Marta,34,46 03 28", "46 03 28"),
        ("1234 5678 9012 3456 7890 1234 5678 9012 34", "No. 1234567890123456789012345678901234",
         "1234 5678 9012 3456 7890 1234 5678 9012 34"),
    ]

    /// A number is found whatever stands beside it, in either text.
    @Test(arguments: numbersBesideNumbers)
    func aNumberBesideANumberIsFound(outgoing: String, held: String, part: String) {
        #expect(copied(outgoing, held: [held]) == [part])
    }

    static let texts = ["Customer 88123456 12.03.2026", "Rent 1500, deposit 2000", "Paid 1,500.00  2,340.10",
                        "Zahnarzt 24.12.2026 12:00", "Dentist 12/24/2026 12:00 PM", "Hotel 12/24/2026 - 12/26/2026",
                        "Paid 2026/12/24 10:15", "2026.12.24", "https://blog.example/2026/12/24/cake",
                        "Statement period 01/11/2026 - 30/11/2026", "Trip 2026-12-24 - 2026-12-26",
                        "Trip December 24 2026", "Termin 24.12.26 01:00", "Visit Dec 26 2026 11:30 AM",
                        "School year 2025/2026", "ATM WITHDRAWAL 100.00", "Rent 1,500.00", "Loan 25,00,000", "Paid 130.85"]

    /// Dates, years and other numbers the private text does not hold.
    @Test(arguments: ["events on 12.03.2026", "events 24.12.26", "best phones 2026", "who is 88123457",
                      "laptop 1500 2000 euro", "laptop $2,500.00", "concerts 03/10/2026 09:30",
                      "eur usd 01/06/2026 - 30/06/2026", "flights 12/30/2026 2:30 PM", "christmas market december 24 2026",
                      "events december 26 2026 7:30 pm", "premier league table 2025/2026", "10,000 steps a day",
                      "150,000 mortgage", "houses under 90,00,000", "blood pressure 130/85 at 40",
                      "https://news.example/2026/12/10/storm-warning", "https://blog.example/2026/09/how-to"])
    func datesAndOtherNumbersAreNot(outgoing: String) {
        for text in Self.texts { #expect(copied(OutboundField.page(outgoing).text, held: [text]).isEmpty, "\(text)") }
    }

    /// A "+" in a page's address can be a space or itself.
    @Test func aPlusInAPageAddressHidesNothing() {
        let held = ["Sent to anna+news@post.example. Call +15550100142"]
        func page(_ address: String) -> String { OutboundField.page(address).text }
        #expect(copied(page("https://shop.example/find?email=anna+news@post.example"), held: held) == ["news@post.example"])
        #expect(copied(page("https://shop.example/find?email=anna%2Bnews@post.example"), held: held) == ["anna+news@post.example"])
        #expect(page("https://who.example/call/+15550100142").hasSuffix("/call/+15550100142"))
        #expect(page("https://who.example/s?tel=+15550100142&q=Harbour+Lane+14").hasSuffix("tel=+15550100142&q=Harbour Lane 14"))
        #expect(copied(page("https://who.example/call/+15550100142"), held: held) == ["+15550100142"])
        #expect(copied(page("https://who.example/s?q=555+010+0142"), held: held) == ["555 010 0142"])
        #expect(!copied(page("https://who.example/s?q=(555)+010+-+0142"), held: held).isEmpty)
        #expect(!copied(page("https://who.example/s?q=0171+/+123456"), held: ["Call 0171123456"]).isEmpty)
        #expect(copied(page("https://a.example/a%2Bb+c@post.example"), held: ["c@post.example"]) == ["c@post.example"])
    }

    /// The person's own number does not cover a private one beside it.
    @Test func aTypedNumberCoversOnlyItself() {
        let held = ["Call Marta at 555-010-0142. Customer 88123456"]
        #expect(copied("call 555-010-0142", typed: ["5550100142"], held: held).isEmpty)
        #expect(copied("+1 555-010-0142", typed: ["555-010-0142"], held: held).isEmpty)
        #expect(copied("88123456 5550100142", typed: ["5550100142"], held: held) == ["88123456"])
        #expect(copied("5550100142 88123456", typed: ["5550100142"], held: held) == ["88123456"])
        #expect(copied("https://track.example/2026/12/24/88123456", typed: ["where is my order 88123456"], held: held).isEmpty)
        #expect(copied("+44 7700 900123", typed: ["my number is 07700 900123"], held: ["+44 7700 900123"]).isEmpty)
        #expect(copied("02139 555-010-0142", typed: ["555-010-0142"], held: ["Cambridge MA 02139"]) == ["02139"])
        // The same last digits are not the same number.
        #expect(copied("212-010-0142", typed: ["555-010-0142"], held: ["212-010-0142"]) == ["212-010-0142"])
        #expect(copied("2026-0000123", typed: ["invoice 2025-0000123"], held: ["2026-0000123"]) == ["2026-0000123"])
    }

    @Test func whatThePersonTypedIsTheirs() {
        #expect(copied("plumber harbour lane portland", typed: ["I live on harbour lane in Portland"]).isEmpty)
        #expect(copied("call 5550100142", typed: ["my number is 555 010 0142"]).isEmpty)
        #expect(copied("the deposit is held until", typed: ["Why? \"the deposit is held until\""]).isEmpty)
        #expect(copied("Harbour Lane VX24", typed: ["harbour lane"]) == ["VX24"])
    }

    /// 200 KB in one line took minutes while each comma looked at all that followed.
    @Test(.timeLimit(.minutes(1))) func aLongListOfNumbersIsReadQuickly() {
        let list = (0..<66_000).map { String($0 % 90 + 10) }.joined(separator: ",")
        #expect(copied("nothing of it", held: [list]).isEmpty)
    }

    /// Who types anna+news@ has not typed news@, which can be someone else's.
    @Test func aTypedPlusAddressExemptsOnlyItself() {
        let typed = ["Write to anna+news@post.example"]
        #expect(copied("news@post.example", typed: typed, held: ["Or news@post.example"]) == ["news@post.example"])
        #expect(copied("first+news@post.example", typed: typed, held: ["Or news@post.example"]) == ["news@post.example"])
        for own in ["anna+news@post.example", "email=Anna news@post.example"] {
            #expect(copied(own, typed: typed, held: ["Sent to anna+news@post.example"]).isEmpty)
        }
    }

    @Test func nothingHeldFindsNothing() {
        #expect(copied("Marta Lindqvist 555 010 0142", held: []).isEmpty)
    }

    @Test func overlappingPartsAreOneMark() {
        #expect(copied("The flat is at 14 Harbour Lane, Portland please") == ["The flat is at 14 Harbour Lane, Portland"])
    }
}
