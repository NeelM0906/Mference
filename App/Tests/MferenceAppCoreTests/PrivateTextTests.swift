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
    ]

    /// A number is found whatever stands beside it, in either text.
    @Test(arguments: numbersBesideNumbers)
    func aNumberBesideANumberIsFound(outgoing: String, held: String, part: String) {
        #expect(copied(outgoing, held: [held]) == [part])
    }

    @Test(arguments: ["events on 12.03.2026", "best phones 2026", "who is 88123457", "laptop 1500 2000 euro"])
    func datesAndOtherNumbersAreNot(outgoing: String) {
        #expect(copied(outgoing, held: ["Customer 88123456 12.03.2026", "Paid 12.03.2026", "Rent 1500, deposit 2000"]).isEmpty)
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
    }

    /// The person's own number does not cover a private one beside it.
    @Test func aTypedNumberCoversOnlyItself() {
        let held = ["Call Marta at 555-010-0142. Customer 88123456"]
        #expect(copied("call 555-010-0142", typed: ["5550100142"], held: held).isEmpty)
        #expect(copied("+1 555-010-0142", typed: ["555-010-0142"], held: held).isEmpty)
        #expect(copied("88123456 5550100142", typed: ["5550100142"], held: held) == ["88123456"])
        #expect(!copied("5550100142 88123456", typed: ["5550100142"], held: held).isEmpty)
    }

    @Test func whatThePersonTypedIsTheirs() {
        #expect(copied("plumber harbour lane portland", typed: ["I live on harbour lane in Portland"]).isEmpty)
        #expect(copied("call 5550100142", typed: ["my number is 555 010 0142"]).isEmpty)
        #expect(copied("the deposit is held until", typed: ["Why? \"the deposit is held until\""]).isEmpty)
        #expect(copied("Harbour Lane VX24", typed: ["harbour lane"]) == ["VX24"])
    }

    @Test func nothingHeldFindsNothing() {
        #expect(copied("Marta Lindqvist 555 010 0142", held: []).isEmpty)
    }

    @Test func overlappingPartsAreOneMark() {
        #expect(copied("The flat is at 14 Harbour Lane, Portland please") == ["The flat is at 14 Harbour Lane, Portland"])
    }
}
