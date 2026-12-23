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
