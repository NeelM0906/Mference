import Foundation
import Testing
@testable import MferenceAppCore

@Suite struct PricingExampleTests {
    @Test func eachClaimKeepsItsOwnSource() throws {
        let sources = PricingExample.sources
        #expect(sources.map(\.id) == [.meeting, .row])
        #expect(sources.allSatisfy { !$0.revision.isEmpty })
        #expect(sources.allSatisfy { $0.permission == "Bundled excerpt only" })
        let meeting = try #require(sources.first { $0.id == .meeting })
        #expect(meeting.date == "2026-12-10")
        #expect(meeting.locator == "12:34")
        #expect(meeting.quote == "We agreed on $120 per seat for Cedar.")
        #expect(meeting.cents == 12_000)

        let row = try #require(sources.first { $0.id == .row })
        #expect(row.date == "2026-12-12")
        #expect(row.locator == "Row 3")
        #expect(row.quote == "Plan,USD per seat,Effective date\nCEDAR-1,$150,")
        #expect(row.cents == 15_000)
        #expect(row.effectiveDate == nil)
    }

    private func sheet(_ rows: String, truncated: Bool = false) -> ChatAttachment {
        let csv = "Plan,USD per seat,Effective date\n" + rows
        return ChatAttachment(filename: "Pricing.csv", kind: .document, byteCount: Int64(csv.utf8.count),
                              text: csv, truncated: truncated)
    }

    @Test func changingOrderAndAmountKeepsTheQuoteAndLocatorTogether() throws {
        let table = sheet("CEDAR-1,$208.05,2027-02-01\nCEDAR-10,$99,2027-01-01")
        let row = try #require(PricingExample.row(in: table))
        #expect(row.locator == "Row 2")
        #expect(row.quote == "Plan,USD per seat,Effective date\nCEDAR-1,$208.05,2027-02-01")
        #expect(row.revision != PricingExample.sources.last?.revision)
        #expect(row.cents == 20_805)
        #expect(row.amount == "$208.05")
        #expect(row.effectiveDate == "2027-02-01")
    }

    @Test func ambiguousOrIncompleteSheetsDoNotSupplyEvidence() {
        let rows = "CEDAR-1,$150,\nBIRCH-2,$99,2027-01-01"
        #expect(PricingExample.row(in: sheet(rows, truncated: true)) == nil)
        #expect(PricingExample.row(in: sheet(rows + "\nCEDAR-1,$180,")) == nil)
        #expect(PricingExample.row(in: sheet(rows.replacingOccurrences(of: "CEDAR-1", with: "CEDAR-10"))) == nil)
        var wrongUnit = sheet(rows)
        wrongUnit.text = wrongUnit.text.replacingOccurrences(of: "USD per seat", with: "EUR per seat")
        #expect(PricingExample.row(in: wrongUnit) == nil)
    }

    @Test func anInvalidDateStaysUnknown() throws {
        let table = sheet("CEDAR-1,$150,2027-02-30\nBIRCH-2,$99,2027-01-01")
        let row = try #require(PricingExample.row(in: table))
        #expect(row.effectiveDate == nil)
    }

    @Test(arguments: ["", "$150.5", "€150", "$-12", "$999999999999999999999"])
    func unsupportedAmountsRemainUnknown(_ amount: String) throws {
        let table = sheet("CEDAR-1,\(amount),\nBIRCH-2,$99,2027-01-01")
        let row = try #require(PricingExample.row(in: table))
        #expect(row.cents == nil)
    }
}
