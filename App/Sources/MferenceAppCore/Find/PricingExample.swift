import Foundation

/// Fictional inputs for the scripted Find walkthrough. No search, account
/// or file access. Choosing one excerpt never adds the other to a draft.
public enum PricingExample {
    public static let sources: [PricingSource] = {
        let dollars = 120
        let decision = "We agreed on $\(dollars) per seat for Cedar."
        let meeting = PricingSource(
            id: .meeting, revision: NoteReviewIndex.Draft.hash(decision).base64EncodedString(),
            title: "Cedar pricing meeting", date: "2026-12-10", locator: NoteExport.clock(754),
            quote: decision, cents: dollars * 100, effectiveDate: nil
        )
        let csv = """
        Plan,USD per seat,Effective date
        BIRCH-2,$99,2027-01-01
        CEDAR-1,$150,
        """
        let sheet = ChatAttachment(filename: "Pricing.csv", kind: .document,
                                   byteCount: Int64(csv.utf8.count), text: csv)
        guard let price = row(in: sheet) else { return [meeting] }
        return [meeting, price]
    }()

    /// Only this fixture's unquoted, USD-per-seat CSV format. The table
    /// reader checks the entire export for truncation and ambiguous keys.
    static func row(in sheet: ChatAttachment) -> PricingSource? {
        guard sheet.filename.hasSuffix(".csv"), !sheet.text.contains("\""),
              let row = sheet.identifierRows(in: "CEDAR-1").first, row.keyColumn == 0,
              row.headers == ["Plan", "USD per seat", "Effective date"] else { return nil }
        let cents = row.cells[1].wholeMatch(of: /\$([0-9]+)(?:\.([0-9]{2}))?/).flatMap { match in
            Int(String(match.output.1) + String(match.output.2 ?? "00"))
        }
        let format = Date.ISO8601FormatStyle().year().month().day()
        let date = row.cells[2]
        let effectiveDate = (try? format.parse(date)).flatMap { format.format($0) == date ? date : nil }
        let quote = row.headers.joined(separator: ",") + "\n" + row.cells.joined(separator: ",")
        return PricingSource(
            id: .row, revision: NoteReviewIndex.Draft.hash(sheet.text).base64EncodedString(),
            title: sheet.filename, date: "2026-12-12", locator: "Row \(row.sheetRow)",
            quote: quote, cents: cents, effectiveDate: effectiveDate
        )
    }
}
