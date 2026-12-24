import Foundation

/// A literal, read-only slice of the bundled Cedar example. Kind identifies
/// one of its two slots. Compare the entire snapshot before reusing a draft.
public struct PricingSource: Identifiable, Equatable, Codable, Sendable {
    public enum Kind: String, CaseIterable, Codable, Sendable { case meeting, row }

    public enum Origin: Codable, Sendable, Equatable {
        case transcript(segment: UUID, start: Int)
        case sheet(attachment: UUID, row: Int, key: String)
    }

    public var id: Kind {
        switch origin {
        case .transcript: .meeting
        case .sheet: .row
        }
    }

    public var locator: String {
        switch origin {
        case .transcript(_, let start): NoteExport.clock(TimeInterval(start))
        case .sheet(_, let row, _): "Row \(row)"
        }
    }

    public let origin: Origin
    public let revision: String
    public let title: String
    public let date: String
    public let quote: String
    public let cents: Int?
    public let effectiveDate: String?

    public init(origin: Origin, revision: String, title: String, date: String,
                quote: String, cents: Int?, effectiveDate: String?) {
        self.origin = origin
        self.revision = revision
        self.title = title
        self.date = date
        self.quote = quote
        self.cents = cents
        self.effectiveDate = effectiveDate
    }

    // Swift string equality folds canonical Unicode equivalents. A saved
    // excerpt can only be matched to the exact bytes originally selected.
    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.origin == rhs.origin && lhs.title.utf8.elementsEqual(rhs.title.utf8) &&
            lhs.quote.utf8.elementsEqual(rhs.quote.utf8) && lhs.revision == rhs.revision &&
            lhs.date == rhs.date && lhs.cents == rhs.cents && lhs.effectiveDate == rhs.effectiveDate
    }

    public var permission: String { "Bundled excerpt only" }

    public var amount: String {
        guard let cents, cents >= 0 else { return "Price unavailable" }
        return Self.dollars(cents)
    }

    static func dollars(_ cents: Int) -> String {
        let remainder = cents % 100
        return "$\(cents / 100)" + (remainder == 0 ? "" : String(format: ".%02d", remainder))
    }
}

public struct PricingDraft: Codable, Sendable, Equatable {
    public let sources: [PricingSource]
    public let choice: PricingSource.Kind
    public let body: String

    public init(sources: [PricingSource], choice: PricingSource.Kind, body: String) {
        self.sources = sources
        self.choice = choice
        self.body = body
    }
}
