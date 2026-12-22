import Foundation

/// A literal, read-only slice of the bundled Cedar example. Kind identifies
/// one of its two slots. Compare the entire snapshot before reusing a draft.
public struct PricingSource: Identifiable, Equatable, Codable, Sendable {
    public enum Kind: String, CaseIterable, Codable, Sendable { case meeting, row }

    public let id: Kind
    public let revision: String
    public let title: String
    public let date: String
    public let locator: String
    public let quote: String
    public let cents: Int?
    public let effectiveDate: String?

    public init(id: Kind, revision: String, title: String, date: String, locator: String,
                quote: String, cents: Int?, effectiveDate: String?) {
        self.id = id
        self.revision = revision
        self.title = title
        self.date = date
        self.locator = locator
        self.quote = quote
        self.cents = cents
        self.effectiveDate = effectiveDate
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
