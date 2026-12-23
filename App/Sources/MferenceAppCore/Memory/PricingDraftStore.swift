import Foundation

/// One explicitly saved, unsent example. Excerpts travel with the edit so
/// reopening can compare them to today's sources without teaching Memory.
public struct PricingDraftStore: Sendable {
    private let archive: LocalDraftStore<PricingDraft>

    public static var standard: Self {
        Self(url: AppStorageLocation.applicationSupport.appending(path: "PricingExampleDraft.json"))
    }

    public init(url: URL) { archive = LocalDraftStore(url: url) }

    public static let privateSession = Self()
    private init() { archive = LocalDraftStore(url: nil) }

    public var allowsSaving: Bool { archive.allowsSaving }
    public var hasFile: Bool { archive.hasFile }
    public func save(_ draft: PricingDraft) throws { try archive.save(draft) }
    public func load() throws -> PricingDraft? { try archive.load() }
    public func forget() throws { try archive.forget() }
}
