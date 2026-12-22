import Foundation
import MferenceAppCore
import Testing

@Suite struct PricingDraftStoreTests {
    private let directory = URL.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
    private var url: URL { directory.appending(path: "Draft.json") }

    private func draft(_ body: String) -> PricingDraft {
        PricingDraft(sources: PricingExample.sources, choice: .meeting, body: body)
    }

    @Test func reopeningRestoresOnlyTheLatestEditAndItsSourceSnapshots() throws {
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = PricingDraftStore(url: url)
        #expect(store.allowsSaving)
        #expect(!store.hasFile)
        #expect(try store.load() == nil)
        #expect(!FileManager.default.fileExists(atPath: directory.path))
        try store.save(draft("Please check the price."))
        #expect(store.hasFile)
        // This old row differs from today's example. Reopening must not
        // silently replace it with the current revision.
        let meeting = try #require(PricingExample.sources.first { $0.id == .meeting })
        let oldRow = PricingSource(origin: .sheet(attachment: UUID(), row: 2, key: "CEDAR-1"),
                                   revision: "previous", title: "Pricing",
                                   date: "2026-12-09", quote: "CEDAR-1,$110,",
                                   cents: 11_000, effectiveDate: nil)
        let corrected = PricingDraft(sources: [meeting, oldRow], choice: .row,
                                     body: "Hi team,\nCan we confirm $110 per seat and the effective date?\n")
        try store.save(corrected)
        try store.save(corrected)
        #expect(try PricingDraftStore(url: url).load() == corrected)
        #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path) == [url.lastPathComponent])
    }

    @Test func forgettingTwiceRemovesOnlyTheSavedCopy() throws {
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = PricingDraftStore(url: url)
        try store.save(draft("Is this still current?"))
        let sibling = directory.appending(path: "Unrelated.txt")
        try Data("untouched".utf8).write(to: sibling)
        try store.forget()
        #expect(!store.hasFile)
        try store.forget()
        #expect(try PricingDraftStore(url: url).load() == nil)
        #expect(try Data(contentsOf: sibling) == Data("untouched".utf8))
    }

    @Test func aPrivateSessionCannotPersistOrRetrieveADraft() throws {
        let store = PricingDraftStore.privateSession
        let privateDraft = draft("Private edit")
        #expect(!store.allowsSaving)
        #expect(!store.hasFile)
        #expect(try store.load() == nil)
        #expect(throws: (any Error).self) { try store.save(privateDraft) }
        try store.forget()
        #expect(try store.load() == nil)
    }

    @Test func aDamagedDraftIsReportedAndCanBeForgotten() throws {
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let truncated = Data("{".utf8)
        try truncated.write(to: url)
        let store = PricingDraftStore(url: url)
        #expect(store.hasFile)
        #expect(throws: DecodingError.self) { _ = try store.load() }
        #expect(try Data(contentsOf: url) == truncated)
        try store.forget()
        #expect(try store.load() == nil)
    }

    @Test func aDirectoryInPlaceOfTheDraftCannotBeOverwrittenOrDeleted() throws {
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        let sibling = url.appending(path: "Unrelated.txt")
        try Data("untouched".utf8).write(to: sibling)
        let store = PricingDraftStore(url: url)
        #expect(!store.hasFile)
        let edit = draft("Lost edit")
        #expect(throws: (any Error).self) { try store.save(edit) }
        #expect(throws: (any Error).self) { try store.forget() }
        #expect(try Data(contentsOf: sibling) == Data("untouched".utf8))
    }
}
