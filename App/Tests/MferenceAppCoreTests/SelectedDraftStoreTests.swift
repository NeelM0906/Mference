import Foundation
import MferenceAppCore
import Testing

@Suite struct SelectedDraftStoreTests {
    private let directory = URL.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
    private var url: URL { directory.appending(path: "Review.json") }

    private func draft(_ text: String) -> SelectedDraft {
        let source = SelectedSource(id: UUID(), kind: .file, title: "Seats.csv", locator: "Row 3",
                                    text: "Cedar,$120", revision: "rev-3", isPartial: true)
        return SelectedDraft(sources: [source], question: "What changed?", text: text, model: .gemma4_12b)
    }

    @Test func explicitSavePersistsOnlyTheDisplayedSelectionAndLatestEdit() throws {
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = SelectedDraftStore(url: url)
        #expect(store.allowsSaving)
        #expect(!store.hasFile)
        #expect(try store.load() == nil)
        #expect(!FileManager.default.fileExists(atPath: directory.path))
        try store.save(draft("Superseded answer"))
        let edited = draft("Please confirm the price [1].\nThanks.")
        try store.save(edited)
        #expect(store.hasFile)
        #expect(try SelectedDraftStore(url: url).load() == edited)
        let bytes = try Data(contentsOf: url)
        let object = try #require(try JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        #expect(Set(object.keys) == ["sources", "question", "text", "model"])
        let sources = try #require(object["sources"] as? [[String: Any]])
        let first = try #require(sources.first)
        #expect(Set(first.keys) == ["id", "kind", "title", "locator", "revision", "text", "isPartial"])
        #expect(!String(decoding: bytes, as: UTF8.self).contains("Superseded answer"))
        #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path) == [url.lastPathComponent])
    }

    @Test func forgettingTheReviewLeavesTheExampleArchiveIntact() throws {
        defer { try? FileManager.default.removeItem(at: directory) }
        let cedarURL = directory.appending(path: "Cedar.json")
        let cedar = PricingDraftStore(url: cedarURL)
        let example = PricingDraft(sources: PricingExample.sources, choice: .meeting, body: "Example")
        try cedar.save(example)
        #expect(try JSONDecoder().decode(PricingDraft.self, from: Data(contentsOf: cedarURL)) == example)
        let store = SelectedDraftStore(url: url)
        try store.save(draft("Draft"))
        try store.forget()
        try store.forget()
        #expect(!store.hasFile)
        #expect(try store.load() == nil)
        #expect(try cedar.load() == example)
    }

    @Test func aPrivateReviewCannotReadOrWriteADraft() throws {
        let store = SelectedDraftStore.privateSession
        #expect(!store.allowsSaving)
        #expect(!store.hasFile)
        #expect(try store.load() == nil)
        #expect(throws: (any Error).self) { try store.save(draft("Private")) }
        try store.forget()
        #expect(try store.load() == nil)
    }

    @Test func unreadableArchiveRemainsAvailableForDeliberateRemoval() throws {
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("{".utf8).write(to: url)
        let store = SelectedDraftStore(url: url)
        #expect(throws: DecodingError.self) { _ = try store.load() }
        #expect(store.hasFile)
        try store.forget()
        #expect(!store.hasFile)
    }
}
