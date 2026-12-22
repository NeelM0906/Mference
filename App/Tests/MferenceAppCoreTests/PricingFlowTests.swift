import Foundation
import Testing
@testable import MferenceAppCore

@MainActor
@Suite struct PricingFlowTests {
    @Test func compareCorrectReopenAndRevoke() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = PricingDraftStore(url: url)
        defer { try? store.forget() }
        let flow = PricingFlow(store: store)
        let meeting = try #require(flow.sources.first { $0.id == .meeting })
        let row = try #require(flow.sources.first { $0.id == .row })
        #expect(flow.selected.isEmpty)
        flow.toggle(row)
        flow.compare()
        #expect(flow.review.isEmpty)
        flow.toggle(meeting)
        flow.compare()
        #expect(flow.review == [meeting, row])
        #expect(meeting.date == "2026-12-10")
        #expect(meeting.quote.contains("$120"))
        #expect(row.date == "2026-12-12")
        #expect(row.quote.contains("150"))
        #expect(row.effectiveDate == nil)
        #expect(flow.choice == nil)
        #expect(flow.body.isEmpty)
        flow.choose(row)
        #expect(flow.body.contains("$150"))
        flow.choose(meeting)
        #expect(flow.body.contains("$120"))
        #expect(!flow.body.contains("$150"))
        #expect(flow.body.contains("effective date"))
        #expect(flow.priceWarning == nil)
        let proposed = flow.body
        flow.body = proposed.replacingOccurrences(of: "$120", with: "$1200")
        #expect(flow.priceWarning?.contains("$120 per seat") == true)
        flow.body = proposed + "\nPlease confirm by Friday."
        #expect(flow.priceWarning == nil)
        #expect(try store.load() == nil)
        flow.save()
        #expect(flow.isSaved)
        let tomorrow = PricingFlow(store: PricingDraftStore(url: url))
        #expect(tomorrow.body.isEmpty)
        tomorrow.reopen()
        #expect(tomorrow.body == flow.body)
        #expect(tomorrow.choice == .meeting)
        #expect(tomorrow.review == [meeting, row])
        tomorrow.revoke(row)
        #expect(!tomorrow.canCompare)
        #expect(!tomorrow.canSave)
        #expect(tomorrow.review.isEmpty)
        tomorrow.reopen()
        #expect(tomorrow.savedSources == [meeting, row])
        #expect(tomorrow.review.isEmpty)
        #expect(!tomorrow.canSave)
        #expect(tomorrow.message?.contains("revoked") == true)
        tomorrow.forget()
        #expect(try store.load() == nil)
        #expect(tomorrow.savedSources.isEmpty)
        #expect(tomorrow.body.isEmpty)
    }
}

extension PricingFlowTests {
    @Test func damagedArchiveDoesNotClaimSuccessAndSaveCanRetry() throws {
        let url = URL.temporaryDirectory.appending(path: UUID().uuidString)
        let store = PricingDraftStore(url: url)
        defer { try? store.forget() }
        let flow = PricingFlow(store: store)
        for source in flow.sources { flow.toggle(source) }
        flow.compare()
        flow.choose(try #require(flow.review.first))
        flow.body += "\nCheck again on Friday."
        flow.save()
        try #require(flow.isSaved)
        let edit = flow.body
        try Data("{".utf8).write(to: url)
        flow.reopen()
        #expect(!flow.isSaved)
        #expect(flow.canSave)
        #expect(flow.body == edit)
        flow.save()
        #expect(try store.load()?.body == edit)
        try store.save(.init(sources: [], choice: .row, body: edit))
        flow.reopen()
        #expect(!flow.isSaved)
        #expect(flow.body == edit)
        #expect(flow.canSave)
    }

    @Test func changedRevisionOrMissingRowAfterRestartCannotJustifyTheDraft() throws {
        let url = URL.temporaryDirectory.appending(path: UUID().uuidString)
        let store = PricingDraftStore(url: url)
        defer { try? store.forget() }
        let meeting = try #require(PricingExample.sources.first { $0.id == .meeting })
        let row = try #require(PricingExample.sources.first { $0.id == .row })
        let updated = PricingSource(id: .row, revision: row.revision + "-2", title: row.title,
                                    date: row.date, locator: row.locator, quote: row.quote,
                                    cents: row.cents, effectiveDate: nil)
        let draft = PricingDraft(sources: [meeting, row], choice: .row, body: "Review the price.")
        try store.save(draft)
        for available in [[meeting, updated], [meeting]] {
            let flow = PricingFlow(sources: available, store: store)
            flow.reopen()
            #expect(flow.savedSources == draft.sources)
            #expect(flow.review.isEmpty)
            #expect(flow.selected.isEmpty)
            #expect(flow.choice == nil)
            flow.choose(row)
            flow.save()
            #expect(!flow.canSave)
            #expect(try store.load() == draft)
            flow.toggle(meeting)
            #expect(flow.body.isEmpty)
            #expect(flow.savedSources.isEmpty)
        }
    }

    @Test func invalidPartialOrMatchingEvidenceNeverCreatesAConflict() throws {
        let meeting = try #require(PricingExample.sources.first { $0.id == .meeting })
        let row = try #require(PricingExample.sources.first { $0.id == .row })
        func changed(_ cents: Int?, text: String) -> PricingSource {
            PricingSource(id: .row, revision: "2", title: row.title, date: row.date,
                          locator: row.locator, quote: text, cents: cents, effectiveDate: nil)
        }
        for input in [[meeting], [meeting, row, row], [meeting, changed(nil, text: "Unknown")],
                      [meeting, changed(100, text: "  ")], [meeting, changed(12_000, text: "$120")]] {
            let flow = PricingFlow(sources: input, store: .privateSession)
            for source in flow.sources { flow.toggle(source) }
            flow.compare()
            flow.choose(meeting)
            #expect(flow.review.isEmpty)
            #expect(flow.message != nil)
            #expect(flow.priceChange == nil)
            #expect(flow.body.isEmpty)
        }
    }

    @Test func removalAndCancelInvalidateClaimsWithoutWriting() throws {
        let url = URL.temporaryDirectory.appending(path: UUID().uuidString)
        let store = PricingDraftStore(url: url)
        defer { try? store.forget() }
        let flow = PricingFlow(store: store)
        for source in flow.sources { flow.toggle(source) }
        flow.compare()
        #expect(flow.priceChange == "The sheet lists $30 more per seat.")
        let row = try #require(flow.review.last)
        flow.choose(row)
        flow.body += " My edit."
        flow.choose(row)
        flow.compare()
        #expect(flow.hasEdits)
        flow.toggle(row)
        flow.choose(row)
        #expect(flow.choice == nil)
        #expect(flow.body.isEmpty)
        flow.revoke(row)
        flow.toggle(row)
        #expect(!flow.canCompare)
        flow.restore()
        #expect(flow.sources == PricingExample.sources)
        #expect(flow.selected.isEmpty)
        for source in flow.sources { flow.toggle(source) }
        flow.compare()
        flow.choose(row)
        flow.cancel()
        flow.save()
        #expect(try store.load() == nil)
    }
}
