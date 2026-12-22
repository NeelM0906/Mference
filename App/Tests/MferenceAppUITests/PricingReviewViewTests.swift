import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

@MainActor
@Suite struct PricingReviewViewTests {
    @Test func disabledComparisonExplainsIncompleteSources() throws {
        let meeting = try #require(PricingExample.sources.first { $0.id == .meeting })
        let missing = PricingFlow(sources: [meeting], store: .privateSession)
        #expect(!missing.canCompare)
        #expect(PricingReviewView(model: missing, back: {}).comparisonPrompt.contains("pricing sheet"))

        let partial = PricingSource(origin: .sheet(attachment: UUID(), row: 2, key: "CEDAR-1"),
                                   revision: "v1", title: "Missing amount", date: "2026-12-12",
                                    quote: "Cedar,,", cents: nil, effectiveDate: nil)
        let flow = PricingFlow(sources: [meeting, partial], store: .privateSession)
        flow.toggle(meeting)
        flow.toggle(partial)
        #expect(!flow.canCompare)
        #expect(PricingReviewView(model: flow, back: {}).comparisonPrompt.contains(partial.title))
    }

    @Test func citationsOnlyAppearAfterComparisonAndClearOnRemoval() throws {
        let flow = PricingFlow(store: .privateSession)
        let view = PricingReviewView(model: flow, back: {})
        let meeting = try #require(flow.sources.first { $0.id == .meeting })
        flow.toggle(meeting)
        #expect(view.citations.isEmpty)
        #expect(!flow.canCompare)
        flow.toggle(try #require(flow.sources.first { $0.id == .row }))
        #expect(view.citations.isEmpty)
        try HarnessSnapshotTests.render(view, name: "Cedar-sources", size: FindMetrics.panelSize)
        flow.compare()
        #expect(view.citations == flow.sources)
        #expect(!view.showingArchive)
        #expect(!view.requiresConfirmation(for: .cancel))
        try HarnessSnapshotTests.render(view, name: "Cedar-conflict", size: FindMetrics.panelSize)
        flow.choose(meeting)
        flow.body += " Please confirm."
        #expect(view.requiresConfirmation(for: .toggle(meeting)))
        #expect(view.requiresConfirmation(for: .cancel))
        flow.toggle(meeting)
        #expect(view.citations.isEmpty)
    }

    @Test func revokedSourceOpensOnlyAsASavedExcerptAfterRestart() throws {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        let flow = PricingFlow(store: .init(url: file))
        let row = try #require(flow.sources.first { $0.id == .row })
        for source in flow.sources { flow.toggle(source) }
        flow.compare()
        flow.choose(row)
        flow.body += "\nPlease confirm before Friday."
        flow.save()
        try #require(flow.isSaved)

        let reopened = PricingFlow(store: .init(url: file))
        let view = PricingReviewView(model: reopened, back: {})
        reopened.reopen()
        #expect(!view.requiresConfirmation(for: .cancel))
        #expect(view.requiresConfirmation(for: .forget))
        #expect(!view.showingArchive)
        #expect(reopened.body == flow.body)
        try HarnessSnapshotTests.render(view, name: "Cedar-draft", size: FindMetrics.panelSize)
        reopened.body = reopened.body.replacingOccurrences(of: "$150", with: "$1500")
        #expect(reopened.priceWarning != nil)
        try HarnessSnapshotTests.render(view, name: "Cedar-wrong-price", size: FindMetrics.panelSize)
        #expect(view.requiresConfirmation(for: .save))
        #expect(view.requiresConfirmation(for: .revoke(row)))
        reopened.body = flow.body
        reopened.revoke(row)
        reopened.reopen()
        #expect(view.showingArchive)
        #expect(view.citations.contains(row))
        #expect(!reopened.sources.contains(row))
        try HarnessSnapshotTests.render(view, name: "Cedar-revoked-dark",
                                        size: CGSize(width: 420, height: 1100), colorScheme: .dark)
        reopened.forget()
        #expect(view.citations.isEmpty)
    }
}
