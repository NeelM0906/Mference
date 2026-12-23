import Foundation
import Testing
@testable import MferenceAppCore

@MainActor @Suite struct SelectedSearchTests {
    private func review() -> SelectedReview {
        SelectedReview(engine: ScriptedEngineService(), model: .gemma4_12b,
                       store: .init(url: URL.temporaryDirectory.appending(path: UUID().uuidString)))
    }

    @Test func editingSearchTextClearsDisplayedHitsWithoutEndingPreparation() async {
        let flow = review()
        flow.addText("Cedar grove")
        flow.addText("Birch forest")
        let selection = flow.sources
        await flow.setPreparation(true)
        await flow.findMatches("cedar")
        #expect(flow.matches.map(\.text) == ["Cedar grove"])

        // The field changed, but the replacement query hasn't been submitted.
        flow.clearMatches()
        #expect(flow.matches.isEmpty)
        #expect(flow.preparingEnabled && flow.sources == selection)
        await flow.findMatches("birch")
        #expect(flow.matches.map(\.text) == ["Birch forest"])

        await flow.setPreparation(false)
        #expect(!flow.preparingEnabled && flow.matches.isEmpty)
        await flow.findMatches("cedar")
        #expect(flow.matches.isEmpty)
    }

    @Test(arguments: [1, 2])
    func editInvalidatesPendingSearchBeforeAndAfterLookup(validation: Int) async throws {
        let flow = review()
        let item = try #require(SelectedTextAdapter.source("Cedar grove", id: UUID()))
        var checks = 0
        flow.add(.init(source: item) { [weak flow] in
            checks += 1
            if checks == validation { flow?.clearMatches() }
            return true
        })
        await flow.setPreparation(true)
        checks = 0 // Only count permission checks made by this search.
        await flow.findMatches("cedar")
        #expect(checks >= validation)
        #expect(flow.preparingEnabled && flow.matches.isEmpty)
        await flow.findMatches("grove")
        #expect(flow.matches == [item])
    }

    @Test func optOutAndReenableCannotPublishAnAlreadyComputedHit() async throws {
        let flow = review()
        let item = try #require(SelectedTextAdapter.source("Cedar grove", id: UUID()))
        let (started, start) = AsyncStream<Void>.makeStream()
        let (resume, release) = AsyncStream<Void>.makeStream()
        var checks = 0
        flow.add(.init(source: item) {
            checks += 1
            // Suspend the final access check with the old result ready to display.
            if checks == 2 {
                start.finish()
                for await _ in resume {}
            }
            return true
        })
        await flow.setPreparation(true)
        checks = 0
        let pending = Task {
            defer { start.finish() }
            await flow.findMatches("cedar")
        }
        for await _ in started {}
        #expect(checks == 2)
        await flow.setPreparation(false)
        await flow.setPreparation(true)
        release.finish()
        await pending.value
        #expect(flow.preparingEnabled && flow.matches.isEmpty)
        await flow.findMatches("cedar")
        #expect(flow.matches == [item])
    }
}

extension SelectedSearchTests {
    @Test func optInDropsRevokedSourcesBeforeIndexingAnyNewSelection() async throws {
        let flow = review()
        let item = try #require(SelectedTextAdapter.source("Unpublished text", id: UUID()))
        final class Permission { var valid = true }
        let permission = Permission()
        flow.add(.init(source: item) { permission.valid })
        permission.valid = false
        await flow.setPreparation(true)
        #expect(flow.sources.isEmpty && flow.matches.isEmpty)
        flow.addText("Allowed text")
        await flow.findMatches("text")
        #expect(flow.matches.map(\.text) == ["Allowed text"])
    }

    @Test func oversizeQueryClearsMatchesWithoutReadingFiles() async throws {
        let flow = review()
        let item = try #require(SelectedTextAdapter.source("Harbor", id: UUID()))
        var reads = 0
        flow.add(.init(source: item) { reads += 1; return true })
        await flow.setPreparation(true)
        await flow.findMatches("harbor")
        try #require(flow.matches == [item])
        let before = reads
        await flow.findMatches(String(repeating: "🌙", count: 2049))
        #expect(flow.matches.isEmpty && flow.message != nil && reads == before)
    }

    @Test func unindexableMultiScalarTextLeavesTheAuthorizedSelectionIntact() async {
        let flow = review()
        flow.addText("A" + String(repeating: "\u{301}", count: 132_000))
        await flow.setPreparation(true)
        #expect(flow.sources.count == 1 && !flow.preparingEnabled)
        #expect(flow.message?.contains("256 KiB") == true)
    }

    @Test func oversizedPasteIsRejectedBeforeHashingOrReplacingTheCurrentSelection() {
        let flow = review()
        flow.addText("Keep")
        let oversized = String(repeating: "🌙", count: 1024 * 1024 + 1)
        flow.addText(oversized)
        #expect(flow.sources.map(\.text) == ["Keep"])
        #expect(flow.message != nil)
        #expect(SelectedTextAdapter.source(oversized, id: UUID()) == nil)
    }

    @Test func cancellingResumeStillEvictsKnownRevocations() async throws {
        let flow = review()
        let first = try #require(SelectedTextAdapter.source("Maple cabin", id: UUID()))
        let second = try #require(SelectedTextAdapter.source("Harbor", id: UUID()))
        final class Permission { var valid = true }
        let permission = Permission()
        flow.add(.init(source: first) { permission.valid })
        flow.add(.init(source: second) {
            if !permission.valid { withUnsafeCurrentTask { $0?.cancel() } }
            return true
        })
        await flow.setPreparation(true)
        await flow.findMatches("Maple")
        try #require(flow.matches == [first])
        permission.valid = false
        await Task { await flow.resume() }.value
        #expect(!flow.sources.contains(first) && flow.matches.isEmpty)
        flow.close()
    }
}
