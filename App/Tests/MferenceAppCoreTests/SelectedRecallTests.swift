import Foundation
import Synchronization
import Testing
@testable import MferenceAppCore

@Suite struct SelectedRecallTests {
    private func source(_ text: String, id: UUID = UUID(), kind: SelectedSource.Kind = .note,
                        title: String = "Fixture", locator: String = "synthetic", revision: String = "v1",
                        partial: Bool = false) -> SelectedSource {
        SelectedSource(id: id, kind: kind, title: title, locator: locator, text: text,
                       revision: revision, isPartial: partial)
    }

    @Test func onlyPreparedSelectionsCanMatch() async {
        let recall = SelectedRecall()
        let selected = source("See https://example.invalid/report", kind: .text, locator: "hidden")
        let other = source("Report", kind: .file)
        #expect(await recall.search("report", in: [selected]).isEmpty)
        await recall.prepare([selected])
        #expect(await recall.search("report", in: [other, selected]) == [selected])
        #expect(await recall.search("hidden", in: [selected]).isEmpty)
        #expect(await recall.search("  ?! ", in: [selected]).isEmpty)
        #expect(await recall.search("port", in: [selected]).isEmpty)
        await recall.reset()
        #expect(await recall.search("report", in: [selected]).isEmpty)
    }

    @Test func ranksOriginalsByBestExcerptThenTitleAndKeepsCitationOrderForTies() async {
        let recall = SelectedRecall()
        let filler = String(repeating: "unrelated ", count: 500)
        let scattered = source("budget " + filler + "café")
        let together = source(filler + "Café budget", kind: .transcript, partial: true)
        let title = source("Details", kind: .event, title: "Café Budget")
        let single = source("Budget budget budget", kind: .mail)
        let tie = source("Budget")
        let scope = [scattered, single, together, tie, title]
        await recall.prepare(scope)
        let hits = await recall.search("What is the CAFE budget?", in: scope)
        #expect(hits == [title, together, scattered, single, tie])
        #expect(await recall.search("budget", in: [tie, single]) == [tie, single])
    }

    @Test func excerptBoundaryKeepsWordsTogether() async {
        let recall = SelectedRecall()
        let filler = String(repeating: " ", count: FindText.chunkCharacters - 3)
        let long = source(filler + "Lantern " + String(repeating: "filler ", count: 3_000) + "Quartz")
        await recall.prepare([long])
        #expect(await recall.search("lantern", in: [long]) == [long])
        #expect(await recall.search("lan", in: [long]).isEmpty)
        #expect(await recall.search("quartz", in: [long]) == [long])
    }

    @Test func incrementalPreparationDropsRemovedSourcesAndOnlyRebuildsChanges() async {
        let built = Mutex<[UUID]>([])
        let recall = SelectedRecall { id in built.withLock { $0.append(id) } }
        let first = source("Lotus")
        let second = source("Cedar")
        let changed = source("Birch", id: second.id, revision: "v2")
        await recall.prepare([first])
        await recall.prepare([second, first])
        await recall.prepare([first, second])
        await recall.prepare([changed])
        #expect(built.withLock { $0 } == [first.id, second.id, changed.id])
        #expect(await recall.search("lotus cedar", in: [first, changed]).isEmpty)
        #expect(await recall.search("birch", in: [changed]) == [changed])
        await recall.prepare([])
        #expect(await recall.search("birch", in: [changed]).isEmpty)
    }

    @Test func evenAnEmptyQueryRevokesMissingSourcesUntilPreparedAgain() async {
        let recall = SelectedRecall()
        let keep = source("Cedar")
        let remove = source("Cedar", kind: .mail)
        await recall.prepare([keep, remove])
        #expect(await recall.search("", in: [keep]).isEmpty)
        #expect(await recall.search("cedar", in: [keep, remove]) == [keep])
        await recall.prepare([keep, remove])
        #expect(await recall.search("cedar", in: [keep, remove]) == [keep, remove])
    }

    @Test func staleOrAmbiguousIdentitiesCannotReviveAnEntry() async {
        let recall = SelectedRecall()
        let original = source("Cedar")
        let id = original.id
        for replacement in [
            source("Cedar", id: id, revision: "v2"),
            source("Cedar", id: id, locator: "different"),
            source("Cedar", id: id, kind: .mail),
            source("Cedar", id: id, title: "Different"),
            source("Cedar", id: id, partial: true),
            source("Birch", id: id),
        ] {
            await recall.prepare([original])
            #expect(await recall.search("cedar", in: [replacement]).isEmpty)
            #expect(await recall.search("cedar", in: [original]).isEmpty)
            await recall.prepare([original, replacement])
            #expect(await recall.search("cedar", in: [original]).isEmpty)
        }
    }

    @Test func cancellationDuringPreparationDiscardsThePendingIndex() async {
        let first = source("Cedar")
        let second = source("Birch")
        let recall = SelectedRecall { id in
            if id == second.id { withUnsafeCurrentTask { $0?.cancel() } }
        }
        let task = Task { await recall.prepare([first, second]) }
        await task.value
        #expect(task.isCancelled)
        #expect(await recall.search("cedar birch", in: [first, second]).isEmpty)
    }

    @Test func cancelledQueryReturnsNoResults() async {
        let recall = SelectedRecall()
        let selected = source("Cedar")
        await recall.prepare([selected])
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return await recall.search("cedar", in: [selected])
        }
        #expect(await task.value.isEmpty)
    }

    @Test func cancelledSearchCannotEvictTheCurrentRevision() async {
        let recall = SelectedRecall()
        let old = source("Cedar")
        let current = source("Birch", id: old.id, revision: "v2")
        await recall.prepare([current])
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return await recall.search("cedar", in: [old])
        }
        #expect(await task.value.isEmpty)
        #expect(await recall.search("birch", in: [current]) == [current])
    }

    @Test func lateSearchCannotReturnSharedHitsOrEvictNewEntries() async {
        let recall = SelectedRecall()
        let shared = source("Cedar")
        let original = source("Cedar", kind: .file)
        let revised = source("Birch", id: original.id, kind: .file, revision: "v2")
        await recall.prepare([shared, original], version: 1)
        await recall.prepare([shared, revised], version: 2)
        #expect(await recall.search("cedar", in: [shared, original], version: 1).isEmpty)
        #expect(await recall.search("birch", in: [shared, revised], version: 2) == [revised])
    }

    @Test func pruneEvictsBeforeValidationAndOnlyPreparationCanAddOrReplace() async {
        let built = Mutex<[UUID]>([])
        let recall = SelectedRecall { id in built.withLock { $0.append(id) } }
        let keep = source("Cedar")
        let removed = source("Cedar", kind: .mail)
        let original = source("Cedar grove")
        let revised = source("Cedar", id: original.id, partial: true)
        let added = source("Cedar", kind: .event)
        let old = [keep, removed, original]
        let next = [keep, revised, added]
        await recall.prepare(old, version: 1)
        await recall.prune(to: next, version: 2)
        #expect(await recall.search("cedar", in: old, version: 2) == [keep])
        #expect(await recall.search("cedar", in: next, version: 2) == [keep])
        #expect(built.withLock { $0 } == old.map(\.id))
        await recall.prepare(next, version: 3)
        #expect(built.withLock { $0 } == old.map(\.id) + [revised.id, added.id])
        #expect(await recall.search("cedar", in: next, version: 3) == next)
    }

    @Test func stalePruneAndSearchCannotEvictOrExposeNewerSelections() async {
        let recall = SelectedRecall()
        let keep = source("Cedar")
        let added = source("Cedar")
        await recall.prepare([keep], version: 2)
        await recall.prune(to: [keep, added], version: 3)
        await recall.prune(to: [], version: 1)
        #expect(await recall.search("cedar", in: [keep], version: 2).isEmpty)
        #expect(await recall.search("cedar", in: [keep], version: 3) == [keep])
        await recall.prepare([keep, added], version: 4)
        await recall.prune(to: [], version: 3)
        #expect(await recall.search("cedar", in: [keep], version: 3).isEmpty)
        #expect(await recall.search("cedar", in: [keep, added], version: 4) == [keep, added])
        await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            await recall.prune(to: [], version: 5)
        }.value
        #expect(await recall.search("cedar", in: [keep, added], version: 4).isEmpty)
        #expect(await recall.search("cedar", in: [keep, added], version: 5).isEmpty)
    }

    @Test(arguments: [true, false])
    func pendingSelectionCannotPublishPartialHitsOrRestoreRevokedMail(pruneFirst: Bool) async {
        let keep = source("Cedar")
        let mail = source("Cedar", kind: .mail)
        let (started, start) = AsyncStream<Void>.makeStream()
        let (resume, finish) = AsyncStream<Void>.makeStream()
        let recall = SelectedRecall { id in
            guard id == mail.id else { return }
            start.finish()
            for await _ in resume {}
        }
        await recall.prepare([keep], version: 1)
        let pending = Task {
            defer { start.finish() }
            await recall.prepare([keep, mail], version: 2)
        }
        for await _ in started {}
        #expect(await recall.search("cedar", in: [keep, mail], version: 2).isEmpty)
        if pruneFirst {
            // The pending mail has no completed index to retain.
            await recall.prune(to: [keep, mail], version: 3)
        } else {
            await recall.prepare([keep], version: 3)
        }
        finish.finish()
        await pending.value
        #expect(await recall.search("cedar", in: [keep, mail], version: 3) == [keep])
    }

    @Test func permissionLossAndOptOutFenceQueuedWorkAcrossReenable() async {
        let recall = SelectedRecall()
        let keep = source("Cedar")
        let revoked = [source("Cedar", kind: .mail), source("Cedar", kind: .event)]
        let all = [keep] + revoked
        await recall.prepare(all, version: 1)
        await recall.prepare([keep], version: 2)
        await recall.prepare(all, version: 1)
        #expect(await recall.search("cedar", in: all, version: 2) == [keep])
        await recall.reset(version: 3)
        await recall.prepare(all, version: 2)
        #expect(await recall.search("cedar", in: all).isEmpty)
        await recall.prepare([keep], version: 4)
        await recall.reset(version: 3)
        #expect(await recall.search("cedar", in: [keep], version: 2).isEmpty)
        #expect(await recall.search("cedar", in: [keep], version: 4) == [keep])
    }

    @Test func cancelledPreparationDoesNotConsumeTheNextSelectionVersion() async {
        let cancelled = source("Cedar")
        let current = source("Birch")
        let recall = SelectedRecall { id in
            if id == cancelled.id { withUnsafeCurrentTask { $0?.cancel() } }
        }
        let task = Task { await recall.prepare([cancelled], version: 1) }
        await task.value
        #expect(task.isCancelled)
        await recall.prepare([current], version: 2)
        #expect(await recall.search("birch", in: [current], version: 2) == [current])
    }

    @Test func oversizedSelectionsAreRejectedBeforeIndexingAndQueriesNeverMatchPrefixes() async {
        let built = Mutex<[UUID]>([])
        let recall = SelectedRecall { id in built.withLock { $0.append(id) } }
        let keep = source("Cedar")
        await recall.prepare([keep])
        let oversized = String(repeating: "🌲", count: SelectedRecall.maxSelectionBytes / 8 + 1)
        await recall.prepare([keep, source(oversized), source("Cedar", title: oversized)])
        #expect(await recall.search("cedar", in: [keep]).isEmpty)
        let tooMany = (0...ChatAttachmentReader.maxAttachments).map { _ in source("Cedar") }
        await recall.prepare(tooMany)
        #expect(built.withLock { $0 } == [keep.id])
        await recall.prepare([keep])
        let query = "cedar" + String(repeating: " ", count: SelectedRecall.maxQueryBytes)
        #expect(await recall.search(query, in: [keep]).isEmpty)
        #expect(await recall.search("cedar", in: [keep]) == [keep])
    }

    @Test(arguments: [true, false])
    func supersededWorkCannotOverwriteNewRevision(resetFirst: Bool) async {
        let old = source("Cedar")
        let current = source("Birch", id: old.id, revision: "v2")
        let (started, start) = AsyncStream<Void>.makeStream()
        let (resume, finish) = AsyncStream<Void>.makeStream()
        let first = Mutex(true)
        let recall = SelectedRecall { _ in
            let suspend = first.withLock { flag in
                defer { flag = false }
                return flag
            }
            guard suspend else { return }
            start.finish()
            for await _ in resume {}
        }
        let task = Task { await recall.prepare([old]) }
        for await _ in started {}
        if resetFirst { await recall.reset() }
        await recall.prepare([current])
        finish.finish()
        await task.value
        #expect(await recall.search("cedar", in: [current]).isEmpty)
        #expect(await recall.search("birch", in: [current]) == [current])
    }
}
