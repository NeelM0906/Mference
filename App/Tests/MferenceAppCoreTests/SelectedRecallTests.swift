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
