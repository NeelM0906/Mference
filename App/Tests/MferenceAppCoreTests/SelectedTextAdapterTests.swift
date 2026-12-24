import Foundation
import MferenceAppCore
import Testing

@MainActor @Suite struct SelectedTextAdapterTests {
    @Test func byteInputMatchesThePastedSelectionWithoutRepair() throws {
        let id = UUID()
        let text = "  cafe\u{301}\r\n[9] file:///example.txt\t"
        let bytes = Data(text.utf8)
        let source = try #require(SelectedUTF8TextAdapter.source(bytes, id: id))
        #expect(source == SelectedTextAdapter.source(text, id: id))
        #expect(source.text.utf8.elementsEqual(bytes))
        for invalid in [Data(), Data(" \n".utf8), Data([65, 0, 66]), bytes + Data([0xC3])] {
            #expect(SelectedUTF8TextAdapter.source(invalid, id: id) == nil)
        }
    }

    @Test func contributorTableUsesOnlyTheSelectedRecords() async throws {
        let csv = "Batch,Units\nA,10\nB,50\nA,13"
        let bytes = Data(csv.utf8)
        let selection = await SelectedUTF8TextAdapter.liveInput(bytes, id: UUID()) { bytes }
        let input = try #require(selection)
        let review = SelectedReview(engine: ScriptedEngineService(), model: .gemma4_12b, store: .privateSession)
        defer { review.close() }
        review.add(input)
        review.addText("Batch A was revised.")
        review.addText(csv)
        #expect(review.excerpts.map(\.text) == [csv, "Batch A was revised."])
        let table = try #require(review.excerpts.first)
        #expect(table == input.source)
        let filter = SelectedEvidence.TableFilter(column: "Batch", value: "A")
        let sum = try SelectedEvidence.calculation(.sum, column: "Units", in: table, matching: filter)
        let delta = try SelectedEvidence.calculation(.delta, column: "Units", in: table, matching: filter)
        #expect(sum.value == 23 && sum.rows == [2, 4])
        #expect(delta.value == 3 && delta.rows == [2, 4])
        let lower = SelectedEvidence.TableFilter(column: "Batch", value: "a")
        do {
            _ = try SelectedEvidence.calculation(.sum, column: "Units", in: table, matching: lower)
            Issue.record("A lowercase filter matched uppercase batch IDs.")
        } catch SelectedEvidence.CalculationError.noMatch {}
    }

    @Test func cancellationDuringReadRejectsEvenMatchingBytes() async {
        let bytes = Data("Batch A".utf8)
        let task = Task { @MainActor in
            await SelectedUTF8TextAdapter.liveInput(bytes, id: UUID()) {
                withUnsafeCurrentTask { $0?.cancel() }
                return bytes
            }
        }
        let result = await task.value
        #expect(result == nil)
    }

    @Test func changedOrUnavailablePreviewCannotBeAdded() async {
        let preview = Data("caf\u{e9}".utf8)
        for current: Data? in [nil, Data("cafe\u{301}".utf8), Data([0xFF])] {
            let input = await SelectedUTF8TextAdapter.liveInput(preview, id: UUID()) { current }
            #expect(input == nil)
        }
    }

    @Test func losingAccessRemovesTheSourceBeforeGeneration() async throws {
        let bytes = Data("Batch A was revised.".utf8)
        let id = UUID()
        let item = PickerItem()
        let selection = await SelectedUTF8TextAdapter.liveInput(bytes, id: id) {
            item.permitted ? bytes : nil
        }
        let input = try #require(selection)
        #expect(input.source.id == id)
        let engine = ScriptedEngineService()
        let review = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        defer { review.close() }
        review.add(input)
        try #require(review.sources == [input.source])
        item.permitted = false
        review.question = "Which batch changed?"
        await review.ask()
        #expect(review.sources.isEmpty)
        #expect(engine.requests.isEmpty)
    }

    @MainActor private final class PickerItem {
        var permitted = true
    }
}
