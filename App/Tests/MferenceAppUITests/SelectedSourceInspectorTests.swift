import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

@MainActor
@Suite struct SelectedSourceInspectorTests {
    private func inspector(_ text: String, partial: Bool = false, archived: Bool = false) -> SelectedSourceInspector {
        let source = SelectedSource(id: UUID(), kind: .file, title: "Cedar.csv", locator: "Extracted text",
                                    text: text, revision: "fixture", isPartial: partial)
        return SelectedSourceInspector(source: source, archived: archived)
    }

    @Test func searchKeepsLineNumbersEmptyLinesAndLiteralText() {
        let raw = "Plan,Rate\r\n\r\n  **Cedar**,1.25 \nBirch,2.50\n"
        let view = inspector(raw)
        #expect(view.lines(matching: "").map(\.text) == ["Plan,Rate", "", "  **Cedar**,1.25 ", "Birch,2.50", ""])
        #expect(view.lines(matching: "cedar").map(\.number) == [3])
        #expect(view.lines(matching: "**").map(\.text) == ["  **Cedar**,1.25 "])
        #expect(view.lines(matching: "absent").isEmpty)
        #expect(view.source.text.utf8.elementsEqual(raw.utf8))
    }

    @Test func calculationsUseTheEntireSnapshotAndExplainErrors() {
        let view = inspector("Plan,Rate\nCedar,1.25\nBirch,2.50")
        #expect(view.calculation(.sum, column: "Rate") == "Sum = 3.75")
        #expect(view.calculation(.delta, column: "Rate") == "Last minus first = 1.25")
        #expect(view.calculation(.sum, column: "Missing") == SelectedEvidence.CalculationError.missingColumn.errorDescription)
        let bad = inspector("Plan\tRate\nCedar\t=SUM(1)")
        #expect(bad.calculation(.sum, column: "Rate") == SelectedEvidence.CalculationError.invalidNumber(row: 2).errorDescription)
    }

    @Test func exactFiltersShowTheIncludedRecordsAndRejectAnInvalidSubset() throws {
        let key = "RG-" + UUID().uuidString
        let text = "Lot,Kg,Label\nskip,18,other\n\(key),1.25,\"a\nb\"\n\(key.lowercased()),60,c\n\(key),4.25,d"
        let view = inspector(text)
        let filter = SelectedEvidence.TableFilter(column: "Lot", value: key)
        let total = try SelectedEvidence.calculation(.sum, column: "Kg", in: view.source, matching: filter)
        #expect(total.value == Decimal(string: "5.50"))
        #expect(total.rows == [3, 5])
        #expect(view.calculation(.delta, column: "Kg", matching: filter) == "Last minus first = 3 · Rows 3, 5")
        let missing = SelectedEvidence.TableFilter(column: "Lot", value: "none")
        #expect(view.calculation(.sum, column: "Kg", matching: missing) == SelectedEvidence.CalculationError.noMatch.errorDescription)
        for invalid in ["Lot,Lot,Kg\n\(key),\(key),9", "Lot,Kg\nbad\n\(key),9", "Lot,Kg\n\(key),=1+2"] {
            #expect(throws: SelectedEvidence.CalculationError.self) {
                _ = try SelectedEvidence.calculation(.sum, column: "Kg", in: inspector(invalid).source, matching: filter)
            }
        }
        let tiny = inspector("Lot,Kg\n\(key),3")
        #expect(tiny.calculation(.delta, column: "Kg", matching: filter) ==
                SelectedEvidence.CalculationError.insufficientRows.errorDescription)
    }

    @Test func aFilterCannotConflateUnicodeEquivalentIdentifiersOrSkipAPartialTable() throws {
        let table = "Package\tPrice\nCafé\t13\nCafe\u{301}\t19"
        let filter = SelectedEvidence.TableFilter(column: "Package", value: "Café")
        #expect(inspector(table).calculation(.sum, column: "Price", matching: filter) == "Sum = 13 · Rows 2")
        #expect(inspector(table, partial: true).calculation(.sum, column: "Price", matching: filter) ==
            SelectedEvidence.CalculationError.partialSource.errorDescription)
    }

    @Test func hostedInspectorAndSavedPartialCopy() throws {
        let text = "Plan,Rate,Effective date\nCedar,120,2026-12-10\nCedar,150,"
        let selected = inspector(text)
        let copy = inspector(text, partial: true, archived: true)
        #expect(copy.status.contains("Saved copy"))
        #expect(!selected.status.contains("Saved copy"))
        #expect(copy.calculation(.delta, column: "Rate") == SelectedEvidence.CalculationError.partialSource.errorDescription)
        try HarnessSnapshotTests.render(selected, name: "Selected-source", size: SelectedSourceInspector.size)
        try HarnessSnapshotTests.render(copy, name: "Selected-source-saved-dark",
                                        size: SelectedSourceInspector.size, colorScheme: .dark)
    }
}
