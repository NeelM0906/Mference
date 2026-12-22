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
