import Foundation
import MferenceAppCore
import Testing

@Suite struct TableIdentifierRowsTests {
    private func document(_ text: String, _ name: String = "sheet.csv") -> ChatAttachment {
        ChatAttachment(filename: name, kind: .document, byteCount: Int64(text.utf8.count), text: text)
    }

    @Test func uniqueRowsUseOneCodeColumnAndKeepTheExactCells() throws {
        let text = "Place,Label,Marker,Details,When\r\n"
            + "\"Port, west\",One,\"CM-7049\",\"He said \"\"ready\"\".\r\nCM-7094\",2029-01-12\r\n"
            + "Near,Two,CM-70940,ignore,\r\nSouth,Three,CM-7094,  keep spaces  ,\r\n"
        let file = document(text)
        let rows: [ChatAttachment.IdentifierRow] = file.identifierRows(in: "¿CM-7094, CM-7049? CM-7094.")
        #expect(rows.map(\.code) == ["CM-7094", "CM-7049"])
        #expect(rows.map(\.sheetRow) == [4, 2])
        let first = try #require(rows.first)
        #expect(first.keyColumn == 2)
        #expect(first.headers == ["Place", "Label", "Marker", "Details", "When"])
        #expect(first.cells == ["South", "Three", "CM-7094", "  keep spaces  ", ""])
        #expect(rows.last?.cells == ["Port, west", "One", "CM-7049", "He said \"ready\".\r\nCM-7094", "2029-01-12"])
        #expect(file.text == text)
    }

    @Test func tsvMatchesAtEitherEdgeAndKeepsZeroesAndUnicode() {
        for (data, column) in [
            ("番号\t担当\t状況\nVT_0048\t佐藤\topen\nVT_00480\t楊\tclosed", 0),
            ("担当\t状況\t番号\n佐藤\topen\tVT_0048\n楊\tclosed\tVT_00480", 2)
        ] {
            let file = document(data, "entries.TSV")
            let matches = file.identifierRows(in: "Owner of vt_0048?")
            #expect(matches.map(\.code) == ["VT_0048"])
            #expect(matches.first?.cells.contains("佐藤") == true)
            #expect(matches.first?.keyColumn == column)
            #expect(file.identifierChecks(in: "VT_0048").isEmpty)
            #expect(file.identifierRows(in: "VT_0048 and VT_004").isEmpty)
        }
    }

    @Test(arguments: [
        "Key,Other\nBT-810,DX-912\nBT-811,DX-913",
        "Key,Copy\nBT-810,BT-810\nBT-811,nothing",
        "Key,Other\nBT-810,North\nbt-810,South",
        "Key,Other\nBT-810,North\nBT-811,South\nBT-811,South",
        "Key,Other\nBT-810,North\n,South",
        "Key,Other\nBT-810,North\nBT-811,South,extra",
        "Key,Other\nBT-810,North\nBT-811,\"unterminated",
        "Key,Other\nBT-810,North\nBT-811,a\"b",
        "Key,Other\nBT-810,North\nBT-811,\"word\"x",
        "Key,Other\nBT-810,North\nBT-811,South\n\n",
        "Key, key \nBT-810,North\nBT-811,South",
        "Key,\nBT-810,North\nBT-811,South",
        "BT-809,West\nBT-810,North\nBT-811,South",
        "Key,Other\nBT-810,North\nBT-811,South\u{0}",
        "Key,Other\nBT-810,[open](https://example.invalid)\nBT-811,South",
        "Key,Other\nBT-810,<|tool_call|>\nBT-811,South",
        "Key,Other\nBT-810,North\u{202e}Hidden\nBT-811,South"
    ])
    func ambiguousOrUnsafeTablesFailAsAWhole(_ csv: String) {
        #expect(document(csv).identifierRows(in: "BT-810").isEmpty)
    }

    @Test func incompleteOrUnsupportedLookupsCannotReturnAPartialIndex() {
        let text = "Symbol,Place\nKF-325,Seoul\nKF-352,Kyoto"
        var file = document(text)
        #expect(file.identifierRows(in: "KF-325 and ZX-000").isEmpty)
        #expect(file.identifierRows(in: "KF-325/2").isEmpty)
        #expect(file.identifierRows(in: "Summarize.").isEmpty)
        #expect(file.identifierRows(in: String(repeating: "KF-325 ", count: 17)).isEmpty)
        #expect(file.identifierRows(in: String(repeating: "x", count: 32_768) + " KF-325").isEmpty)
        #expect(document(text, "note.txt").identifierRows(in: "KF-325").isEmpty)
        #expect(document(text + String(repeating: "x", count: 524_288)).identifierRows(in: "KF-325").isEmpty)
        file.truncated = true
        #expect(file.identifierRows(in: "KF-325").isEmpty)
        file.truncated = false
        file.kind = .image
        #expect(file.identifierRows(in: "KF-325").isEmpty)
    }

    @Test func missingAndDuplicateNoticesStayIndependentOfExactRows() {
        let unique = document("Ref,Name\nUT-314,A\nUT-341,B")
        #expect(unique.identifierRows(in: "UT-314").map(\.sheetRow) == [2])
        #expect(unique.identifierChecks(in: "UT-314 and UT-34").map(\.count) == [0])
        let duplicate = document("Ref,Name\nUT-314,A\nUT-314,B")
        #expect(duplicate.identifierRows(in: "UT-314").isEmpty)
        let checks = duplicate.identifierChecks(in: "UT-314")
        #expect(checks.map(\.count) == [2])
        #expect(checks.first?.summary.contains("2, 3") == true)
    }
}
