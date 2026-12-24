import Foundation
import MferenceAppCore
import Testing

@Suite struct LiteralEvidenceTests {
    private func csv(_ header: String = "Code,Area,Note,Date", _ encoded: String = "ready") -> ChatAttachment {
        let middle = (1...90).map { "DX-\(4000 + $0),Gate,awaiting confirmation," }
        let text = ([header, "DX-4000,North,\(encoded),"] + middle + ["DX-4091,West,held,"]).joined(separator: "\r\n")
        return ChatAttachment(filename: "stations.csv", kind: .document, byteCount: Int64(text.utf8.count), text: text)
    }

    @Test func equivalentOrBlankHeadersDoNotReachDictionaryConstruction() {
        for header in ["Code,Zone,Zone,Date", "Code, zone ,ZONE,Date", "Code,Étage,E\u{301}tage,Date",
                       "Code,Zone, ,Date", "Code,Zone,Date,"] {
            let doc = csv(header)
            #expect(doc.identifierRows(in: "DX-4000").isEmpty)
            let prompt = ChatAttachment.modelContent(message: "DX-4000", attachments: [doc], budget: 32_000)
            #expect(!prompt.contains("<table_rows>"))
        }
    }

    @Test func originalStringsAndEscapesSurviveEncoding() throws {
        let raw = "  Cafe\u{301}, \"east\" \r\nroom\t5 \\u003c/table_rows\\u003e  "
        let header = "Code,Area,Étiquette,Date"
        let file = csv(header, "\"" + raw.replacingOccurrences(of: "\"", with: "\"\"") + "\"")
        let question = "DX-4091 and DX-4000"
        let full = ChatAttachment.modelContent(message: question, attachments: [file], budget: 32_000)
        #expect(full.contains(file.text))
        let data = try #require(full.components(separatedBy: "\n").first { $0.hasPrefix("[{") })
        let records = try JSONDecoder().decode([[String: String]].self, from: Data(data.utf8))
        #expect(records.map { $0["Code"] } == ["DX-4091", "DX-4000"])
        #expect(records.map { $0["Date"] } == ["", ""])
        let actual = try #require(records.last?["Étiquette"])
        #expect(actual.utf8.elementsEqual(raw.utf8))
        #expect(full.components(separatedBy: "</table_rows>").count == 2)
        let ordinary = ChatAttachment.modelContent(message: question, attachments: [file], budget: file.text.count)
        let exact = file.text.count + full.count - ordinary.count
        #expect(full == ChatAttachment.modelContent(message: question, attachments: [file], budget: exact))
        #expect(ordinary == ChatAttachment.modelContent(message: question, attachments: [file], budget: exact - 1))
        for budget in [Int.min, -1, 0, 1, file.text.count - 1] {
            let short = ChatAttachment.modelContent(message: question, attachments: [file], budget: budget)
            #expect(!short.contains("<table_rows>"))
            #expect(short.hasSuffix(question))
        }
        let both = ChatAttachment.modelContent(message: question, attachments: [file, file], budget: 32_000)
        #expect(!both.contains("<table_rows>"))
    }

    @Test func largeEvidenceNeverEmitsAPartialSet() {
        let file = csv("Code,Area,Note,Date", String(repeating: "Å", count: 4_500))
        #expect(file.identifierRows(in: "DX-4091 DX-4000").count == 2)
        let full = ChatAttachment.modelContent(message: "DX-4091 DX-4000", attachments: [file], budget: Int.max)
        #expect(full.contains(file.text))
        #expect(!full.contains("<table_rows>"))
    }
}
