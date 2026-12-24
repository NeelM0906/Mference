import Foundation
@testable import MferenceAppCore
import Testing

@Suite struct PartialReadTests {
    @Test func chipsDistinguishStoredPrefixesFromCompleteFiles() {
        var file = ChatAttachment(filename: "brief.pdf", kind: .document, byteCount: 99, text: "abc", pageCount: 2)
        #expect(file.detail == "2 pages")
        file.truncated = true
        #expect(file.detail == "Only part of the text was read")
        file.pageCount = nil
        file.kind = .image
        #expect(file.detail == "Only part of the text was read")
        file.truncated = false
        #expect(file.detail == "Text read from image")
        file.text = ""
        #expect(file.detail == "No text found")
    }
}
