import Foundation
import MferenceAppCore
import Testing

@Suite struct AmbiguousHeaderTests {
    @Test(arguments: ["\u{2060}", "\u{200f}", "\u{061c}"])
    func invisibleDirectionalOrJoinControlsCannotDisguiseARepeatedLabel(_ control: String) {
        let text = "Code,Rate,Ra\(control)te\nAD-600,8,81\nAD-601,7,71"
        let file = ChatAttachment(filename: "quote.csv", kind: .document, byteCount: Int64(text.utf8.count), text: text)
        #expect(file.identifierRows(in: "AD-600").isEmpty)
    }
}
