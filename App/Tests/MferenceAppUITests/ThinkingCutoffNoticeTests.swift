@testable import MferenceAppUI
import Testing

/// "Answer now" means the web only (owner decision): the action on an
/// answer that ran out of room while thinking has its own name.
@Suite struct ThinkingCutoffNoticeTests {
    @Test func theCutOffActionIsNotCalledAnswerNow() {
        #expect(ThinkingCutoffNotice.actionTitle == "Answer without thinking")
        #expect(ThinkingCutoffNotice.actionHint == "Writes the answer from the thinking so far, without thinking further")
        #expect(!ThinkingCutoffNotice.actionTitle.contains("Answer now"))
    }
}
