import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor @Suite struct SelectedAnswerTextTests {
    @Test func emphasisAndCitationsComposeWithoutChangingTheDraft() async throws {
        let raw = "**Cafe\u{301} [1]** costs **€45**.\r\nConfirm on Friday [2]."
        let engine = ScriptedEngineService(fallback: .init(content: raw))
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        flow.addText("Cafe\u{301} costs €45.")
        flow.addText("Confirm on Friday.")
        flow.question = "Which price should we confirm?"
        await flow.ask()
        let visible = SelectedAnswerText.render(flow.answer, sourceCount: flow.sources.count)
        let expected = "Cafe\u{301} [1] costs €45.\r\nConfirm on Friday [2]."
        #expect(String(visible.characters).utf8.elementsEqual(expected.utf8))
        let bold = visible.runs.filter { $0.inlinePresentationIntent == .stronglyEmphasized }
            .map { String(visible[$0.range].characters) }.joined()
        #expect(bold == "Cafe\u{301} [1]€45")
        #expect(visible.runs.compactMap { $0.link?.absoluteString } == ["mference-source:1", "mference-source:2"])
        flow.editAnswer()
        #expect(flow.answer.utf8.elementsEqual(raw.utf8))
        #expect(flow.draft.utf8.elementsEqual(raw.utf8))
    }

    @Test(arguments: ["**open", "closed**", "***extra***", "****", "** **", "**one\ntwo**",
                      "**one\r\ntwo**", "**one\u{2028}two**", #"\**escaped**"#])
    func malformedEmphasisStaysLiteral(_ raw: String) {
        let visible = SelectedAnswerText.render(raw, sourceCount: 1)
        #expect(String(visible.characters).utf8.elementsEqual(raw.utf8))
        #expect(visible.runs.allSatisfy { $0.inlinePresentationIntent == nil })
    }

    @Test func onlyValidOrdinalsCreateRoutes() {
        let raw = """
        [1](https://example.invalid) ![1](file:///tmp/item) [label][1] [1]: https://example.invalid
        [See [1] above](https://example.invalid/[1]) ![screenshot](file:///tmp/[1])
        <a href="mference-source:1">sample</a> mference-source:1 https://example.invalid
        [0] [01] [2] [99999999999999999999999999999] [1, 2] [[1]] [1]] \\[1] `[1]`
        The valid reference is [1].
        """
        let visible = SelectedAnswerText.render(raw, sourceCount: 1)
        #expect(String(visible.characters) == raw)
        #expect(visible.runs.compactMap { $0.link?.absoluteString } == ["mference-source:1"])
        #expect(SelectedAnswerText.render(raw, sourceCount: 0).runs.allSatisfy { $0.link == nil })
    }
}
