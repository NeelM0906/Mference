import Foundation
import Testing
@testable import MferenceAppCore

@Suite struct ScopedCorrectionTests {
    private func source(_ number: Int) -> ChatCitation {
        ChatCitation(number: number, url: URL(string: "https://fixtures.invalid/\(number)")!,
                     title: "UntrustedTitle", snippet: "UntrustedSnippet", isRead: true)
    }

    private func inspect(_ text: String, pages: [Int: String] = [:], earlier: [ChatCitation] = [],
                         status: ToolCallStatus = .ran) -> String? {
        AnswerEvidence.$scopedCorrection.withValue(true) {
            var evidence = AnswerEvidence()
            for (number, body) in pages {
                let citation = source(number)
                let page = ReadablePage(url: citation.url, title: citation.title, text: body, isTruncated: false)
                var outcome = ToolOutcome(content: body, steps: [.readPage(citation.url, title: citation.title)],
                                          citations: [citation])
                outcome.webReads = [page]
                let call = ToolCall(id: "synthetic", name: "open_page", arguments: .object([:]), argumentsJSON: "{}")
                evidence.observe(.init(call: call, status: status, outcome: outcome, fullContent: body,
                                       pluginID: "web", effect: .leavesMac, presentation: .init(title: "", summary: "")))
            }
            let first = evidence.clarification(for: text, earlier: earlier)
            let repeated = evidence.clarification(for: text, earlier: earlier)
            #expect(repeated == nil)
            if let first {
                #expect(!first.contains("?") && !first.contains("[") && !first.contains("]"))
                #expect(!first.contains("Untrusted") && !first.contains("\n"))
                #expect(first.utf8.count <= 160)
            }
            return first
        }
    }

    @Test func attributeOnlyToValidatedNumbers() {
        let claim = "Shale’s batch code is U17 [7]."
        let facts = [7: "Shale — Batch code: U18"]
        #expect(inspect(claim, pages: facts) == "Source check — I couldn’t match the stated code to source 7. Treat it as unconfirmed.")
        #expect(inspect(claim, pages: [8: facts[7]!]) == nil)
        #expect(inspect(claim, pages: facts, status: .cancelled) == nil)
        #expect(inspect(claim, pages: facts, status: .refused) == nil)
        #expect(inspect(claim, pages: [7: "Shale — Batch code: U17"]) == nil)
        #expect(inspect(claim, pages: [7: "Flint — Batch code: U19"]) == nil)
    }

    @Test func conflictAndMissingConditionAreDifferent() {
        let value = "Birch’s seat count is 32 [9]."
        let conflicting = [9: "Birch — Seat count: 32", 4: "Birch — Seat count: 38"]
        #expect(inspect(value, pages: conflicting) == "Source check — Sources 4 and 9 list different values. I can’t confirm the stated value.")
        let condition = [9: "Birch — Seat count: 32 if the Untrusted partition is moved"]
        #expect(inspect(value, pages: condition) == "Source check — I left out a condition from source 9. The stated value depends on that condition.")
        #expect(inspect("Birch’s seat count is 32 if the Untrusted partition is moved [9].", pages: condition) == nil)
    }

    @Test func doNotDiscreditTrueOutOfScopeWording() {
        let page = [6: "Opal — Mass: 1 kilogram\nOpal — Colour: azure"]
        for text in ["Opal’s mass is 1000 grams [6].", "Opal’s colour is blue [6].",
                     "Mass: 1000 grams [6].", "Opal’s mass is 1 kilogram [6].",
                     "An earlier article describes the current in the river [6]."] {
            #expect(inspect(text, pages: page) == nil)
        }
        #expect(inspect("The water current was measured yesterday [6].", earlier: [source(6)]) == nil)
        #expect(inspect("“The current is swift.” [6]", earlier: [source(6)]) == nil)
        #expect(inspect("The exhibit is still open [6].", earlier: [source(6)]) ==
                "Source check — I used an earlier read of source 6. It doesn’t confirm the current status.")
        #expect(inspect("The exhibit is still open [6].", earlier: [source(6), source(6)]) == nil)
    }

    @Test func exactQuoteOnlyAndNoUntrustedEcho() {
        let page = [5: "The Untrusted passage is narrow."]
        let bad = "“The Untrusted passage is broad.” [5]"
        #expect(inspect(bad, pages: page) ==
                "Source check — I couldn’t verify the exact wording in source 5. Don’t rely on it as a direct quote.")
        #expect(inspect("“The Untrusted passage is narrow.” [5]", pages: page) == nil)
        #expect(inspect("Opening line.\n" + bad, pages: page) == nil)
        #expect(inspect(bad + "[6]", pages: page) == nil)
        #expect(inspect("    " + bad, pages: page) == nil)
        #expect(inspect(bad, pages: [:]) == nil)
    }
}

extension ScopedCorrectionTests {
    @Test func equalRecordsAndRevisedReadDoNotCreateAConflict() {
        let facts = [2: "Elmwick — Lamp count: 18", 3: "Elmwick — Lamp count: 18"]
        for number in [2, 3] {
            #expect(inspect("Elmwick’s lamp count is 18 [\(number)].", pages: facts) == nil)
            #expect(inspect("Elmwick’s lamp count is 28 [\(number)].", pages: facts) == nil)
        }
        let fresh = [2: "Elmwick — Lamp count: 28"]
        let old = [source(2)]
        #expect(inspect("Elmwick’s lamp count is 18 [2].", pages: fresh, earlier: old) == nil)
        #expect(inspect("Elmwick is still open [2].", pages: fresh, earlier: old) == nil)
        #expect(inspect("Elmwick is still open [2].", earlier: old)?.contains("earlier read") == true)
    }
}
