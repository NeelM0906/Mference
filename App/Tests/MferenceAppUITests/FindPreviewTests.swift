import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// The Find preview opens at the match and steps through the others
/// (review #1, canvas board 6 "Find preview on the match").
@Suite struct FindPreviewTests {
    static let passage = "6. REMOTE WORK\nWork from home two days a week. "
        + "PAID TIME OFF. Years 1-2: 15 days per year. Years 3-5: 20 days per year."

    static var matches: [FindPassageMatch] {
        FindText.passageMatches(in: passage, queryWords: FindText.queryWords("PTO days year")).matches
    }

    @Test func layoutSplitsAroundTheMatchShown() {
        let layout = FindPassageLayout(passage: Self.passage, matches: Self.matches, current: 1)
        #expect(layout.match == "Years 1-2: 15 days per year.")
        #expect(layout.before == "6. REMOTE WORK\nWork from home two days a week. PAID TIME OFF.")
        #expect(layout.after == "Years 3-5: 20 days per year.")
        #expect(layout.counter == "Match 2 of 3")
        let before = Array(layout.before)
        #expect(layout.beforeMarks.map { String(before[$0]) } == ["Work from home two days a week."])
        let after = Array(layout.after)
        #expect(layout.afterMarks.map { String(after[$0]) } == ["Years 3-5: 20 days per year."])
    }

    @Test func openingMatchIsTheBest() throws {
        let found = FindText.passageMatches(in: Self.passage, queryWords: FindText.queryWords("PTO days year"))
        let best = try #require(found.best)
        let layout = FindPassageLayout(passage: Self.passage, matches: found.matches, current: best)
        #expect(layout.match.hasPrefix("Years 1-2"), "two query words beat one")
    }

    @Test func stepsWrapRoundTheEnds() {
        #expect(FindPassageLayout.step(0, by: 1, count: 3) == 1)
        #expect(FindPassageLayout.step(2, by: 1, count: 3) == 0)
        #expect(FindPassageLayout.step(0, by: -1, count: 3) == 2)
        #expect(FindPassageLayout.step(0, by: 1, count: 0) == 0)
    }

    @Test func noMatchShowsThePassageWhole() {
        let layout = FindPassageLayout(passage: Self.passage, matches: [], current: nil)
        #expect(layout.before == Self.passage)
        #expect(layout.match.isEmpty && layout.after.isEmpty)
        #expect(layout.count == 0)
    }

    @Test func aMeaningSpanSaysSo() {
        let layout = FindPassageLayout(passage: Self.passage,
                                       matches: [FindPassageMatch(range: 15..<46, score: 0)], current: 0)
        #expect(layout.match == "Work from home two days a week.")
        #expect(layout.counter == "Closest in meaning")
        #expect(FindPassageLayout(passage: Self.passage, matches: [Self.matches[0]], current: 0).counter == "1 match")
    }

    @Test func outOfRangeMatchesAreIgnored() {
        let layout = FindPassageLayout(passage: "Short.", matches: [FindPassageMatch(range: 3..<90, score: 1)],
                                       current: 0)
        #expect(layout.before == "Short.")
        #expect(layout.count == 0)
    }

    @Test func otherMatchesAreInkWithoutABlock() {
        let text = FindPreview.marked("abc def ghi", [4..<7, 20..<30])
        let inked = text.runs.filter { $0.foregroundColor != nil }.map { String(text[$0.range].characters) }
        #expect(inked == ["def"])
        #expect(text.runs.allSatisfy { $0.backgroundColor == nil }, "only the match shown is a highlighted block")
    }
}
