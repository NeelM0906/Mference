import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// The Find preview opens at the match and steps through the others
/// (review #1, canvas board 6 "Find preview on the match").
@Suite struct FindPreviewTests {
    @Test func weakOnlySearchCanRevealAndPreviewItsMatches() {
        let model = FindViewModel(find: .preview())
        var weak = Self.result("/r/lease.txt")
        weak.isWeak = true
        model.apply(FindResults(query: "lease", results: [weak], wordsOnly: false, seconds: 0.01))
        #expect(model.visible.isEmpty)
        #expect(model.selected == nil)
        model.showsWeak = true
        #expect(model.visible == [weak])
        #expect(model.selected == weak)
        #expect(model.summary.contains("1 file"))
        model.selection = weak.url
        model.showsWeak = false
        #expect(model.selected == nil)
    }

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

    static func result(_ url: String, passage: String = FindPreviewTests.passage, score: Double = 1) -> FindResult {
        let found = FindText.passageMatches(in: passage, queryWords: FindText.queryWords("PTO days year"))
        return FindResult(url: URL(filePath: url), kind: .text, modified: .distantPast, location: nil, before: "",
                          hit: "", after: "", reasons: [.words], score: score, passage: passage,
                          matches: found.matches, bestMatch: found.best)
    }

    @Test func aSteppedMatchBelongsToItsPassage() {
        let first = Self.result("/r/a.txt")
        let stepped = (key: first.passageKey, index: 2)
        #expect(FindPreview.currentMatch(stepped: stepped, shown: first) == 2)
        // Another file with as many matches opens at its own best, not at the old index.
        let other = Self.result("/r/b.txt")
        #expect(FindPreview.currentMatch(stepped: stepped, shown: other) == other.bestMatch)
        // The same passage, scored again by a later search, keeps the place.
        let rescored = Self.result("/r/a.txt", score: 9)
        #expect(FindPreview.currentMatch(stepped: stepped, shown: rescored) == 2)
        #expect(FindPreview.currentMatch(stepped: nil, shown: first) == first.bestMatch)
    }

    @Test func aFocusAppliesOnlyToItsPassage() {
        let plain = Self.result("/r/a.txt")
        var meaning = plain
        meaning.matches = [FindPassageMatch(range: 15..<46, score: 0)]
        meaning.bestMatch = 0
        let focus = (key: plain.passageKey, query: "pets allowed", matches: meaning.matches, best: meaning.bestMatch)
        let rescored = Self.result("/r/a.txt", score: 9)
        let shown = FindPreview.applying(focus, to: rescored, query: "pets allowed")
        #expect(shown.matches == meaning.matches && shown.bestMatch == 0)
        #expect(shown.score == 9, "the rest of the result is the latest")
        #expect(FindPreview.applying(focus, to: Self.result("/r/b.txt"), query: "pets allowed").matches == Self.matches)
        // A focus found for another query is not this query's closest span.
        #expect(FindPreview.applying(focus, to: rescored, query: "lease end date").matches == Self.matches)
    }

    @Test func outOfRangeMatchesAreIgnored() {
        let layout = FindPassageLayout(passage: "Short.", matches: [FindPassageMatch(range: 3..<90, score: 1)],
                                       current: 0)
        #expect(layout.before == "Short.")
        #expect(layout.count == 0)
        // One bad range voids them all: dropping it would shift what index 1 means.
        let mixed = FindPassageLayout(passage: "Short.", matches: [FindPassageMatch(range: 0..<5, score: 1),
                                                                   FindPassageMatch(range: 3..<90, score: 1)],
                                      current: 1)
        #expect(mixed.count == 0 && mixed.match.isEmpty && mixed.before == "Short.")
    }

    @Test func otherMatchesAreInkWithoutABlock() {
        let text = FindPreview.marked("abc def ghi", [4..<7, 20..<30])
        let inked = text.runs.filter { $0.foregroundColor != nil }.map { String(text[$0.range].characters) }
        #expect(inked == ["def"])
        #expect(text.runs.allSatisfy { $0.backgroundColor == nil }, "only the match shown is a highlighted block")
    }
}
