import Foundation
@testable import MferenceAppCore
import Testing

/// Which part of a long file reaches chat (model check round 1 of the
/// passage window): an overview page that only shares the document's own
/// vocabulary must not hide the page that holds the question's specific
/// words, a figure stated for a different rule must not read as the answer,
/// and the lines after a matched sentence (its amounts) stay with it.
@Suite struct FindPassageChoiceTests {
    /// Embeds documents with the hashing embedder; a query means `meaning`,
    /// as a real model can place a broad overview page nearest a question.
    struct MeaningAsEmbedder: FindTextEmbedding {
        let meaning: String
        let inner = HashingTextEmbedder()
        var fingerprint: String { inner.fingerprint }
        func embed(documents: [FindEmbeddingInput]) async throws -> [[Float]] {
            try await inner.embed(documents: documents)
        }
        func embed(query: String) async throws -> [Float] {
            try await inner.embed(documents: [FindEmbeddingInput(title: nil, text: meaning)])[0]
        }
        func unload() async {}
    }

    static let overview = "Travel claims guide. This guide explains claims and refunds for every kind of trip, "
        + "with the tickets and forms each one needs and where to send them."
    static let guidePages = [
        overview,
        "Flights. A refund for a cancelled flight ticket is paid within 14 days of the claim.",
        "Hotels. A refund for a hotel night is paid when the hotel cancelled the booking.",
        "Worked example. A train ticket bought for 120 and cancelled by the operator earns a refund of 84 "
            + "after the 30 percent fee.",
    ]
    static let memberGuide = [
        "The plan pays covered care in full, less the amount of any copay, up to a maximum of $2,500 a year.",
        "Personal copay amounts are printed on the schedule of benefits sent with your card.",
    ]
    static let screenshotShows = "a beach at sunset"
    static let claimCover = "Attached is the hotel receipt for my claim."
    static let scannedReceipt = "HARBOR INN ROOM 2 NIGHTS TOTAL 412.50"
    static let houseRules = [
        "Tenants may keep one cat or one small dog with written consent.",
        "Quiet hours start at ten. Guests are allowed for up to fourteen nights.",
    ]

    /// A guide of four pages, house rules of two, and enough unrelated files
    /// for the meaning gate's z-score to have a spread.
    static func corpus(meaning: String) async throws
        -> (index: FindIndex, embedder: MeaningAsEmbedder, ids: [String: Int64]) {
        let index = try FindIndex(directory: nil)
        let embedder = MeaningAsEmbedder(meaning: meaning)
        var inode: Int64 = 1
        var ids: [String: Int64] = [:]
        func add(_ name: String, _ pages: [String]) async throws {
            let id = try await index.upsertFile(path: "/r/\(name)", root: "/r", kind: .pdf, size: 1, modified: .now,
                                                inode: inode, device: 1, lastUsed: nil)
            inode += 1
            ids[name] = id
            try await index.storeText(fileID: id, name: name, chunks: pages.enumerated().map {
                FindIndex.ChunkInput(location: "Page \($0.offset + 1)", text: $0.element)
            }, contentHash: name)
        }
        try await add("Travel claims guide.pdf", guidePages)
        try await add("House rules.pdf", houseRules)
        try await add("Member guide.pdf", memberGuide)
        // A PDF of a typed page and a scanned one.
        let claim = try await index.upsertFile(path: "/r/Hotel claim.pdf", root: "/r", kind: .pdf, size: 1,
                                               modified: .now, inode: inode, device: 1, lastUsed: nil)
        inode += 1
        ids["Hotel claim.pdf"] = claim
        try await index.storeText(fileID: claim, name: "Hotel claim.pdf", chunks: [
            .init(location: "Page 1", text: Self.claimCover),
            .init(location: "Page 2", text: Self.scannedReceipt, fromOCR: true),
        ], contentHash: "claim")
        // A screenshot: its picture, and the text read from it.
        let shot = try await index.upsertFile(path: "/r/Screenshot.png", root: "/r", kind: .image, size: 1,
                                              modified: .now, inode: inode, device: 1, lastUsed: nil)
        inode += 1
        ids["Screenshot.png"] = shot
        try await index.storeText(fileID: shot, name: "Screenshot.png", chunks: [
            .init(location: nil, text: "", media: FindMediaPiece(modality: .image)),
            .init(location: nil, text: "Boarding pass gate B12 seat 14C", fromOCR: true),
        ], contentHash: "shot")
        for number in 0..<60 {
            try await add("grocery \(number).pdf", ["Grocery list apples bread milk butter \(number)"])
        }
        let pending = try await index.pendingChunks(limit: 500, includeMedia: true)
        // The picture means what it shows; text means its words.
        let vectors = try await embedder.embed(documents: pending.map {
            FindEmbeddingInput(title: nil, text: $0.media == nil ? $0.text : Self.screenshotShows)
        })
        try await index.storeVectors(zip(pending, vectors).map {
            (chunkID: $0.chunkID, fileID: $0.fileID, vector: FindVectors.prepare($1))
        })
        return (index, embedder, ids)
    }

    static func call(_ query: String) -> ToolCall {
        ToolCall(id: "1", name: "search_files", arguments: .object(["query": .string(query)]), argumentsJSON: "{}")
    }

    // MARK: Which page of a file

    @Test func thePageWithTheQuestionsOwnWordsBeatsAnOverviewPage() async throws {
        let (index, embedder, _) = try await Self.corpus(meaning: Self.overview)
        let results = try await FindSearcher(index: index, embedder: embedder, otherPassages: 3)
            .search(FindQuery("worked example refund for a cancelled train ticket"))
        let first = try #require(results.strong.first)
        #expect(first.name == "Travel claims guide.pdf")
        #expect(first.reasons.contains(.meaning), "the file still qualifies by meaning")
        #expect(first.location == "Page 4", "not the overview, which shares only the guide's own words")
        #expect(first.passage.contains("earns a refund of 84"))
    }

    @Test func aPictureMatchIsNotSwappedForItsText() async throws {
        let (index, embedder, _) = try await Self.corpus(meaning: Self.screenshotShows)
        let results = try await FindSearcher(index: index, embedder: embedder, otherPassages: 3)
            .search(FindQuery("boarding pass gate"))
        let shot = try #require(results.strong.first { $0.name == "Screenshot.png" })
        #expect(shot.reasons.contains(.picture), "\(shot.reasons)")
        #expect(shot.passage == "Matched what the picture shows.")
        #expect(shot.otherPassages.isEmpty, "a picture's OCR text is not another page")
    }

    @Test func aScannedPageNearestInMeaningIsNotDropped() async throws {
        let (index, embedder, _) = try await Self.corpus(meaning: Self.scannedReceipt)
        let results = try await FindSearcher(index: index, embedder: embedder, otherPassages: 3)
            .search(FindQuery("hotel receipt total"))
        let claim = try #require(results.strong.first { $0.name == "Hotel claim.pdf" })
        #expect(claim.location == "Page 2", "the scanned page with the total stays")
        #expect(claim.passage.contains("412.50"))
    }

    @Test func aWrappedLineIsNotAHeading() throws {
        let text = "Lost baggage cover applies after delays.\nYou may claim reasonable costs for\n"
            + "essential items, up to $150 per day.\nOther text follows here."
        let chars = Array(text)
        let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords("lost baggage"))
        let matched = try #require(found.best.map { found.matches[$0].range })
        let end = FindText.tailEnd(after: matched, chars: chars, sentences: FindText.spans(chars), budget: 600)
        #expect(String(chars[matched.upperBound..<end]).contains("up to $150 per day."))
    }

    /// The Find window opens on the page nearest in meaning, as before: it
    /// has no second passage to give a moved page back, and a contents page
    /// can hold more of a question's words than its answer.
    @Test func theFindWindowKeepsThePageNearestInMeaning() async throws {
        let (index, embedder, _) = try await Self.corpus(meaning: Self.overview)
        let results = try await FindSearcher(index: index, embedder: embedder)
            .search(FindQuery("worked example refund for a cancelled train ticket"))
        let first = try #require(results.strong.first)
        #expect(first.name == "Travel claims guide.pdf")
        #expect(first.location == "Page 1")
    }

    /// A moved result's page nearest in meaning comes back with the room it
    /// had as the first passage, not the smaller room of an extra page.
    @Test func theMeaningPageComesBackWithItsFullWindow() async throws {
        let filler = String(repeating: "General terms apply to every member of the plan. ", count: 14)
        let near = filler + "Lost baggage cover applies after a delay. " + String(repeating: "x ", count: 200)
            + "The limit is 900 per trip. " + filler
        let start = Array(filler).count
        let match = FindPassageMatch(range: start..<(start + 41), score: 2)
        let result = FindResult(url: URL(filePath: "/r/Policy.pdf"), kind: .pdf, modified: .now, location: "Page 4",
                                before: "", hit: "", after: "", reasons: [.meaning, .words], score: 3,
                                passage: "Baggage list. Lost baggage form.",
                                matches: [FindPassageMatch(range: 0..<13, score: 1)], bestMatch: 0)
        var moved = result
        moved.otherPassages = [FindOtherPassage(location: "Page 2", text: near, matches: [match], bestMatch: 0,
                                                nearestInMeaning: true)]
        #expect(String(Array(near)[match.range]) == "Lost baggage cover applies after a delay.")
        let sent = moved
        let toolbox = FilesToolbox { _ in FindResults(query: "lost baggage", results: [sent], wordsOnly: false,
                                                      seconds: 0) }
        let outcome = await toolbox.run(Self.call("lost baggage"))
        #expect(outcome.content.contains("The limit is 900 per trip."), "\(outcome.content)")
    }

    @Test func aMeaningPageKeepsItsPlaceAgainstOneSharedWord() async throws {
        let (index, embedder, _) = try await Self.corpus(meaning: Self.houseRules[0])
        let results = try await FindSearcher(index: index, embedder: embedder, otherPassages: 3)
            .search(FindQuery("pets allowed"))
        let first = try #require(results.strong.first)
        #expect(first.name == "House rules.pdf")
        #expect(first.location == "Page 1", "one shared word does not outweigh the closest meaning")
    }

    @Test func chatGetsASecondPassageFromAnotherPage() async throws {
        let (index, embedder, _) = try await Self.corpus(meaning: Self.overview)
        let toolbox = FilesToolbox { text in
            try await FindSearcher(index: index, embedder: embedder, meaningFocus: 5, otherPassages: 5)
                .search(FindQuery(text, limit: 10))
        }
        let outcome = await toolbox.run(Self.call("worked example refund for a cancelled train ticket"))
        let content = outcome.content
        #expect(content.contains("[1] Travel claims guide.pdf (Page 4)"))
        #expect(content.contains("earns a refund of 84"))
        #expect(content.contains("[1] Travel claims guide.pdf (Page 1), same file:"), "\(content)")
        let page4 = try #require(content.range(of: "earns a refund of 84"))
        let page1 = try #require(content.range(of: "This guide explains claims"))
        #expect(page4.lowerBound < page1.lowerBound, "the better page comes first")
        #expect(outcome.citations.count == 1, "one file, one source number")
    }

    @Test func noSecondPassageWithoutOtherPagesOrWhenNotAsked() async throws {
        let (index, embedder, _) = try await Self.corpus(meaning: Self.overview)
        let plain = try await FindSearcher(index: index, embedder: embedder)
            .search(FindQuery("worked example refund for a cancelled train ticket"))
        #expect(plain.strong.allSatisfy { $0.otherPassages.isEmpty }, "the Find window gets no extra passages")
        let (groceries, grocer, _) = try await Self.corpus(meaning: "Grocery list apples bread milk butter 1")
        let asked = try await FindSearcher(index: groceries, embedder: grocer, otherPassages: 5)
            .search(FindQuery("grocery apples"))
        #expect(!asked.strong.isEmpty)
        #expect(asked.strong.allSatisfy { $0.otherPassages.isEmpty }, "one-page files have no other page")
    }

    @Test func aSecondPageMustAddSomething() {
        // Every page holds the same words: none adds anything to the first.
        let same: [Int64: Set<Int>] = [1: [0, 1], 2: [0, 1], 3: [0, 1]]
        let scores = FindSearcher.pageScores(holding: same, pages: 3)
        #expect(FindSearcher.otherPage(than: 2, holding: same, scores: scores) == nil)
        // A page with a word the first lacks is worth reading.
        let more: [Int64: Set<Int>] = [1: [0, 1], 2: [0, 2]]
        #expect(FindSearcher.otherPage(than: 1, holding: more,
                                       scores: FindSearcher.pageScores(holding: more, pages: 2)) == 2)
    }

    @Test func pageWordsAreFoundForManyFilesAtOnce() async throws {
        let (index, _, ids) = try await Self.corpus(meaning: Self.overview)
        let guide = try #require(ids["Travel claims guide.pdf"])
        let rules = try #require(ids["House rules.pdf"])
        let found = try await index.wordsByChunk(fileIDs: [guide, rules], words: ["train", "allowed", "refund"],
                                                 lastIsPrefix: false)
        #expect(found[guide]?.passages == 4)
        #expect(found[rules]?.passages == 2)
        #expect(found[guide]?.holding.values.map { $0.count }.sorted() == [1, 1, 1, 2], "refund on every page, train on one")
        #expect(found[rules]?.holding.values.map { $0 } == [[1]], "allowed, on one page")
    }

    @Test func chosenPageScoresWordsByHowRareTheyAreInTheFile() {
        // Four pages; "refund" is on all of them, "train" on the last only.
        let holding: [Int64: Set<Int>] = [1: [0], 2: [0, 1], 3: [0, 1], 4: [0, 1, 2, 3]]
        let scores = FindSearcher.pageScores(holding: holding, pages: 4)
        #expect((scores[1] ?? 9) < 0.2, "a word on every page says little about which page")
        #expect((scores[4] ?? 0) > (scores[2] ?? 9) + 2)
        #expect(FindSearcher.betterPage(than: 1, holding: holding, scores: scores) == 4)
        #expect(FindSearcher.betterPage(than: 4, holding: holding, scores: scores) == nil)
        // One shared word never moves a meaning match.
        #expect(FindSearcher.betterPage(than: 9, holding: [2: [1]], scores: [2: 1.2]) == nil)
    }

    // MARK: A figure for a different rule

    /// The asked-for amount is kept on a separate sheet; the only figure
    /// near the term, on another page, belongs to a different limit. Chat
    /// must read both pages; the rule in the prompt is what keeps the model
    /// from reading the limit as the answer.
    @Test func aTermInsideAnotherLimitReachesTheModelWithItsPointer() async throws {
        // Nearest in meaning is the limit; the pointer page holds more of the question.
        let (index, embedder, _) = try await Self.corpus(meaning: Self.memberGuide[0])
        let toolbox = FilesToolbox { text in
            try await FindSearcher(index: index, embedder: embedder, meaningFocus: 5, otherPassages: 3)
                .search(FindQuery(text, limit: 10))
        }
        let outcome = await toolbox.run(Self.call("my personal copay amount"))
        let content = outcome.content
        let pointer = try #require(content.range(of: "printed on the schedule of benefits"), "\(content)")
        let limit = try #require(content.range(of: "up to a maximum of $2,500"), "\(content)")
        #expect(pointer.lowerBound < limit.lowerBound, "where the amount really is comes first")
    }

    @Test func filesPromptAnswersOnlyWithValuesStatedForWhatWasAsked() throws {
        let prompt = try #require(FilesToolbox { _ in FindResults(query: "", results: [], wordsOnly: true, seconds: 0) }
            .systemPrompt(now: .now))
        #expect(prompt.contains("State a number, date or name only if the passages give it (or let you work it out) "
            + "for what was asked; a figure given for something else is not the answer."))
        #expect(prompt.contains("say plainly when the files do not answer"))
        #expect(prompt.count < 1_000, "short enough for a small model to keep in mind")
        // Template-neutral: plain text that neither chat template treats as markup.
        for marker in ["<|", "|>", "<tool_", "</", "[INST]"] { #expect(!prompt.contains(marker)) }
    }

    // MARK: What follows the match

    @Test func windowKeepsTheLinesThatFollowTheMatch() {
        // Earlier sentences hold query words too, which used to pull the
        // window back until the best match sat at its very end.
        var text = String(repeating: "Nothing here is about the question at all. ", count: 15)
        for number in 1...8 { text += "Rental car cover note \(number) applies to every trip abroad. " }
        let best = "Rental car damage cover pays for damage to the rental car."
        text += best + "\nUp to $150 per day.\nUp to $2,000 per loss.\n\n"
        text += String(repeating: "Nothing here is about the question at all. ", count: 20)
        let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords("rental car damage cover"))
        #expect(found.best.map { String(Array(text)[found.matches[$0].range]) } == best)
        let window = FindText.window(of: text, matches: found.matches, best: found.best, budget: 500)
        #expect(window.contains(best))
        #expect(window.contains("Up to $150 per day."), "\(window)")
        #expect(window.contains("Up to $2,000 per loss."), "\(window)")
        #expect(window.hasSuffix("Up to $2,000 per loss.…"), "the paragraph ends at the blank line: \(window)")
    }

    @Test func tailStopsAtHeadingsWithFiguresOrInTitleCase() throws {
        for heading in ["SECTION 5", "Baggage Delay", "4.2 Baggage delay", "What is not covered", "Exclusions:"] {
            let text = "Rental car damage cover pays for damage to the car.\nUp to $150 per day.\n" + heading
                + "\nBaggage delay is paid at $40 a day for essentials."
            let chars = Array(text)
            let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords("rental car damage"))
            let matched = try #require(found.best.map { found.matches[$0].range })
            let end = FindText.tailEnd(after: matched, chars: chars, sentences: FindText.spans(chars), budget: 400)
            #expect(String(chars[matched.upperBound..<end]) == "\nUp to $150 per day.", "heading \(heading)")
        }
    }

    /// Table-like lines carry the figures the tail is there to keep.
    @Test func valueLinesAreNotHeadings() throws {
        for value in ["12 Hours", "USD 40 PER DAY", "NIL", "Excess: Nil", "AB12-345", "10:00 AM", "150 EUR"] {
            let text = "Baggage delay cover pays after the waiting period below.\n" + value
                + "\nBaggage delay is paid at forty a day for essentials."
            let chars = Array(text)
            let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords("waiting period"))
            let matched = try #require(found.best.map { found.matches[$0].range })
            let end = FindText.tailEnd(after: matched, chars: chars, sentences: FindText.spans(chars), budget: 400)
            #expect(String(chars[matched.upperBound..<end]).contains(value), "value line \(value)")
        }
    }

    @Test func aHeadingNeedsBodyTextAfterIt() {
        #expect(FindText.isHeading(Array("Not Covered")[...], next: Array("Up to Trip Cost")[...]) == false)
        #expect(FindText.isHeading(Array("Not Covered")[...], next: Array("Loss of cash is not covered.")[...]))
        #expect(FindText.isHeading(Array("Not Covered")[...], next: nil) == false)
    }

    @Test func pageWordsLeaveOutPicturesAndTheirText() async throws {
        let (index, _, ids) = try await Self.corpus(meaning: Self.overview)
        let shot = try #require(ids["Screenshot.png"])
        let found = try await index.wordsByChunk(fileIDs: [shot], words: ["boarding", "gate"], lastIsPrefix: false)
        #expect(found[shot] == nil, "a screenshot has no passage of plain text")
    }

    /// A paraphrased question can share no word with its answer page; that
    /// page stays, however many words another page holds.
    @Test func aMeaningPageWithNoQueryWordKeepsItsPlace() {
        let holding: [Int64: Set<Int>] = [1: [1, 2]]
        let scores = FindSearcher.pageScores(holding: holding, pages: 2)
        #expect(FindSearcher.betterPage(than: 2, holding: holding, scores: scores) == nil)
    }

    @Test func oneWordNeverMovesAMeaningMatch() {
        let holding: [Int64: Set<Int>] = [1: [0], 2: [0]]
        #expect(FindSearcher.betterPage(than: 1, holding: holding, scores: [1: 0.1, 2: 3]) == nil)
    }

    /// The index stems words its own way; a page moves only when the
    /// passage matcher also finds the query on the page it leaves, so the
    /// page given back has a match to centre its window on.
    @Test func aMoveNeedsTheMatcherToFindTheQueryOnTheMeaningPage() {
        #expect(FindSearcher.matcherFinds(in: "Refund for a cancelled ticket.", words: ["refund"]))
        #expect(!FindSearcher.matcherFinds(in: "She runs every morning.", words: ["running"]))
    }

    /// The meaning page always comes back, even when its best sentence is
    /// the one the chosen page shares through the chunks' overlap.
    @Test func theMeaningPageComesBackEvenWhenItsBestSentenceRepeats() {
        let shared = "Lost baggage cover pays essentials."
        let result = FindResult(url: URL(filePath: "/r/P.pdf"), kind: .pdf, modified: .now, location: nil, before: "",
                                hit: "", after: "", reasons: [.words], score: 1, passage: shared + " More.",
                                matches: [FindPassageMatch(range: 0..<35, score: 2)], bestMatch: 0)
        let near = FindOtherPassage(location: nil, text: "Earlier figure 300. " + shared,
                                    matches: [FindPassageMatch(range: 20..<55, score: 2)], bestMatch: 0,
                                    nearestInMeaning: true)
        var plain = near
        plain.nearestInMeaning = false
        #expect(FindSearcher.repeats(plain, of: result))
        #expect(FindSearcher.keeps(near, beside: result))
        #expect(!FindSearcher.keeps(plain, beside: result))
    }

    @Test func aMovedResultAlwaysGetsItsMeaningPageBack() {
        // Five eligible results, room for three extras; the fifth was moved off its meaning page.
        #expect(FindSearcher.secondPassageResults(eligible: [0, 1, 2, 3, 4], moved: [4], limit: 3) == [0, 1, 2, 4])
        #expect(FindSearcher.secondPassageResults(eligible: [0, 1], moved: [], limit: 3) == [0, 1])
    }

    @Test func windowTailStopsAtTheNextHeading() throws {
        let filler = String(repeating: "Unrelated words fill this part of the page. ", count: 12)
        let text = filler + "Baggage delay cover pays for essentials.\nUSD 40 PER DAY.\nCLAIMS\n"
            + String(repeating: "Send every claim within thirty days. ", count: 12)
        let chars = Array(text)
        let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords("baggage delay"))
        let matched = try #require(found.best.map { found.matches[$0].range })
        let end = FindText.tailEnd(after: matched, chars: chars, sentences: FindText.spans(chars), budget: 400)
        #expect(String(chars[matched.upperBound..<end]) == "\nUSD 40 PER DAY.",
                "a figure in capitals is kept; the heading after it is not")
        let window = FindText.window(of: text, matches: found.matches, best: found.best, budget: 400)
        #expect(window.contains("USD 40 PER DAY."))
    }
}
