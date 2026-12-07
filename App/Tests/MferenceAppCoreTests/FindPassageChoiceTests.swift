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
    static let houseRules = [
        "Tenants may keep one cat or one small dog with written consent.",
        "Quiet hours start at ten. Guests are allowed for up to fourteen nights.",
    ]

    /// A guide of four pages, house rules of two, and enough unrelated files
    /// for the meaning gate's z-score to have a spread.
    static func corpus(meaning: String) async throws -> (index: FindIndex, embedder: MeaningAsEmbedder) {
        let index = try FindIndex(directory: nil)
        let embedder = MeaningAsEmbedder(meaning: meaning)
        var inode: Int64 = 1
        func add(_ name: String, _ pages: [String]) async throws {
            let id = try await index.upsertFile(path: "/r/\(name)", root: "/r", kind: .pdf, size: 1, modified: .now,
                                                inode: inode, device: 1, lastUsed: nil)
            inode += 1
            try await index.storeText(fileID: id, name: name, chunks: pages.enumerated().map {
                FindIndex.ChunkInput(location: "Page \($0.offset + 1)", text: $0.element)
            }, contentHash: name)
        }
        try await add("Travel claims guide.pdf", guidePages)
        try await add("House rules.pdf", houseRules)
        for number in 0..<60 {
            try await add("grocery \(number).pdf", ["Grocery list apples bread milk butter \(number)"])
        }
        let pending = try await index.pendingChunks(limit: 500)
        let vectors = try await embedder.embed(documents: pending.map { FindEmbeddingInput(title: nil, text: $0.text) })
        try await index.storeVectors(zip(pending, vectors).map {
            (chunkID: $0.chunkID, fileID: $0.fileID, vector: FindVectors.prepare($1))
        })
        return (index, embedder)
    }

    static func call(_ query: String) -> ToolCall {
        ToolCall(id: "1", name: "search_files", arguments: .object(["query": .string(query)]), argumentsJSON: "{}")
    }

    // MARK: Which page of a file

    @Test func thePageWithTheQuestionsOwnWordsBeatsAnOverviewPage() async throws {
        let (index, embedder) = try await Self.corpus(meaning: Self.overview)
        let results = try await FindSearcher(index: index, embedder: embedder)
            .search(FindQuery("worked example refund for a cancelled train ticket"))
        let first = try #require(results.strong.first)
        #expect(first.name == "Travel claims guide.pdf")
        #expect(first.reasons.contains(.meaning), "the file still qualifies by meaning")
        #expect(first.location == "Page 4", "not the overview, which shares only the guide's own words")
        #expect(first.passage.contains("earns a refund of 84"))
    }

    @Test func aMeaningPageKeepsItsPlaceAgainstOneSharedWord() async throws {
        let (index, embedder) = try await Self.corpus(meaning: Self.houseRules[0])
        let results = try await FindSearcher(index: index, embedder: embedder).search(FindQuery("pets allowed"))
        let first = try #require(results.strong.first)
        #expect(first.name == "House rules.pdf")
        #expect(first.location == "Page 1", "one shared word does not outweigh the closest meaning")
    }

    @Test func chatGetsASecondPassageFromAnotherPage() async throws {
        let (index, embedder) = try await Self.corpus(meaning: Self.overview)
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
        let (index, embedder) = try await Self.corpus(meaning: Self.overview)
        let plain = try await FindSearcher(index: index, embedder: embedder)
            .search(FindQuery("worked example refund for a cancelled train ticket"))
        #expect(plain.strong.allSatisfy { $0.otherPassages.isEmpty }, "the Find window does not pay for chat's extras")
        let asked = try await FindSearcher(index: index, embedder: embedder, otherPassages: 5)
            .search(FindQuery("grocery apples"))
        #expect(asked.results.allSatisfy { $0.otherPassages.isEmpty }, "one-page files have no other page")
    }

    @Test func chosenPageScoresWordsByHowRareTheyAreInTheFile() {
        // Four pages; "refund" is on all of them, "train" on the last only.
        let holding: [Int64: Set<Int>] = [1: [0], 2: [0, 1], 3: [0, 1], 4: [0, 1, 2, 3]]
        let scores = FindSearcher.pageScores(holding: holding, pages: 4)
        #expect((scores[1] ?? 9) < 0.2, "a word on every page says little about which page")
        #expect((scores[4] ?? 0) > (scores[2] ?? 9) + 2)
        #expect(FindSearcher.betterPage(than: 1, holding: holding, scores: scores, queryWords: 4) == 4)
        #expect(FindSearcher.betterPage(than: 4, holding: holding, scores: scores, queryWords: 4) == nil)
        // One shared word never moves a meaning match.
        #expect(FindSearcher.betterPage(than: 9, holding: [2: [1]], scores: [2: 1.2], queryWords: 2) == nil)
    }

    // MARK: A figure for a different rule

    /// The asked-for amount is kept on a separate sheet; the only figure
    /// near the term belongs to another limit. The tool can only send both;
    /// the rule in the prompt is what keeps the model from reading the
    /// limit as the answer.
    @Test func aTermInsideAnotherLimitReachesTheModelWithItsPointer() async throws {
        let folder = try FindTempFolder()
        let filler = String(repeating: "This section describes the plan in general terms for every member. ", count: 4)
        try folder.write("Member guide.txt", filler
            + "Your personal copay amounts are printed on the schedule of benefits sent with your card. "
            + "The plan pays covered care in full, less the amount of any copay, up to a maximum of $2,500 a year. "
            + filler)
        let indexer = FindIndexer(index: try FindIndex(directory: nil), extractor: InProcessFindExtractor(),
                                  embedder: HashingTextEmbedder(),
                                  configuration: .init(roots: [folder.url], rules: FindCrawlRules()))
        try await indexer.syncAll()
        await indexer.waitUntilIdle()
        let index = await indexer.index
        let toolbox = FilesToolbox { text in
            try await FindSearcher(index: index, embedder: HashingTextEmbedder(), meaningFocus: 5, otherPassages: 5)
                .search(FindQuery(text, limit: 10))
        }
        let outcome = await toolbox.run(Self.call("my copay amount"))
        #expect(outcome.content.contains("up to a maximum of $2,500"))
        #expect(outcome.content.contains("printed on the schedule of benefits"), "where the amount really is")
    }

    @Test func filesPromptAnswersOnlyWithValuesStatedForWhatWasAsked() throws {
        let prompt = try #require(FilesToolbox { _ in FindResults(query: "", results: [], wordsOnly: true, seconds: 0) }
            .systemPrompt(now: .now))
        #expect(prompt.contains("only when a passage gives it for exactly what was asked"))
        #expect(prompt.contains("a different rule, limit or item"))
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

    @Test func windowTailStopsAtTheNextHeading() {
        let filler = String(repeating: "Unrelated words fill this part of the page. ", count: 12)
        let text = filler + "Baggage delay cover pays for essentials.\nUp to $40 per day.\nCLAIMS\n"
            + String(repeating: "Send every claim within thirty days. ", count: 12)
        let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords("baggage delay"))
        let window = FindText.window(of: text, matches: found.matches, best: found.best, budget: 400)
        #expect(window.contains("Up to $40 per day."))
        #expect(window.contains("Baggage delay cover pays for essentials."))
    }
}
