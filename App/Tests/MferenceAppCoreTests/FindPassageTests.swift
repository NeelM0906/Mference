import Foundation
@testable import MferenceAppCore
import Synchronization
import Testing

/// Where in a chunk the query matched, and the window around it that the
/// chat tool sends (review #1: Quick answered F5 from the first 900
/// characters of a chunk whose PTO paragraph lay past them).
@Suite struct FindPassageTests {
    static let filler = "Questions about this section go to people@northwind.example. "
        + "Managers are responsible for applying this policy consistently across their teams. "

    static func call(_ query: String) -> ToolCall {
        ToolCall(id: "1", name: "search_files", arguments: .object(["query": .string(query)]),
                 argumentsJSON: "{}")
    }

    // MARK: The F5 fixture, end to end

    @Test func handbookFixtureStillPutsTheAnswerPastCharacter900() throws {
        let chunks = FindText.chunks(FindHandbookFixture.text)
        #expect(chunks.count == 1, "one page, one chunk, as in the live pass")
        let chunk = try #require(chunks.first { $0.contains(FindHandbookFixture.answer) })
        let offset = chunk.distance(from: chunk.startIndex,
                                    to: try #require(chunk.range(of: FindHandbookFixture.answer)).lowerBound)
        #expect(offset > 900, "the fixture must reproduce the live failure (answer at \(offset))")
    }

    @Test func ptoAnswerPastCharacter900ReachesTheModel() async throws {
        let folder = try FindTempFolder()
        try folder.write("Northwind employee handbook 2026.txt", FindHandbookFixture.text)
        let indexer = FindIndexer(index: try FindIndex(directory: nil), extractor: InProcessFindExtractor(),
                                  embedder: HashingTextEmbedder(),
                                  configuration: .init(roots: [folder.url], rules: FindCrawlRules()))
        try await indexer.syncAll()
        await indexer.waitUntilIdle()
        let index = await indexer.index
        let toolbox = FilesToolbox { text in
            try await FindSearcher(index: index, embedder: HashingTextEmbedder(), meaningFocus: 5)
                .search(FindQuery(text, limit: 10))
        }
        for query in [FindHandbookFixture.question, "PTO days third year", "paid time off days per year"] {
            let outcome = await toolbox.run(Self.call(query))
            #expect(outcome.content.contains(FindHandbookFixture.answer), "query: \(query)\n\(outcome.content)")
            #expect(outcome.content.contains("Years 1-2: 15 days per year."), "query: \(query)")
            #expect(outcome.citations.first?.label == "Northwind employee handbook 2026.txt")
        }
    }

    @Test func searcherRecordsWhereTheWordsMatched() async throws {
        let index = try FindIndex(directory: nil)
        let id = try await index.upsertFile(path: "/r/handbook.txt", root: "/r", kind: .text, size: 1, modified: .now,
                                            inode: 1, device: 1, lastUsed: nil)
        let chunk = try #require(FindText.chunks(FindHandbookFixture.text).first {
            $0.contains(FindHandbookFixture.answer)
        })
        try await index.storeText(fileID: id, name: "handbook.txt", chunks: [.init(location: "Page 3", text: chunk)],
                                  contentHash: "h")
        let result = try #require(try await FindSearcher(index: index, embedder: nil)
            .searchWords(FindQuery("PTO days third year")).strong.first)
        let best = try #require(result.bestMatch)
        let text = Array(result.passage)
        let matched = String(text[result.matches[best].range])
        #expect(matched.contains("days per year"))
        #expect(result.matches.map(\.range.lowerBound) == result.matches.map(\.range.lowerBound).sorted(),
                "matches are in reading order")
        #expect(result.matches.count >= 3, "every sentence with query words is a match")
    }

    // MARK: Matches

    @Test func matchesScoreSentencesByQueryWords() throws {
        let text = "6. REMOTE WORK\nWork from home two days a week. "
            + "PAID TIME OFF. Years 1-2: 15 days per year. Years 3-5: 20 days per year."
        let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords("PTO days in year 3"))
        let chars = Array(text)
        let matched = found.matches.map { String(chars[$0.range]) }
        #expect(matched == ["Work from home two days a week.", "Years 1-2: 15 days per year.",
                            "Years 3-5: 20 days per year."])
        // "3" is a word of "3-5" to the index too, so the year-3 line wins.
        #expect(found.matches.map(\.score) == [1, 2, 3])
        #expect(found.best == 2)
    }

    /// The index matches plurals and splits on hyphens; the passage matcher
    /// must find the same sentence, or the window falls back to the start.
    @Test func wordFormsTheIndexMatchesFindTheirSentence() {
        let filler = String(repeating: "Nothing in this part is relevant to anything asked. ", count: 25)
        let text = filler + "Employees may carry over unused days under these policies. "
            + "Bring a mask while COVID-19 rules apply. Leaves are approved by a manager."
        let cases: [(query: String, sentence: String)] = [
            ("employee policy", "Employees may carry over unused days under these policies."),
            ("covid rule", "Bring a mask while COVID-19 rules apply."),
            ("leave manager", "Leaves are approved by a manager."),
        ]
        for (query, sentence) in cases {
            let found = FindText.passageMatches(in: text, queryWords: FindText.queryWords(query))
            guard let best = found.best.map({ found.matches[$0] }) else {
                Issue.record("no match for \(query)")
                continue
            }
            #expect(String(Array(text)[best.range]) == sentence, "\(query)")
            #expect(best.score == 2, "\(query)")
            #expect(FindText.window(of: text, matches: found.matches, best: found.best).contains(sentence))
        }
        #expect(Array(filler).count > FindText.windowCharacters, "the sentences sit past the first window")
    }

    @Test func headingLinesAreTheirOwnSpans() {
        let text = "6. REMOTE WORK\nEmployees may work remotely with approval."
        let found = FindText.passageMatches(in: text, queryWords: ["remotely"])
        let chars = Array(text)
        #expect(found.matches.map { String(chars[$0.range]) } == ["Employees may work remotely with approval."])
    }

    @Test func lastWordMatchesAsAPrefixWhileTyping() {
        let text = "Up to 5 unused days carry over to the next year."
        #expect(FindText.passageMatches(in: text, queryWords: ["carr"], lastIsPrefix: false).matches.isEmpty)
        #expect(FindText.passageMatches(in: text, queryWords: ["carr"], lastIsPrefix: true).matches.count == 1)
    }

    @Test func noQueryWordsMeansNoMatches() {
        let found = FindText.passageMatches(in: "Tenant may keep one cat.", queryWords: ["boiler"])
        #expect(found.matches.isEmpty)
        #expect(found.best == nil)
    }

    // MARK: Windows

    static func passage(_ parts: [String]) -> (text: String, matches: [FindPassageMatch]) {
        var text = ""
        var matches: [FindPassageMatch] = []
        for part in parts {
            if part.hasPrefix("!") {
                let sentence = String(part.dropFirst(2))
                let score = part.dropFirst().first == "2" ? 2 : 1
                let start = text.count
                text += sentence
                matches.append(FindPassageMatch(range: start..<text.count, score: score))
                text += " "
            } else {
                text += part
            }
        }
        return (text, matches)
    }

    @Test func shortPassagesAreSentWhole() {
        let (text, matches) = Self.passage(["Intro. ", "!1Tenant may keep one cat.", "Outro."])
        #expect(FindText.window(of: text, matches: matches, best: 0, budget: 1_200) == text)
    }

    @Test func windowCentresOnTheBestMatchWithinTheBudget() throws {
        let before = String(repeating: Self.filler, count: 10)
        let after = String(repeating: Self.filler, count: 10)
        let (text, matches) = Self.passage([before, "!2Years 3-5: 20 days per year.", after])
        let window = FindText.window(of: text, matches: matches, best: 0, budget: 600)
        #expect(window.contains("Years 3-5: 20 days per year."))
        #expect(window.count <= 600 + 2, "the budget plus the two ellipses")
        #expect(window.count > 400, "neighbouring text fills the budget")
        #expect(window.hasPrefix("…") && window.hasSuffix("…"))
        let at = try #require(window.range(of: "Years 3-5")).lowerBound
        let lead = window.distance(from: window.startIndex, to: at)
        #expect(lead > 150 && lead < 450, "about centred (match at \(lead))")
        // Cut at sentence starts and ends, not mid-word.
        #expect(window.dropFirst().hasPrefix("Questions") || window.dropFirst().hasPrefix("Managers"))
        #expect(window.dropLast().hasSuffix("."))
    }

    @Test func windowAtTheStartAndEndOfThePassage() {
        let tail = String(repeating: Self.filler, count: 12)
        let (first, firstMatches) = Self.passage(["!1PAID TIME OFF.", tail])
        let start = FindText.window(of: first, matches: firstMatches, best: 0, budget: 500)
        #expect(start.hasPrefix("PAID TIME OFF."), "no leading ellipsis at the start")
        #expect(start.hasSuffix("…"))
        #expect(start.count <= 502)

        let (last, lastMatches) = Self.passage([tail, "!1Sick leave is separate: 10 days per year."])
        let end = FindText.window(of: last, matches: lastMatches, best: 0, budget: 500)
        #expect(end.hasSuffix("Sick leave is separate: 10 days per year."), "no trailing ellipsis at the end")
        #expect(end.hasPrefix("…"))
        #expect(end.count <= 502)
    }

    @Test func windowKeepsContextWhereSentencesNeverEnd() {
        // Text pulled from a PDF table or a form often has no full stops.
        let run = String(repeating: "allowance per employee per month in euros ", count: 20)
        let text = run + "carry over limit five days " + run
        let start = run.count
        let window = FindText.window(of: text, matches: [FindPassageMatch(range: start..<(start + 26), score: 1)],
                                     best: 0, budget: 500)
        #expect(window.contains("carry over limit five days"))
        #expect(window.count > 420, "a far sentence boundary does not eat the context (\(window.count))")
    }

    @Test func aMatchLongerThanTheBudgetIsCutAtAWord() {
        let long = String(repeating: "carry over days ", count: 60) + "end."
        let (text, matches) = Self.passage([String(repeating: Self.filler, count: 4), "!1" + long])
        let window = FindText.window(of: text, matches: matches, best: 0, budget: 300)
        #expect(window.hasPrefix("…carry over"))
        #expect(window.count <= 302)
        #expect(window.dropLast().hasSuffix("days") || window.dropLast().hasSuffix("over")
                || window.dropLast().hasSuffix("carry"))
    }

    @Test func nearbyHitsShareTheWindow() {
        let gap = String(repeating: Self.filler, count: 2)
        let (text, matches) = Self.passage([String(repeating: Self.filler, count: 10),
                                            "!1Full-time employees accrue PTO each pay period.", gap,
                                            "!2Years 3-5: 20 days per year.", String(repeating: Self.filler, count: 10)])
        let window = FindText.window(of: text, matches: matches, best: 1, budget: 700)
        #expect(window.contains("accrue PTO each pay period."))
        #expect(window.contains("Years 3-5: 20 days per year."))
    }

    @Test func farApartHitsKeepTheBestOne() {
        let gap = String(repeating: Self.filler, count: 12)
        let (text, matches) = Self.passage(["!1Remote work needs approval from People Operations.", gap,
                                            "!2Years 3-5: 20 days per year.", gap])
        let window = FindText.window(of: text, matches: matches, best: 1, budget: 500)
        #expect(window.contains("Years 3-5: 20 days per year."))
        #expect(!window.contains("Remote work needs approval"))
    }

    // MARK: Meaning-only hits

    @Test func meaningOnlyHitFocusesTheClosestSpan() async throws {
        let filler = String(repeating: Self.filler, count: 9)
        let passage = filler + "Tenant may keep one cat with a refundable deposit. " + filler
        let embedder = HashingTextEmbedder()
        let vector = try await embedder.embed(query: FindEmbeddingPrompts.query("are pets allowed"))
        let match = try #require(try await FindSearcher.meaningMatch(in: passage, query: vector, embedder: embedder))
        let span = String(Array(passage)[match.range])
        #expect(span.contains("Tenant may keep one cat"))
        #expect(match.score == 0)
        #expect(span.count <= FindSearcher.meaningSpanCharacters + 200)
    }

    @Test func toolSendsTheMeaningSpanNotTheChunkStart() async throws {
        let filler = String(repeating: Self.filler, count: 9)
        let passage = filler + "Tenant may keep one cat with a refundable deposit. " + filler
        let start = filler.count
        let result = FindResult(url: URL(filePath: "/r/Lease.pdf"), kind: .pdf, modified: .now, location: "Page 4",
                                before: "", hit: "", after: "", reasons: [.meaning], score: 3, passage: passage,
                                matches: [FindPassageMatch(range: start..<(start + 50), score: 0)], bestMatch: 0)
        let toolbox = FilesToolbox { _ in FindResults(query: "pets", results: [result], wordsOnly: false, seconds: 0) }
        let outcome = await toolbox.run(Self.call("pets"))
        #expect(outcome.content.contains("Tenant may keep one cat"))
        #expect(outcome.content.contains("[1] Lease.pdf (Page 4)"), "the file and its page")
    }

    /// Embeds queries, fails on passages (a model that failed to load midway).
    final class PassageFailingEmbedder: FindTextEmbedding {
        struct Failure: Error {}
        let inner = HashingTextEmbedder()
        let attempts = Mutex(0)
        var fingerprint: String { inner.fingerprint }
        func embed(documents: [FindEmbeddingInput]) async throws -> [[Float]] {
            attempts.withLock { $0 += 1 }
            throw Failure()
        }
        func embed(query: String) async throws -> [Float] { try await inner.embed(query: query) }
        func unload() async {}
    }

    @Test func aFailedFocusKeepsTheResults() async throws {
        let index = try await Self.meaningCorpus()
        let embedder = PassageFailingEmbedder()
        let results = try await FindSearcher(index: index, embedder: embedder, meaningFocus: 5)
            .search(FindQuery("pets allowed"))
        #expect(embedder.attempts.withLock { $0 } == 1, "the focus was tried, and failed")
        let first = try #require(results.strong.first, "the search still answers")
        #expect(first.name == "Lease.txt")
        #expect(first.matches.isEmpty)
    }

    @Test func spansEndAtCJKStopsAndUncasedLinesAreNotHeadings() {
        let chinese = Array("租户可以养一只猫。押金可退还。")
        #expect(FindText.spans(chinese).count == 2)
        let wrapped = Array("किरायेदार एक बिल्ली रख सकता है\nऔर जमा राशि वापस मिलेगी")
        #expect(FindText.spans(wrapped).count == 1, "a wrapped line in an uncased script is not a heading")
        let hindi = Array("किरायेदार एक बिल्ली रख सकता है। जमा राशि वापस मिलेगी।")
        #expect(FindText.spans(hindi).count == 2, "the danda ends a sentence")
    }

    static func meaningCorpus() async throws -> FindIndex {
        let index = try FindIndex(directory: nil)
        let embedder = HashingTextEmbedder()
        let filler = String(repeating: Self.filler, count: 3)
        let chunk = filler + "Tenant may keep one cat or one dog; two cats or two dogs need written consent. " + filler
        let id = try await index.upsertFile(path: "/r/Lease.txt", root: "/r", kind: .text, size: 1, modified: .now, inode: 1,
                                            device: 1, lastUsed: nil)
        try await index.storeText(fileID: id, name: "Lease.txt", chunks: [.init(location: nil, text: chunk)],
                                  contentHash: "a")
        // Unrelated files give the query's cosine a spread to stand out from.
        for (offset, text) in ["Whisk the eggs with sugar until pale.", "The boiler service is due in October.",
                               "Quarterly revenue grew in the north region.", "Flight to Lisbon leaves at nine.",
                               "Renew the passport before the summer trip.", "Dentist checkup moved to Thursday.",
                               "Garden hose and seeds for the spring beds.", "Insurance premium rose by forty euros.",
                               "Team offsite agenda and dinner booking.", "Plumber quote for the kitchen sink."]
            .enumerated() {
            let other = try await index.upsertFile(path: "/r/\(offset).txt", root: "/r", kind: .text, size: 1, modified: .now,
                                                   inode: Int64(offset + 2), device: 1, lastUsed: nil)
            try await index.storeText(fileID: other, name: "\(offset).txt", chunks: [.init(location: nil, text: text)],
                                      contentHash: "h\(offset)")
        }
        let pending = try await index.pendingChunks(limit: 50)
        let vectors = try await embedder.embed(documents: pending.map { FindEmbeddingInput(title: nil, text: $0.text) })
        try await index.storeVectors(zip(pending, vectors).map {
            (chunkID: $0.chunkID, fileID: $0.fileID, vector: FindVectors.prepare($1))
        })
        return index
    }

    @Test func searcherFocusesMeaningOnlyHitsWhenAsked() async throws {
        let index = try await Self.meaningCorpus()
        let embedder = HashingTextEmbedder()
        let plain = try #require(try await FindSearcher(index: index, embedder: embedder)
            .search(FindQuery("pets allowed")).strong.first)
        #expect(plain.name == "Lease.txt")
        #expect(plain.matches.isEmpty, "no word of the query is in the lease")

        let focused = try #require(try await FindSearcher(index: index, embedder: embedder, meaningFocus: 5)
            .search(FindQuery("pets allowed")).strong.first)
        let best = try #require(focused.bestMatch)
        #expect(String(Array(focused.passage)[focused.matches[best].range]).contains("one cat or one dog"))
    }
}

extension FindIndexer {
    func setProgressIntervalForTests(_ interval: Duration) {
        progressInterval = interval
    }

    func noteProgressForTests() {
        noteProgress()
    }
}

/// The Find banner follows reading and learning as they go (review: "Reading
/// files: 0 of 13" stayed while 12 files were already learned).
@Suite struct FindStatusProgressTests {
    /// Reads like `InProcessFindExtractor`, but holds files named "slow" until
    /// released.
    final class HeldExtractor: FindExtracting, @unchecked Sendable {
        let inner = InProcessFindExtractor()
        let held = Mutex<[CheckedContinuation<Void, Never>]>([])
        let released = Mutex(false)
        var parallelism: Int { 4 }

        func extract(_ url: URL, kind: FindKind, options: FindExtractOptions) async -> FindExtraction {
            if url.lastPathComponent.hasPrefix("slow") {
                await withCheckedContinuation { continuation in
                    // One lock for the check and the append, so release() cannot slip between them.
                    let wait = held.withLock { list -> Bool in
                        guard !released.withLock({ $0 }) else { return false }
                        list.append(continuation)
                        return true
                    }
                    if !wait { continuation.resume() }
                }
            }
            return await inner.extract(url, kind: kind, options: options)
        }

        func prepare(_ url: URL, kind: FindKind, pieces: [FindMediaPiece]) async -> [URL?] {
            await inner.prepare(url, kind: kind, pieces: pieces)
        }

        func shutdown() async {}

        func release() {
            let waiting = held.withLock { list -> [CheckedContinuation<Void, Never>] in
                released.withLock { $0 = true }
                defer { list = [] }
                return list
            }
            for continuation in waiting { continuation.resume() }
        }
    }

    @Test func statusFollowsEachFileWhileABatchIsStillReading() async throws {
        let folder = try FindTempFolder()
        try folder.write("a.txt", "Tenant may keep one cat with a refundable deposit and written notice.")
        try folder.write("b.txt", "Whisk the eggs with sugar until pale and fluffy, then bake it.")
        try folder.write("slow.txt", "The boiler service is due every October before the winter starts.")
        let seen = Mutex<[FindIndexStatus]>([])
        let extractor = HeldExtractor()
        let indexer = FindIndexer(index: try FindIndex(directory: nil), extractor: extractor, embedder: nil,
                                  configuration: .init(roots: [folder.url], rules: FindCrawlRules()),
                                  onStatus: { status in seen.withLock { $0.append(status) } })
        try await indexer.syncAll()
        let reading = Task { try await indexer.readStep() }
        var progressed = false
        for _ in 0..<150 {
            if seen.withLock({ list in list.contains { $0.phase == .reading && $0.readFiles == 2 } }) {
                progressed = true
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        extractor.release()
        _ = try await reading.value
        #expect(progressed, "the banner counts files read while the slow one is still open")
        #expect(seen.withLock { $0.last?.readFiles } == 3)
    }

    @Test func noStatusArrivesAfterStop() async throws {
        let folder = try FindTempFolder()
        for name in ["a", "b", "c", "d"] {
            try folder.write("\(name).txt", "Tenant may keep one cat with a refundable deposit, file \(name).")
        }
        let seen = Mutex<[FindIndexStatus]>([])
        let indexer = FindIndexer(index: try FindIndex(directory: nil), extractor: InProcessFindExtractor(),
                                  embedder: nil, configuration: .init(roots: [folder.url], rules: FindCrawlRules()),
                                  onStatus: { status in seen.withLock { $0.append(status) } })
        try await indexer.syncAll()
        // Files read inside one progress interval leave an update waiting on it.
        await indexer.setProgressIntervalForTests(.seconds(2))
        #expect(try await indexer.readStep())
        var waited = 0
        while await indexer.progressIsPending, waited < 100 {
            try await Task.sleep(for: .milliseconds(10))
            waited += 1
        }
        // An update now waits out the interval: the one Turn off must silence.
        await indexer.noteProgressForTests()
        #expect(await indexer.progressIsPending, "the test needs an update still to come")
        await indexer.stop()
        seen.withLock { $0 = [] }
        try await Task.sleep(for: .milliseconds(2_300))
        #expect(seen.withLock { $0 }.isEmpty, "a stopped indexer (Find turned off) must not overwrite the banner")
    }

    @Test func learningPublishesItsProgress() async throws {
        let folder = try FindTempFolder()
        try folder.write("a.txt", "Tenant may keep one cat with a refundable deposit and written notice.")
        let seen = Mutex<[FindIndexStatus]>([])
        let indexer = FindIndexer(index: try FindIndex(directory: nil), extractor: InProcessFindExtractor(),
                                  embedder: HashingTextEmbedder(),
                                  configuration: .init(roots: [folder.url], rules: FindCrawlRules()),
                                  onStatus: { status in seen.withLock { $0.append(status) } })
        try await indexer.syncAll()
        #expect(try await indexer.readStep())
        seen.withLock { $0 = [] }
        #expect(try await indexer.learnStep())
        for _ in 0..<150 where !seen.withLock({ $0.contains { $0.learnedFiles == 1 } }) {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(seen.withLock { $0.contains { $0.learnedFiles == 1 } }, "learning tells the banner as it goes")
    }
}
