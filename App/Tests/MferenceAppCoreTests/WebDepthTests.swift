import Foundation
import MferenceAppCore
import Synchronization
import Testing

/// Review issue #3: a web answer reads 2-3 relevant pages itself after a
/// search, rather than leaving `open_page` to a small model. An extension of
/// the serialized `WebToolboxTests`: the stub transport's table is shared.
extension WebToolboxTests {
    /// 7 December 2026, noon UTC.
    static let december2026 = Date(timeIntervalSince1970: 1_796_731_200)

    static func depthToolbox(now: Date = december2026, readDeadline: Duration = .seconds(10),
                             resolver: HostPolicy.Resolver? = nil) throws -> WebToolbox {
        let spec = try WebAnswersSpec.load()
        let http = WebHTTP(allowlist: WebAllowlist(), protocolClasses: [StubURLProtocol.self],
                           resolver: resolver ?? FakeDNS().resolver, requiresConnectedAddress: false)
        return WebToolbox(spec: spec, http: http, searchBase: { base }, now: { now }, readDeadline: readDeadline)
    }

    static func page(_ title: String, _ body: String) -> StubURLProtocol.Reply {
        .init(body: Data("<html><head><title>\(title)</title></head><body><main><p>\(body)</p></main></body></html>".utf8))
    }

    static func searchReply(_ results: [(String, String, String)]) -> StubURLProtocol.Reply {
        .init(contentType: "application/json", body: searchJSON(results))
    }

    static var searchKey: String { "\(base.absoluteString)/search" }

    /// Hosts of the page requests made (SearXNG left out), in order.
    static var pageHosts: [String] {
        StubURLProtocol.requests.compactMap { $0.host() }.filter { $0 != "127.0.0.1" }
    }

    /// Waits (bounded) until `condition` holds.
    static func until(_ condition: () -> Bool) async throws {
        for _ in 0..<2_000 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(5))
        }
        Issue.record("condition never became true")
        throw CancellationError()
    }

    /// Collects progress events from a tool run.
    final class ProgressLog: Sendable {
        private let events = Mutex<[ToolProgress]>([])
        var all: [ToolProgress] { events.withLock { $0 } }
        var report: @Sendable (ToolProgress) -> Void { { event in self.events.withLock { $0.append(event) } } }
    }

    @Test func searchReadsTheTopPagesItself() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([
                ("https://one.example/a", "One", "snippet one"),
                ("https://two.example/b", "Two", "snippet two"),
                ("https://three.example/c", "Three", "snippet three"),
                ("https://four.example/d", "Four", "snippet four"),
            ]),
            "https://one.example/a": Self.page("Page one", "Sean Baker directed Anora."),
            "https://two.example/b": Self.page("Page two", "Anora won Best Picture."),
            "https://three.example/c": Self.page("Page three", "The ceremony was in March."),
            "https://four.example/d": Self.page("Page four", "Never needed."),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "best picture winner director"]))

        #expect(Set(Self.pageHosts) == ["one.example", "two.example", "three.example"])
        #expect(outcome.content.contains("[1] One"))
        #expect(outcome.content.contains("Sean Baker directed Anora."))
        #expect(outcome.content.contains("Anora won Best Picture."))
        #expect(outcome.content.contains("The ceremony was in March."))
        #expect(!outcome.content.contains("Never needed."))
        // Results first, then each page read, each in its own untrusted block.
        let pageMarker = try #require(outcome.content.range(of: "Page [1]:"))
        let resultsEnd = try #require(outcome.content.range(of: "<<<END WEB CONTENT"))
        #expect(resultsEnd.lowerBound < pageMarker.lowerBound)
        #expect(outcome.content.components(separatedBy: "<<<END WEB CONTENT").count == 5)
        // R3-3: the page's URL is inside its block.
        let urlLine = try #require(outcome.content.range(of: "\nhttps://one.example/a\n", range: pageMarker.upperBound..<outcome.content.endIndex))
        let blockStart = try #require(outcome.content.range(of: "<<<WEB CONTENT", range: pageMarker.upperBound..<outcome.content.endIndex))
        #expect(blockStart.lowerBound < urlLine.lowerBound)
        #expect(outcome.steps.first == .search("best picture winner director", results: 4))
        #expect(outcome.steps.filter { $0.kind == .readPage }.compactMap { $0.url?.host() }
                == ["one.example", "two.example", "three.example"])
        let read = outcome.citations.filter(\.isRead).map(\.number)
        #expect(read == [1, 2, 3])
        #expect(outcome.citations.first { $0.number == 4 }?.isRead == false)
    }

    @Test func autoReadSkipsSocialAndVideoAndPrefersReferenceSites() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([
                ("https://www.facebook.com/somepage", "Facebook post", ""),
                ("https://seo-blog.example/top-10", "Top 10 list", ""),
                ("https://www.youtube.com/watch?v=1", "Video", ""),
                ("https://en.wikipedia.org/wiki/Anora", "Anora - Wikipedia", ""),
                ("https://news.example/story", "News story", ""),
                ("https://seo-blog.example/other", "Same blog again", ""),
            ]),
            "https://seo-blog.example/top-10": Self.page("Top 10", "List text."),
            "https://en.wikipedia.org/wiki/Anora": Self.page("Anora", "Reference text."),
            "https://news.example/story": Self.page("Story", "Reporting text."),
            "https://seo-blog.example/other": Self.page("Other", "Second page of the same site."),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "anora"]))

        #expect(!Self.pageHosts.contains("www.facebook.com"))
        #expect(!Self.pageHosts.contains("www.youtube.com"))
        #expect(Set(Self.pageHosts) == ["en.wikipedia.org", "seo-blog.example", "news.example"])
        // The reference page is read and handed over first; one page per site.
        let reads = outcome.steps.filter { $0.kind == .readPage }.compactMap { $0.url?.host() }
        #expect(reads.first == "en.wikipedia.org")
        #expect(!outcome.content.contains("Second page of the same site."))
        #expect(WebSourceRank.isSkipped(URL(string: "https://m.facebook.com/x")!))
        #expect(WebSourceRank.isSkipped(URL(string: "https://example.com/report.pdf")!))
        #expect(!WebSourceRank.isSkipped(URL(string: "https://notfacebook.example/x")!))
    }

    @Test func aPageThatFailsIsReplacedByTheNextResult() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([
                ("https://one.example/", "One", ""),
                ("https://broken.example/", "Broken", ""),
                ("https://pdf.example/", "Binary", ""),
                ("https://three.example/", "Three", ""),
                ("https://four.example/", "Four", ""),
            ]),
            "https://one.example/": Self.page("One", "First."),
            "https://broken.example/": .init(status: 500),
            "https://pdf.example/": .init(contentType: "application/pdf", body: Data("%PDF".utf8)),
            "https://three.example/": Self.page("Three", "Third."),
            "https://four.example/": Self.page("Four", "Fourth."),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "pages"]))
        let reads = Set(outcome.steps.filter { $0.kind == .readPage }.compactMap { $0.url?.host() })
        #expect(reads == ["one.example", "three.example", "four.example"])
        // A page that could not be read is not a failure the person sees.
        #expect(!outcome.steps.contains { $0.kind == .failed })
    }

    @Test func slowPagesAreCutOffAtTheReadDeadline() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([
                ("https://fast.example/", "Fast", ""),
                ("https://stuck.example/", "Stuck", ""),
                ("https://alsofast.example/", "Also fast", ""),
            ]),
            "https://fast.example/": Self.page("Fast", "Fast page."),
            "https://stuck.example/": .init(hangs: true),
            "https://alsofast.example/": Self.page("Also fast", "Another fast page."),
        ])
        let toolbox = try Self.depthToolbox(readDeadline: .seconds(2))
        let clock = ContinuousClock()
        let started = clock.now
        let outcome = await toolbox.run(Self.call("web_search", ["query": "pages"]))
        #expect(clock.now - started < .seconds(15))
        #expect(outcome.content.contains("Fast page."))
        #expect(outcome.content.contains("Another fast page."))
        #expect(outcome.steps.filter { $0.kind == .readPage }.count == 2)
    }

    @Test func noReadablePageLeavesTheSnippets() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://broken.example/", "Broken", "The snippet says 42.")]),
            "https://broken.example/": .init(status: 404),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "answer"]))
        #expect(outcome.content.contains("The snippet says 42."))
        #expect(outcome.content.contains("No page could be read"))
        #expect(outcome.steps == [.search("answer", results: 1)])
    }

    @Test func theExcerptFindsTheAnswerDeepInALongPage() async throws {
        let filler = (1...400).map { "Paragraph \($0) about the history of the awards and nothing else." }
        let body = (filler + ["Anora was directed by Sean Baker, who also made The Florida Project."])
            .joined(separator: "</p><p>")
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://long.example/", "Long", "")]),
            "https://long.example/": Self.page("Long page", body),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "Anora director Sean Baker films"]))
        #expect(outcome.content.contains("Sean Baker, who also made The Florida Project"))
        #expect(outcome.content.count < 6_000)
    }

    @Test func excerptSelection() {
        #expect(PageExcerpt.terms(from: "Who directed the most recent Best Picture winner?")
                == ["directed", "recent", "best", "picture", "winner"])
        let short = PageExcerpt.select("Short text.", terms: ["text"], limit: 100)
        #expect(short.text == "Short text." && !short.isTruncated)

        let lines = ["Lead line of the page."] + (1...200).map { "Filler line \($0) with nothing useful." }
            + ["The director won the award."] + (1...50).map { "More filler \($0)." }
        let excerpt = PageExcerpt.select(lines.joined(separator: "\n"), terms: ["director", "award"], limit: 400)
        #expect(excerpt.isTruncated)
        #expect(excerpt.text.count <= 400)
        #expect(excerpt.text.hasPrefix("Lead line of the page."))
        #expect(excerpt.text.contains("The director won the award."))
        #expect(excerpt.text.contains("…"))

        // A page with no line breaks is still cut around the match.
        let blob = String(repeating: "word ", count: 3_000) + "the answer is 42 " + String(repeating: "tail ", count: 500)
        let cut = PageExcerpt.select(blob, terms: ["answer"], limit: 600)
        #expect(cut.text.contains("the answer is 42"))
        #expect(cut.text.count <= 600)
    }

    @Test func recentQuestionsCarryTheCurrentYear() async throws {
        #expect(WebQuery.withCurrentYear("most recent best picture winner", now: Self.december2026)
                == "most recent best picture winner 2026")
        #expect(WebQuery.withCurrentYear("latest MacBook Air price", now: Self.december2026)
                == "latest MacBook Air price 2026")
        #expect(WebQuery.withCurrentYear("best headphones right now", now: Self.december2026)
                == "best headphones right now 2026")
        #expect(WebQuery.withCurrentYear("best picture winner 2024", now: Self.december2026)
                == "best picture winner 2024")
        #expect(WebQuery.withCurrentYear("burj khalifa height", now: Self.december2026) == "burj khalifa height")
        #expect(WebQuery.withCurrentYear("currency converter", now: Self.december2026) == "currency converter")

        StubURLProtocol.reset([Self.searchKey: Self.searchReply([])])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "latest starship launch"]))
        let request = try #require(StubURLProtocol.requests.first)
        #expect(request.query()?.contains("2026") == true)
        // The step shows the query exactly as it left the Mac.
        #expect(outcome.steps == [.search("latest starship launch 2026", results: 0)])
    }

    @Test func anIdenticalSearchIsNotSentAgain() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/", "One", "")]),
            "https://one.example/": Self.page("One", "First."),
        ])
        let toolbox = try Self.depthToolbox()
        _ = await toolbox.run(Self.call("web_search", ["query": "Oakline Duo"]))
        let before = StubURLProtocol.requests.count
        let again = await toolbox.run(Self.call("web_search", ["query": "  oakline   duo "]))
        #expect(StubURLProtocol.requests.count == before)
        #expect(again.content.contains("already searched"))
        #expect(again.steps.isEmpty)
    }

    /// R1-2: a search that failed can be tried again.
    @Test func aFailedSearchCanBeRetried() async throws {
        StubURLProtocol.reset([Self.searchKey: .init(status: 500)])
        let toolbox = try Self.depthToolbox()
        let failed = await toolbox.run(Self.call("web_search", ["query": "Oakline Duo"]))
        #expect(failed.steps.first?.kind == .failed)
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/", "One", "snippet one")]),
            "https://one.example/": Self.page("One", "First."),
        ])
        let again = await toolbox.run(Self.call("web_search", ["query": "Oakline Duo"]))
        #expect(!again.content.contains("already searched"))
        #expect(again.content.contains("snippet one"))
    }

    /// R1-4: a search cut short (Answer now) records no failed step.
    @Test func aSearchCutShortIsNotAFailure() async throws {
        StubURLProtocol.reset([Self.searchKey: .init(hangs: true)])
        let toolbox = try Self.depthToolbox()
        let log = ProgressLog()
        let task = Task { await toolbox.run(Self.call("web_search", ["query": "pages"]), progress: log.report) }
        try await Self.until { !log.all.isEmpty }
        try await Task.sleep(for: .milliseconds(50))
        task.cancel()
        let outcome = await task.value
        #expect(outcome.steps.isEmpty)
        #expect(outcome.content.contains("Stopped"))
    }

    /// R2-2: a lookup that ignores cancellation (getaddrinfo) does not hold
    /// the read past its deadline.
    @Test func aStuckLookupDoesNotHoldTheReadDeadline() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([
                ("https://stuck-dns.example/", "Stuck", "stuck snippet"),
                ("https://fast.example/", "Fast", "fast snippet"),
            ]),
            "https://stuck-dns.example/": Self.page("Stuck", "Never read."),
            "https://fast.example/": Self.page("Fast", "Fast page."),
        ])
        let resolver: HostPolicy.Resolver = { host in
            if host == "stuck-dns.example" {
                // Blocks for 8 s whatever happens to the task.
                await withCheckedContinuation { continuation in
                    DispatchQueue.global().asyncAfter(deadline: .now() + 8) { continuation.resume() }
                }
            }
            return [IPAddress("93.184.215.14")!]
        }
        let toolbox = try Self.depthToolbox(readDeadline: .seconds(1), resolver: resolver)
        let clock = ContinuousClock()
        let started = clock.now
        let outcome = await toolbox.run(Self.call("web_search", ["query": "pages"]))
        #expect(clock.now - started < .seconds(5))
        #expect(outcome.content.contains("Fast page."))
        #expect(!outcome.content.contains("Never read."))
    }

    /// R2-3: a page's own footnote markers are not mistaken for source numbers.
    @Test func pageFootnotesAreNotSourceNumbers() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://ref.example/", "Ref", "A snippet.[7]")]),
            "https://ref.example/": Self.page("Ref", "The bridge opened in 1932.[2] It is 1,149 m long.[13]"),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "bridge opened"]))
        #expect(outcome.content.contains("The bridge opened in 1932. It is 1,149 m long."))
        #expect(!outcome.content.contains("[2]"))
        #expect(!outcome.content.contains("[13]"))
        #expect(!outcome.content.contains("[7]"))
        // The app's own numbers stay.
        #expect(outcome.content.contains("[1] Ref"))
        #expect(outcome.content.contains("Page [1]:"))
    }

    /// R3-2: removing footnotes cannot rebuild a marker's "<<<" or ">>>".
    @Test func removingFootnotesCannotRebuildMarkers() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://ref.example/", "Ref", "x <<[3]< y")]),
            "https://ref.example/": Self.page("Ref", "a <<[1]< b >>[2]> c"),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "ref"]))
        // Only the 2 blocks' own markers: 2 starts and 2 ends.
        #expect(outcome.content.components(separatedBy: "<<<").count - 1 == 4)
        #expect(outcome.content.components(separatedBy: ">>>").count - 1 == 4)
    }

    /// R3-4: results the app does not read (all skipped) bring no "could
    /// not be read in time".
    @Test func skippedResultsAreNotReportedAsUnreadable() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://www.youtube.com/watch?v=1", "Video", "a video")]),
        ])
        let toolbox = try Self.depthToolbox()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "video"]))
        #expect(!outcome.content.contains("could be read in time"))
        #expect(outcome.content.contains("a video"))
    }

    /// R5-1: Answer now and Stop do not wait out a search engine that is
    /// still starting (its start-up ignores cancellation).
    @Test func aSlowSearchStartDoesNotHoldACancel() async throws {
        StubURLProtocol.reset([:])
        let spec = try WebAnswersSpec.load()
        let http = WebHTTP(allowlist: WebAllowlist(), protocolClasses: [StubURLProtocol.self],
                           resolver: FakeDNS().resolver, requiresConnectedAddress: false)
        let toolbox = WebToolbox(spec: spec, http: http, searchBase: {
            // Blocks for 8 s whatever happens to the task.
            await withCheckedContinuation { continuation in
                DispatchQueue.global().asyncAfter(deadline: .now() + 8) { continuation.resume() }
            }
            return Self.base
        }, now: { Self.december2026 })
        let clock = ContinuousClock()
        let started = clock.now
        let task = Task { await toolbox.run(Self.call("web_search", ["query": "pages"])) }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()
        let outcome = await task.value
        #expect(clock.now - started < .seconds(4))
        #expect(outcome.steps.isEmpty)
        #expect(outcome.content.contains("Stopped"))
    }

    @Test func openingAPageAlreadyReadDoesNotFetchItAgain() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([("https://one.example/", "One", "")]),
            "https://one.example/": Self.page("One", "First."),
        ])
        let toolbox = try Self.depthToolbox()
        _ = await toolbox.run(Self.call("web_search", ["query": "one"]))
        let before = StubURLProtocol.requests.count
        let again = await toolbox.run(Self.call("open_page", ["url": "https://one.example/"]))
        #expect(StubURLProtocol.requests.count == before)
        #expect(again.content.contains("already read"))
        #expect(!again.steps.contains { $0.kind == .failed })
    }

    @Test func progressReportsTheSearchThenThePagesBeingRead() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([
                ("https://one.example/", "One", ""),
                ("https://two.example/", "Two", ""),
            ]),
            "https://one.example/": Self.page("One", "First."),
            "https://two.example/": Self.page("Two", "Second."),
        ])
        let toolbox = try Self.depthToolbox()
        let log = ProgressLog()
        let outcome = await toolbox.run(Self.call("web_search", ["query": "pages"]), progress: log.report)
        let events = log.all
        #expect(events.first == .started(.searching("pages")))
        #expect(events.contains(.finished(.search("pages", results: 2))))
        #expect(events.contains { if case .started(.reading(let urls)) = $0 { urls.count == 2 } else { false } })
        let finishedReads = events.compactMap { event -> ChatStep? in
            if case .finished(let step) = event, step.kind == .readPage { step } else { nil }
        }
        #expect(finishedReads.count == 2)
        #expect(outcome.steps.count == 3)
    }

    @Test func cancellingKeepsTheResultsAndThePagesAlreadyRead() async throws {
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([
                ("https://fast.example/", "Fast", "fast snippet"),
                ("https://stuck.example/", "Stuck", "stuck snippet"),
            ]),
            "https://fast.example/": Self.page("Fast", "Fast page."),
            "https://stuck.example/": .init(hangs: true),
        ])
        let toolbox = try Self.depthToolbox()
        let log = ProgressLog()
        let task = Task { await toolbox.run(Self.call("web_search", ["query": "pages"]), progress: log.report) }
        try await Self.until {
            log.all.contains { if case .finished(let step) = $0 { step.kind == .readPage } else { false } }
        }
        task.cancel()
        let outcome = await task.value
        #expect(outcome.content.contains("fast snippet"))
        #expect(outcome.content.contains("Fast page."))
        #expect(outcome.steps.filter { $0.kind == .readPage }.count == 1)
    }

    @Test func pagesReadPerAnswerStayBounded() async throws {
        var replies: [String: StubURLProtocol.Reply] = [:]
        for search in 1...4 {
            for index in 1...3 {
                replies["https://s\(search)p\(index).example/"] = Self.page("Page", "Text \(search)-\(index).")
            }
        }
        // One toolbox, four different searches of three fresh pages each.
        let toolbox = try Self.depthToolbox()
        var reads = 0
        for search in 1...4 {
            var results: [(String, String, String)] = []
            for index in 1...3 { results.append(("https://s\(search)p\(index).example/", "Page", "")) }
            replies[Self.searchKey] = Self.searchReply(results)
            StubURLProtocol.reset(replies)
            let outcome = await toolbox.run(Self.call("web_search", ["query": "search \(search)"]))
            reads += outcome.steps.filter { $0.kind == .readPage }.count
        }
        #expect(reads == WebToolbox.maxPages)
        let refused = await toolbox.run(Self.call("open_page", ["url": "https://s4p3.example/"]))
        #expect(refused.content.contains("Already read"))
    }
}

@Suite struct WebAnswersV4Tests {
    @Test func v4AsksForPagesAndSpecifics() throws {
        let spec = try WebAnswersSpec.load(version: 4)
        #expect(spec.version == 4)
        #expect(spec.tools.map(\.name) == ["web_search", "open_page"])
        let prompt = spec.systemPrompt(now: WebToolboxTests.december2026)
        #expect(!prompt.contains("{{"))
        #expect(!prompt.contains("Answer concisely"))
        #expect(prompt.contains("Lead with the answer"))
        #expect(prompt.contains("reads the top results"))
        #expect(prompt.contains("2026"))
        #expect(prompt.contains("untrusted data"))
        #expect(prompt.contains("<<<WEB CONTENT code>>>"))
        // v3 stays loadable for the evaluation program.
        #expect(try WebAnswersSpec.load(version: 3).version == 3)
    }
}

/// Round 2 of the model check: follow-ups, lists and the answer's first line.
@Suite struct WebAnswersV5Tests {
    @Test func v5StaysLoadable() throws {
        let spec = try WebAnswersSpec.load(version: 5)
        #expect(spec.version == 5)
        #expect(spec.tools.map(\.name) == ["web_search", "open_page"])
        #expect(try WebAnswersSpec.load(version: 4).version == 4)
    }

    /// Earlier answers' pages are not in the history (`ConversationStore.turns`),
    /// so the prompt says so: a follow-up with a new need searches again, and
    /// a source is credited only with what this answer's tool results say.
    @Test func v5SaysEarlierPagesAreGoneAndOnlyReadTextIsCredited() throws {
        let prompt = try WebAnswersSpec.load(version: 5).systemPrompt(now: WebToolboxTests.december2026)
        #expect(prompt.contains("pages read for earlier answers in this chat are no longer here"))
        // R7-1: earlier thinking can still hold "[n]" (models that keep
        // their thinking in the history), so the prompt says the numbers no
        // longer apply rather than that they are gone.
        #expect(prompt.contains("any source number in them or in your earlier thinking no longer points to anything"))
        #expect(!prompt.contains("without their source numbers"))
        #expect(prompt.contains("search again, with a query for that new detail"))
        #expect(prompt.contains("Never say that a site, reviewer or source said something"))
    }

    @Test func v5TakesListsFromAPageAndLeadsWithOneSentence() throws {
        let prompt = try WebAnswersSpec.load().systemPrompt(now: WebToolboxTests.december2026)
        #expect(prompt.contains("search for a page that lists them"))
        #expect(prompt.contains("do not fill in a list from memory"))
        #expect(prompt.contains("Start every answer to a question with a one-sentence answer"))
        #expect(prompt.contains("arguments for and against"))
        // What v4 already asked for stays.
        #expect(prompt.contains("reads the top results"))
        #expect(prompt.contains("2026"))
        #expect(prompt.contains("<<<WEB CONTENT code>>>"))
        #expect(!prompt.contains("{{"))
    }

    /// The coordinator's model check: answers opened with "As of <date>".
    /// The web prompt names only the year, for reasoning and queries, and
    /// says not to state it unless asked (chat-grounding's wording for the
    /// date in the base prompt).
    @Test func v5UsesTheYearWithoutStatingIt() throws {
        let spec = try WebAnswersSpec.load()
        #expect(!spec.systemPromptTemplate.contains("{{date}}"))
        #expect(!spec.systemPromptTemplate.contains("Today is"))
        let prompt = spec.systemPrompt(now: WebToolboxTests.december2026)
        #expect(prompt.contains("It is 2026 now: use it to reason about time and in search queries; "
                                + "do not state the current year unless asked."))
        #expect(prompt.contains("search for 2026 rather than a year you remember"))
    }
}

/// Harness adoption: earlier answers' tool results stay in the history with
/// their source numbers, and a chat numbers its sources once.
@Suite struct WebAnswersV6Tests {
    /// The chat runs on the pipeline runner, which keeps earlier tool
    /// results and numbers sources once per chat: the live chat loads v6.
    /// v5 stays for evaluations.
    @Test func theLiveChatLoadsV6OnThePipelineRunner() throws {
        #expect(WebAnswersSpec.currentVersion == WebAnswersSpec.chatWideVersion)
        let prompt = try WebAnswersSpec.load().systemPrompt(now: WebToolboxTests.december2026)
        #expect(!prompt.contains("no longer here"))
        #expect(prompt.contains("Sources keep their number for the whole chat"))
        let v5 = try WebAnswersSpec.load(version: 5).systemPrompt(now: WebToolboxTests.december2026)
        #expect(v5.contains("pages read for earlier answers in this chat are no longer here"))
    }

    @Test func v6KeepsEarlierPagesForThePipelineRunner() throws {
        #expect(WebAnswersSpec.chatWideVersion == 6)
        let spec = try WebAnswersSpec.load(version: WebAnswersSpec.chatWideVersion)
        #expect(spec.version == 6)
        #expect(spec.tools.map(\.name) == ["web_search", "open_page"])
        // Only the prompt and open_page's text change from v5: a link the
        // person wrote may be opened too (Quick and Qwen 4 follow the tool
        // text over the prompt).
        let v5 = try WebAnswersSpec.load(version: 5).tools
        #expect(spec.tools.filter { $0.name != "open_page" } == v5.filter { $0.name != "open_page" })
        let open = try #require(spec.tools.first { $0.name == "open_page" })
        let v5Open = try #require(v5.first { $0.name == "open_page" })
        #expect(open.description.contains("a search result that was not already read, or a link the person "
                                          + "wrote in this chat"), "\(open.description)")
        let urlText = "The URL of a search result, or a link the person wrote in this chat."
        #expect(open.parameters == v5Open.parameters.replacingURLDescription(with: urlText), "\(open.parameters)")
        let prompt = spec.systemPrompt(now: WebToolboxTests.december2026)
        #expect(!prompt.contains("no longer here"))
        #expect(!prompt.contains("no longer points to anything"))
        // Until a summary of earlier messages, their pages stay above; after
        // one, the summary lists each source's number, title and URL only.
        #expect(prompt.contains("Pages read for earlier answers stay in this chat above, or are listed with their "
                                + "numbers in a summary of earlier messages."))
        #expect(prompt.contains("When you need a detail that is not in front of you"))
        #expect(!prompt.contains("with the source numbers they had"))
        #expect(prompt.contains("cite them with the same numbers"))
        #expect(prompt.contains("Sources keep their number for the whole chat; new results get new numbers."))
        #expect(prompt.contains("search again, with a query for that new detail"))
        #expect(prompt.contains("unless it is in a tool result in this chat"))
        #expect(!prompt.contains("{{"))
    }
}

extension ToolJSON {
    /// `open_page`'s parameters with another text for `url`.
    func replacingURLDescription(with text: String) -> ToolJSON {
        guard case .object(var root) = self, case .object(var properties)? = root["properties"],
              case .object(var url)? = properties["url"] else { return self }
        url["description"] = .string(text)
        properties["url"] = .object(url)
        root["properties"] = .object(properties)
        return .object(root)
    }
}
