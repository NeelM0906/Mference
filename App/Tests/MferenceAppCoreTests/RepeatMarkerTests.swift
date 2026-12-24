import Foundation
import Testing
@testable import MferenceAppCore

// Keep the existing serialized suite because the fake transport is shared.
extension WebToolboxTests {
    @Test @MainActor func repeatedPageKeepsTheChatMarkerWithoutAnotherRead() async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await AnswerEvidence.$scopedCorrection.withValue(true) {
                let west = "https://willow.example/west"
                let east = "https://indigo.example/east"
                let words = [west: "West lamps glow gold.", east: "East lamps glow blue."]
                StubURLProtocol.reset([
                    Self.searchKey: Self.searchReply([(west, "West", ""), (east, "East", "")]),
                    west: Self.page("West", words[west]!),
                    east: Self.page("East", words[east]!)
                ])
                let web = try Self.depthToolbox()
                let plugin = ToolboxPlugin.web(spec: try WebAnswersSpec.load()) { _ in web }
                let prior = ChatCitation(number: 1, url: URL(string: "https://stencil.example/old")!,
                                         title: "Old lamps", isRead: true)
                let answer = try ToolPipelineTests().answer([plugin], chips: [.web], sources: [prior])
                let pipe = ToolPipeline()
                let read = await pipe.run(Self.call("web_search", ["query": "lamp colors"]), in: answer)
                try #require(read.outcome.webReads.count == 2)
                let sources = read.outcome.citations.sorted { $0.number < $1.number }
                try #require(sources.map(\.number) == [2, 3])
                let before = StubURLProtocol.requests.count
                for source in sources.reversed() {
                    let url = source.url.absoluteString
                    let again = await pipe.run(Self.call("open_page", ["url": url]), in: answer)
                    #expect(again.outcome.content.contains("already read"))
                    #expect(again.outcome.steps.isEmpty && again.outcome.webReads.isEmpty)
                    #expect(again.outcome.citations.map(\.url) == [source.url])
                    #expect(again.outcome.citations.allSatisfy { !$0.isRead && $0.snippet == nil })
                    let marker = try #require(again.outcome.content.firstMatch(of: #/\[([0-9]+)\]/#)?.output.1)
                    #expect(String(marker) == String(source.number))
                    // Echo only the repeat marker, as a model following that tool result could do.
                    var evidence = AnswerEvidence()
                    evidence.observe(read)
                    evidence.observe(again)
                    let quote = try #require(words[url])
                    let claim = source.number == 3 ? "“\(quote)” [\(marker)]" : "The lamps are currently lit [\(marker)]."
                    #expect(evidence.clarification(for: claim, earlier: [prior]) == nil)
                }
                #expect(StubURLProtocol.requests.count == before)
                // A second typed revision is different from a cached reference.
                // The built-in cache normally prevents this shape.
                var revision = read
                for i in revision.outcome.webReads.indices {
                    revision.outcome.webReads[i].text = "All lamps glow green."
                }
                for sequence in [[read, revision], [revision, read]] {
                    var check = AnswerEvidence()
                    for item in sequence { check.observe(item) }
                    #expect(check.clarification(for: "“The lamps glow pink.” [3]", earlier: [prior]) == nil)
                }
            }
        }
    }
}
