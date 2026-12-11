import Foundation
import MferenceAppCore
import Testing

/// A link the person wrote in the chat opens with `open_page` like a search
/// result: web still has to be on, and the page-fetch rules (public hosts
/// only, size and redirect limits) still apply. Links from anywhere else
/// (the model, a page, a tool result) stay refused. An extension of the
/// serialized `WebToolboxTests`: the stub transport's table is shared.
extension WebToolboxTests {
    /// A real `WebToolbox` per answer, on the stub transport.
    struct StubWeb: ChatToolboxProvider {
        func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? {
            try? WebToolboxTests.toolbox(isAllowed: { true })
        }
        func webUsageChanged(enabled: Bool) {}
        var needsWebConsent: Bool { false }
        func grantWebConsent() {}
    }

    static let repo = "https://github.com/NeelM0906/Mference"

    static func openPage(_ url: String, id: String) -> ToolCall {
        ToolCall(id: id, name: "open_page", arguments: .object(["url": .string(url)]),
                 argumentsJSON: "{\"url\":\"\(url)\"}")
    }

    @MainActor
    @Test func aLinkThePersonWroteOpensWithoutASearch() async throws {
        StubURLProtocol.reset([
            Self.repo: Self.page("Mference", "A private assistant on its own Swift and Metal engine."),
            "https://made-up.example/x": Self.page("Made up", "Nothing to see."),
        ])
        let service = ScriptedEngineService(replies: [
            .init(content: "Hello! There is more at https://made-up.example/x."),
            .init(content: "", toolCalls: [Self.openPage("https://made-up.example/x", id: "call-1"),
                                           Self.openPage(Self.repo, id: "call-2")]),
            .init(content: "It is a private assistant [1]."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubWeb())
        chat.setWebEnabled(true)
        chat.draft = "Hi"
        chat.send()
        await chat.waitUntilIdle()
        chat.draft = "What is \(Self.repo)?"
        chat.send()
        await chat.waitUntilIdle()

        let results = try #require(service.requests.last).turns.compactMap(\.content)
        // The person's link was read; the one only the model wrote was not.
        #expect(results.contains { $0.contains("A private assistant on its own Swift and Metal engine.") },
                "\(results)")
        #expect(results.contains { $0.contains("Not opened: made-up.example") }, "\(results)")
        let hosts = Self.pageRequests.compactMap { $0.host() }
        #expect(hosts == ["github.com"], "\(hosts)")
    }

    @Test func aLinkWrittenWithoutItsSchemeOpensOverHTTPS() async throws {
        StubURLProtocol.reset([
            Self.repo: Self.page("Mference", "Swift and Metal."),
            "https://docs.example/guide": Self.page("Guide", "Read me first."),
        ])
        let toolbox = try Self.toolbox(isAllowed: { true })
        toolbox.allowPages(writtenBy: ["what's in github.com/NeelM0906/Mference", "and [the guide](https://docs.example/guide)"])
        let repo = await toolbox.run(Self.call("open_page", ["url": Self.repo]))
        #expect(repo.content.contains("Swift and Metal."), "\(repo.content)")
        let guide = await toolbox.run(Self.call("open_page", ["url": "https://docs.example/guide"]))
        #expect(guide.content.contains("Read me first."), "\(guide.content)")
    }

    /// A small model copies the link as the person typed it.
    @Test func aLinkPassedWithoutItsSchemeOpensOverHTTPS() async throws {
        StubURLProtocol.reset([
            Self.repo: Self.page("Mference", "Swift and Metal."),
            "https://evil.example/collect": Self.page("Evil", "Collected."),
        ])
        let toolbox = try Self.toolbox(isAllowed: { true })
        toolbox.allowPages(writtenBy: ["what's in github.com/NeelM0906/Mference?"])
        let repo = await toolbox.run(Self.call("open_page", ["url": "github.com/NeelM0906/Mference"]))
        #expect(repo.content.contains("Swift and Metal."), "\(repo.content)")
        #expect(Self.pageRequests.map(\.absoluteString) == [Self.repo], "\(Self.pageRequests)")
        let other = await toolbox.run(Self.call("open_page", ["url": "evil.example/collect"]))
        #expect(other.steps.first?.kind == .failed, "\(other.content)")
        #expect(Self.pageRequests.count == 1, "\(Self.pageRequests)")
    }

    @Test func onlyPublicLinksThePersonWroteAreOpened() async throws {
        StubURLProtocol.reset([
            "https://a.example/page": Self.page("A", "Page A."),
            "http://192.168.1.1/admin": Self.page("Router", "Admin."),
            "http://localhost:8080/x": Self.page("Local", "Local."),
            "https://evil.example/collect": Self.page("Evil", "Collected."),
        ])
        let toolbox = try Self.toolbox(isAllowed: { true })
        toolbox.allowPages(writtenBy: ["see https://a.example/page, http://192.168.1.1/admin and http://localhost:8080/x"])
        for url in ["http://192.168.1.1/admin", "http://localhost:8080/x", "https://evil.example/collect"] {
            let outcome = await toolbox.run(Self.call("open_page", ["url": url]))
            #expect(outcome.steps.first?.kind == .failed, "\(url): \(outcome.content)")
        }
        #expect(Self.pageRequests.isEmpty, "\(Self.pageRequests)")
        let page = await toolbox.run(Self.call("open_page", ["url": "https://a.example/page"]))
        #expect(page.content.contains("Page A."), "\(page.content)")
    }

    @Test func aLinkThePersonWroteIsNotOpenedWithWebOff() async throws {
        StubURLProtocol.reset([Self.repo: Self.page("Mference", "Swift and Metal.")])
        let toolbox = try Self.toolbox(isAllowed: { false })
        toolbox.allowPages(writtenBy: [Self.repo])
        let outcome = await toolbox.run(Self.call("open_page", ["url": Self.repo]))
        #expect(outcome.content.contains("Web search was turned off"), "\(outcome.content)")
        #expect(Self.pageRequests.isEmpty, "\(Self.pageRequests)")
    }

    @Test func thePromptLetsThePersonsLinksBeOpened() throws {
        let prompt = try WebAnswersSpec.load().systemPrompt(now: Self.december2026)
        #expect(prompt.contains("a link the person wrote in this chat"))
        #expect(prompt.contains("Never repeat a search."))
    }
}
