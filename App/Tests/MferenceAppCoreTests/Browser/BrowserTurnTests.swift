import AppKit
@testable import MferenceAppCore
import Testing
import WebKit

/// Stop, Take over and Hand back on a real page on this Mac, also in the
/// middle of something.
@MainActor
@Suite(.serialized) struct BrowserTurnTests {
    typealias Answer = BrowserReadingToolsTests.Answer
    static let pages = ["/page": "<h1>Before</h1><a href='/next'>Next</a>", "/next": "<p>Soup</p>", "/slow": "<p>Slow page</p>", "/catch": "<p>Caught</p>", "/bounce": "<p>Bounce</p><script>setTimeout(() => history.back(), 100)</script>",
                        "/file": "HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Length: 2\r\nConnection: close\r\n\r\nPK"]

    private func opened(delays: [String: Double] = ["/slow": 1.2], rule: BrowserAddressRule = BrowserNavigationGuardTests.here) async throws -> (Answer, BrowserErrand) {
        let answer = try await Answer(Self.pages, delays: delays, rule: rule)
        _ = await answer.open("/page")
        return (answer, try #require(answer.agent.errand))
    }

    /// The person's own press, as AppKit hands it to the page.
    private func press(_ errand: BrowserErrand) {
        let event = NSEvent.mouseEvent(with: .leftMouseDown, location: CGPoint(x: 500, y: 100), modifierFlags: [], timestamp: 0, windowNumber: 0, context: nil, eventNumber: 0, clickCount: 1, pressure: 1)!
        errand.webView.mouseDown(with: event)
    }

    /// Without waiting for its end.
    private func keepBusy(_ errand: BrowserErrand) {
        errand.webView.evaluateJavaScript("for (const end = Date.now() + 3000; Date.now() < end;);") { _, _ in }
    }

    /// What reading the page tells within a time. It may wait for the person.
    private func read(_ answer: Answer, for time: Duration) async -> String {
        let call = Task { await answer.session.run(toolCall("browser_read"), context: ToolRunContext(conversation: answer.chat)) }
        let end = Task { try? await Task.sleep(for: time); call.cancel() }
        defer { end.cancel() }
        return await call.value.content
    }

    // MARK: Take over

    @Test func nothingIsReadWhileThePersonHasThePage() async throws {
        let (answer, errand) = try await opened()
        var withdrawn: [UUID?] = []
        answer.agent.withdrawQuestion = { withdrawn.append($0) }
        #expect(!errand.webView.acceptsFirstResponder)
        errand.takeOver()
        #expect(errand.phase == .personHasPage && errand.webView.acceptsFirstResponder && withdrawn == [answer.chat])
        #expect(await answer.run("browser_scroll", ["direction": "down"]).content.contains("Call browser_read"), "told at once, before anyone is asked")
        let reading = Task { await answer.run("browser_read") }
        let card = Task { await answer.plugin.approvalPresentation(of: toolCall("browser_open", ["url": "https://shop.example/", "goal": "x"])) }
        var isShown = false
        Task { _ = await card.value; isShown = true }
        try await answer.asPage("document.querySelector('h1').textContent = 'Only the person saw this'")
        try await Task.sleep(for: .milliseconds(500))
        #expect(errand.phase == .personHasPage && !isShown, "no question about a page the person has")
        try await answer.asPage("document.querySelector('h1').textContent = 'Handed back'")
        errand.handBack()
        let outcome = await reading.value
        #expect(outcome.content.contains("Handed back") && !outcome.content.contains("Only the person saw this"))
        #expect(await card.value.preview?.contains("shop.example") == true)
        #expect(errand.phase == .working && !errand.webView.acceptsFirstResponder)
    }

    /// Taken over while the page is on its way: it still comes, and is the person's. The call tells only the page as it was handed back.
    @Test func takeOverDuringLoadingGivesThePersonThePage() async throws {
        let (answer, errand) = try await opened()
        var isBack = false
        let call = Task { let outcome = await answer.open("/slow"); isBack = true; return outcome }
        #expect(await eventually { answer.site.paths.contains("/slow") })
        errand.takeOver()
        #expect(await eventually { errand.guardian.page?.path == "/slow" })
        try await Task.sleep(for: .milliseconds(1_000))
        #expect(!isBack, "it waits for Hand back")
        try await answer.asPage("document.querySelector('p').textContent = 'Only the person saw this'")
        try await Task.sleep(for: .milliseconds(300))
        try await answer.asPage("document.querySelector('p').textContent = 'Handed back'")
        errand.handBack()
        let content = await call.value.content
        #expect(content.contains("Handed back") && content.contains("the person had the page") && !content.contains("Only the person saw this"), "\(content)")
    }

    /// Taken over before the address was even looked up: nothing opens over the person's page.
    @Test func takeOverDuringALookUpOpensNothing() async throws {
        let (answer, errand) = try await opened(rule: BrowserNavigationGuardTests.rule { if $0 == "localhost" { try? await Task.sleep(for: .milliseconds(600)) } })
        let call = Task { await answer.open("/next", host: "localhost") }
        #expect(await eventually { errand.steps.last?.state == .now })
        errand.takeOver()
        try await Task.sleep(for: .milliseconds(900))
        #expect(errand.guardian.page?.path == "/page" && answer.site.paths == ["/page"])
        errand.handBack()
        let outcome = await call.value
        #expect(outcome.content.contains("The address was not opened.") && outcome.content.contains("Before") && outcome.steps.map(\.kind) == [.failed])
    }

    /// The page the person hands back may be read, wherever it is. One they went to without handing it back may not.
    @Test(arguments: [true, false]) func aSiteThePersonWentToIsReadOnlyWhenHandedBack(_ isHandedBack: Bool) async throws {
        let (answer, errand) = try await opened()
        errand.takeOver()
        try await answer.asPage("location.href = `http://localhost:${location.port}/next`")
        #expect(await eventually { errand.guardian.page?.host() == "localhost" && !errand.webView.isLoading })
        if isHandedBack { errand.handBack() } else { answer.agent.answerEnded(answer.chat) }
        #expect(await read(answer, for: .milliseconds(1_500)).contains("Soup") == isHandedBack)
        // That was no permission to read it again later.
        errand.handBack()
        answer.agent.answerEnded(answer.chat)
        #expect(!(await answer.run("browser_read").content.contains("Soup")))
    }

    /// The person's own move ends after Hand back: it leads Mference nowhere new.
    @Test func aPageThatComesAfterHandBackIsNotRead() async throws {
        let (answer, errand) = try await opened(delays: ["/next": 0.8])
        errand.takeOver()
        try await answer.asPage("location.href = `http://localhost:${location.port}/next`")
        #expect(await eventually { answer.site.paths.contains("/next") })
        errand.handBack()
        let content = await answer.run("browser_read").content
        #expect(!content.contains("Soup"), "\(content)")
        #expect(await eventually { errand.guardian.page?.host() == "localhost" })
        #expect(!(await answer.run("browser_read").content.contains("Soup")))
    }

    @Test func openingAnotherPageDoesNotThrowAwayWhatThePersonDid() async throws {
        let (answer, errand) = try await opened()
        press(errand)
        #expect(await answer.open("/next").content.contains("Soup"), "a press while Mference has the page is not theirs")
        _ = await answer.open("/page")
        errand.takeOver()
        press(errand)
        errand.handBack()
        let outcome = await answer.open("/next")
        #expect(outcome.steps.map(\.kind) == [.failed] && outcome.content.contains("was not done") && errand.guardian.page?.path == "/page")
        #expect(await answer.open("/next").content.contains("Soup"), "it has read the page since")
    }

    // MARK: Stop

    /// Stop while the page is on its way: the call ends at once, nothing comes any more, and this answer opens nothing else.
    @Test func stopDuringLoadingEndsAtOnceAndStartsNothingNew() async throws {
        let (answer, errand) = try await opened()
        var stopped: [UUID?] = []
        answer.agent.stopAnswer = { stopped.append($0) }
        let call = Task { await answer.open("/slow") }
        #expect(await eventually { answer.site.paths.contains("/slow") })
        let start = ContinuousClock.now
        errand.stop()
        #expect(await call.value.content == "The person stopped the browser. Do not open it again unless they ask.")
        #expect(ContinuousClock.now - start < .seconds(1), "the page takes longer")
        #expect(stopped == [answer.chat] && errand.phase == .stopped && errand.steps.last?.text == "You stopped this")
        try await Task.sleep(for: .milliseconds(1_500))
        #expect(errand.guardian.page?.path == "/page")
        #expect(await answer.open("/next").content.contains("stopped the browser"), "not in this answer")
        #expect(answer.agent.errand === errand && answer.site.paths == ["/page", "/slow"])
        errand.stop()
        #expect(stopped.count == 1)
        // The next answer may, when the person asks again.
        let next = try #require(answer.plugin.makeSession(ToolSessionContext(conversation: answer.chat, chips: [.web])))
        #expect(await answer.run("browser_open", ["url": answer.site.address("/next"), "goal": "x"], in: next).content.contains("Soup"))
    }

    /// A name that takes long to look up, and a page whose script never ends, hold nobody up.
    @Test(arguments: ["look-up", "busy page"]) func stopWaitsForNothing(_ what: String) async throws {
        let (answer, errand) = try await opened(rule: BrowserNavigationGuardTests.rule { if $0 == "localhost" { try? await Task.sleep(for: .seconds(3)) } })
        if what == "busy page" { keepBusy(errand) }
        let call = Task { what == "look-up" ? await answer.open("/next", host: "localhost") : await answer.run("browser_scroll", ["direction": "down"]) }
        #expect(await eventually { errand.steps.last?.state == .now })
        let start = ContinuousClock.now
        errand.stop()
        #expect(await call.value.content.contains("stopped the browser"))
        #expect(ContinuousClock.now - start < .seconds(1))
        #expect(answer.site.paths == ["/page"])
    }

    @Test func stopDuringThePersonsTurnEndsTheWaitingCall() async throws {
        let (answer, errand) = try await opened()
        errand.takeOver()
        let call = Task { await answer.run("browser_read") }
        try await Task.sleep(for: .milliseconds(200))
        errand.stop()
        #expect(await call.value.content.contains("stopped the browser"))
    }

    // MARK: The answer's end, and other chats

    /// Taken over, and then the answer ends: the page is still theirs, also for the next answer, until they hand it back.
    @Test func thePageStaysThePersonsWhenTheAnswerEnds() async throws {
        let (answer, errand) = try await opened()
        errand.takeOver()
        answer.agent.answerEnded(answer.chat)
        #expect(errand.phase == .personHasPage, "the window still offers Hand back")
        try await answer.asPage("document.querySelector('h1').textContent = 'Signed in as Dana'")
        #expect(await answer.run("browser_read").content.hasPrefix("refused:"))
        #expect(!(await read(answer, for: .milliseconds(800)).contains("Dana")))
        answer.agent.answerEnded(answer.chat)
        errand.handBack()
        #expect(errand.phase == .finished, "nobody waits for it")
        #expect(!(await read(answer, for: .milliseconds(800)).contains("Dana")))
        // An answer that asks for the page again gets it from the site.
        #expect(await answer.open("/page").content.contains("Before") && errand.phase == .working)
    }

    /// "It is yours until you close the window", says the window after an answer.
    @Test func whatThePersonDoesAfterAnAnswerIsNotRead() async throws {
        let (answer, errand) = try await opened()
        answer.agent.answerEnded(answer.chat)
        #expect(errand.phase == .finished && errand.phase.isPersonsPage)
        // AppKit reports the press immediately. Let WebKit process that same
        // press in the page round trip before the next answer starts.
        press(errand)
        try await answer.asPage("document.querySelector('h1').textContent = 'Signed in as Dana'; document.cookie = 'person=dana'")
        for (tool, arguments) in [("browser_read", [:]), ("browser_scroll", ["direction": "down"]), ("browser_back", [:])] {
            #expect(await answer.run(tool, arguments).content == "refused: \(BrowserTools.nothingOpen)")
            #expect(await answer.session.run(toolCall(tool, arguments), context: ToolRunContext(conversation: answer.chat)).content == BrowserTools.nothingOpen)
        }
        let first = await answer.open("/next")
        #expect(first.content.contains("nothing was opened over it") && !first.content.contains("Dana") && errand.guardian.page?.path == "/page")
        let next = await answer.open("/next")
        #expect(next.content.contains("Soup"), "\(next.content)")
        // The same browser: what the person signed in to is still there.
        #expect(try await errand.webView.evaluateJavaScript("document.cookie") as? String == "person=dana")
    }

    /// The next answer's address does not open, or is the same page: what the person left there is not told instead.
    @Test(arguments: ["/file", "closed", "/page#top", "/page"]) func aPageThePersonLeftIsNotToldInPlaceOfAnother(_ path: String) async throws {
        let (answer, errand) = try await opened()
        answer.agent.answerEnded(answer.chat)
        try await answer.asPage("document.querySelector('h1').textContent = 'Signed in as Dana'")
        let outcome = await answer.go(to: path == "closed" ? "http://127.0.0.1:1/" : answer.site.address(path))
        #expect(!outcome.content.contains("Dana"), "\(outcome.content)")
        // Gone with the empty page a failure can leave behind, the page is not read either.
        let isGone = path == "closed" && outcome.content.contains("The page did not open.\nNo page is open.")
        #expect(isGone || outcome.content.contains(path.hasPrefix("/page") ? "Before" : "What the person left on the page was not read."), "\(outcome.content)")
        for call in [toolCall("browser_read"), toolCall("browser_back")] {
            #expect(!(await answer.session.run(call, context: ToolRunContext(conversation: answer.chat)).content.contains("Dana")), "\(call.name)")
        }
        // Nor from the next page that does open.
        #expect(await answer.open("/next").content.contains("Soup"))
        #expect(!(await answer.run("browser_back").content.contains("Dana")))
        #expect(errand.phase == .working)
    }

    /// Back leads to pages Mference opened, never to one from the person's turn.
    @Test(arguments: [true, false]) func backLeadsToNoPageOfThePersons(_ isHandedBack: Bool) async throws {
        // "/slow" is only another page here.
        let (answer, errand) = try await opened(delays: [:])
        if isHandedBack { errand.takeOver() } else { answer.agent.answerEnded(answer.chat) }
        try await answer.asPage("document.querySelector('h1').textContent = 'Signed in as Dana'")
        if isHandedBack {
            try await answer.asPage("location.href = '/slow'")
            #expect(await eventually { errand.guardian.page?.path == "/slow" })
            errand.handBack()
            #expect(await answer.run("browser_read").content.contains("Slow page"))
        } else {
            #expect(await answer.open("/slow").content.contains("Slow page"))
        }
        #expect(await answer.run("browser_back").content == "There is no page before this one.")
        #expect(await answer.open("/next").content.contains("Soup"))
        #expect(await answer.run("browser_back").content.contains("Slow page"))
        #expect(await answer.run("browser_back").content == "There is no page before this one.")
    }

    /// Nor does a page lead there by itself: the one that was left, while the next is on its way, or the next one.
    @Test(arguments: ["history.pushState({}, '', '/page?' + Math.random())", "history.back()", ""]) func noPageMovesInTheHistoryByItself(_ script: String) async throws {
        let (answer, errand) = try await opened()
        _ = await answer.open("/next")
        answer.agent.answerEnded(answer.chat)
        try await answer.asPage("document.body.innerHTML = '<p>Signed in as Dana</p>'")
        // Only once the next answer has the page: until then the person's page may do as it likes.
        if !script.isEmpty { try await answer.asPage("setTimeout(() => setInterval(() => { \(script) }, 100), 300)") }
        let call = Task { await answer.open(script.isEmpty ? "/bounce" : "/slow") }
        let content = await call.value.content
        #expect(!content.contains("Dana"), "\(content)")
        try await Task.sleep(for: .milliseconds(300))
        for tool in ["browser_back", "browser_read"] {
            let content = await answer.session.run(toolCall(tool), context: ToolRunContext(conversation: answer.chat)).content
            #expect(!content.contains("Dana"), "\(tool): \(content)")
        }
        // One that keeps going back can only keep the next address from opening.
        guard script != "history.back()" else { return #expect(content.contains("What the person left on the page was not read.")) }
        #expect(content.contains(script.isEmpty ? "Bounce" : "Slow page") && errand.guardian.page?.path == (script.isEmpty ? "/bounce" : "/slow"))
    }

    /// A page that catches browser_back and goes further back by itself.
    @Test func aPageDoesNotUseBrowserBackToReachThePersons() async throws {
        let (answer, errand) = try await opened()
        answer.agent.answerEnded(answer.chat)
        try await answer.asPage("document.querySelector('h1').textContent = 'Signed in as Dana'")
        #expect(await answer.open("/catch").content.contains("Caught"))
        try await answer.asPage("history.pushState({}, '', '/catch?2'); addEventListener('popstate', () => history.go(-1))")
        for tool in ["browser_back", "browser_read", "browser_back"] {
            let content = await answer.session.run(toolCall(tool), context: ToolRunContext(conversation: answer.chat)).content
            #expect(!content.contains("Dana"), "\(tool): \(content)")
        }
        #expect(await answer.open("/next").content.contains("Soup") && errand.phase == .working)
    }

    /// The next answer waits with its question, not yet with its call: Hand back still gives it the page.
    @Test func handBackReachesAnAnswerThatWaitsToAsk() async throws {
        let (answer, errand) = try await opened()
        errand.takeOver()
        answer.agent.answerEnded(answer.chat)
        let card = Task { await answer.plugin.approvalPresentation(of: toolCall("browser_open", ["url": "https://shop.example/", "goal": "x"])) }
        try await Task.sleep(for: .milliseconds(300))
        errand.handBack()
        #expect(await card.value.preview?.contains("shop.example") == true && errand.phase == .working)
        #expect(await answer.session.run(toolCall("browser_read"), context: ToolRunContext(conversation: answer.chat)).content.contains("Before"))
    }

    @Test func aWaitingCallDoesNotTakeThePageBackAfterTheAnswer() async throws {
        let (answer, errand) = try await opened()
        errand.takeOver()
        let call = Task { await answer.run("browser_read") }
        try await Task.sleep(for: .milliseconds(200))
        answer.agent.answerEnded(answer.chat)
        call.cancel()
        _ = await call.value
        #expect(errand.phase == .personHasPage)
    }

    /// The chat's own Stop cancels a call in the middle. The page is still there afterwards.
    @Test(arguments: [20, 200, 700]) func aCancelledCallLeavesThePageUsable(_ milliseconds: Int) async throws {
        let (answer, errand) = try await opened()
        let call = Task { await answer.open("/next") }
        try await Task.sleep(for: .milliseconds(milliseconds))
        call.cancel()
        _ = await call.value
        answer.agent.answerEnded(answer.chat)
        #expect(await answer.open("/page").content.contains("Before"))
        #expect(errand.phase == .working)
    }

    @Test func oneChatCannotTakeTheBrowserFromAnother() async throws {
        let (answer, errand) = try await opened()
        let url = URL(string: answer.site.address("/next"))!, other = UUID()
        func open() async -> String { await answer.agent.run(.open(url, goal: "x"), scope: nil, chat: other, answer: UUID()) { _ in }.content }
        #expect(await open().contains("Another chat is using the browser") && answer.agent.errand === errand)
        errand.finish()
        #expect(await open().contains("Soup") && answer.agent.errand?.chat == other)
        #expect(answer.agent.pages.page(of: answer.chat) == BrowserPage())
    }

    /// The chat was deleted, or made private, before the browser was there. The
    /// store is asked for in the middle of the opening, so that is when it ends.
    @Test func aChatThatEndsWhileTheBrowserOpensGetsNone() async throws {
        @MainActor final class Holder { weak var agent: BrowserAgent? }
        let site = try await LoopbackSite(Self.pages), folder = FileManager.default.temporaryDirectory.appending(path: "browser-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let ended = UUID(), holder = Holder()
        let agent = BrowserAgent(rule: BrowserNavigationGuardTests.here, rules: folder) {
            holder.agent?.chatEnded(ended)
            return .nonPersistent()
        }
        holder.agent = agent
        let refused = await agent.run(.open(URL(string: site.address("/page"))!, goal: "x"), scope: nil, chat: ended, answer: UUID()) { _ in }
        #expect(refused.content == "The browser was not opened." && agent.errand == nil && site.all.isEmpty)
    }

    /// Nothing holds on to a closed page.
    @Test func nothingOfTheBrowserOutlivesItsChat() async throws {
        weak var view: WKWebView?
        let answer: Answer
        do {
            let (one, errand) = try await opened()
            (answer, view) = (one, errand.webView)
            #expect(view != nil)
        }
        answer.agent.chatEnded(answer.chat)
        #expect(await eventually { view == nil })
    }

    @Test func aQuestionShowsAsWaiting() async throws {
        let (answer, errand) = try await opened()
        for _ in 0..<2 { answer.agent.isAsking(true, in: answer.chat) }
        #expect(errand.phase == .asking && errand.steps.map(\.state) == [.done, .waiting])
        answer.agent.isAsking(false, in: answer.chat)
        #expect(errand.phase == .working && errand.steps.count == 1)
    }
}
