@testable import MferenceAppCore
import Synchronization
import Testing
import WebKit

/// Stop, Take over and Hand back on a real page on this Mac.
@MainActor
@Suite(.serialized) struct BrowserActionTurnTests {
    typealias Answer = BrowserPluginTests.Answer

    private func opened(_ pages: [String: String]? = nil) async throws -> (Answer, BrowserErrand) {
        let answer = if let pages { try await Answer(pages) } else { try await Answer() }
        _ = await answer.open()
        return (answer, try #require(answer.agent.errand))
    }

    private func asPage(_ errand: BrowserErrand, _ script: String) async throws {
        _ = try await errand.webView.callAsyncJavaScript(script, arguments: [:], in: nil, contentWorld: .page)
    }

    // MARK: Take over

    /// A call that was under way waits, is not carried out, and tells only the
    /// page as it was handed back.
    @Test func aCallWaitsWhileThePersonHasThePage() async throws {
        let (answer, errand) = try await opened()
        let number = try answer.number("Name")
        #expect(!errand.webView.acceptsFirstResponder)
        errand.takeOver()
        #expect(errand.phase == .personHasPage && errand.marks.isEmpty && errand.webView.acceptsFirstResponder)
        // Any other is told at once to read first, before anyone is asked about it.
        #expect(await answer.run("browser_type", ["number": number, "text": .string("x")]).content.contains("Call browser_read"))
        let typing = Answer.call("browser_type", ["number": number, "text": .string("Mference was here")])
        let call = Task { await answer.session.run(typing, context: ToolRunContext(conversation: answer.chat)) }
        try await asPage(errand, "document.querySelector('h1').textContent = 'Only the person saw this'")
        try await Task.sleep(for: .milliseconds(500))
        #expect(errand.phase == .personHasPage)
        try await asPage(errand, "document.querySelector('h1').textContent = 'Handed back'; document.querySelector('[name=name]').value = 'Typed by the person'")
        errand.handBack()
        let outcome = await call.value
        #expect(outcome.content.contains("this was not done: Fill in a field") && outcome.content.contains("Handed back"))
        #expect(outcome.steps.map(\.kind) == [.failed], "the chat must not say it was done")
        #expect(!outcome.content.contains("Only the person saw this") && !outcome.content.contains("Typed by the person") && !outcome.content.contains("Mference was here"))
        #expect(errand.phase == .working && !errand.webView.acceptsFirstResponder)
        #expect(answer.agent.pages.page(of: answer.chat).isOutOfDate == false)
    }

    /// A question that waits goes away; one that would come up waits instead.
    @Test func thereIsNoQuestionAboutAPageThePersonHas() async throws {
        let (answer, errand) = try await opened()
        var withdrawn: [UUID?] = []
        answer.agent.withdrawQuestion = { withdrawn.append($0) }
        errand.takeOver()
        #expect(withdrawn == [answer.chat])
        let card = Task { await answer.plugin.approvalPresentation(of: Answer.call("browser_open", ["url": .string("https://shop.example/"), "goal": .string("x")])) }
        var isShown = false
        Task { _ = await card.value; isShown = true }
        try await Task.sleep(for: .milliseconds(400))
        #expect(!isShown)
        errand.handBack()
        #expect(await card.value.preview?.contains("shop.example") == true)
    }

    /// Taken over in the middle of a call: what the page shows then is not told.
    @Test func aCallUnderWayTellsNothingOfThePersonsTurn() async throws {
        let (answer, errand) = try await opened()
        let typing: [String: ToolJSON] = ["number": try answer.number("Name"), "text": .string("Alex")]
        let call = Task { await answer.run("browser_type", typing) }
        #expect(await eventually { errand.steps.last?.state == .now })
        errand.takeOver()
        try await asPage(errand, "document.querySelector('h1').textContent = 'Only the person saw this'")
        try await Task.sleep(for: .milliseconds(900))
        try await asPage(errand, "document.querySelector('h1').textContent = 'Handed back'")
        errand.handBack()
        let content = await call.value.content
        #expect(content.contains("Handed back") && !content.contains("Only the person saw this"))
    }

    /// The person's own sends pass; what Mference's press left waiting does not.
    @Test func thePersonsOwnSendsAreNotHeld() async throws {
        let (answer, errand) = try await opened()
        _ = await answer.run("browser_click", ["number": try answer.number("Search")])
        #expect(answer.agent.pages.page(of: answer.chat).held.count == 1)
        errand.takeOver()
        #expect(answer.agent.pages.page(of: answer.chat).held.isEmpty)
        try await Task.sleep(for: .milliseconds(200))
        #expect(answer.site.sent.isEmpty, "refused, not let go")
        try await BrowserPromiseTests.press(errand, at: CGPoint(x: 600, y: 500))
        try await asPage(errand, "fetch('/sent-by-person', {method: 'POST', body: 'a=1'}); return 1")
        #expect(await eventually { answer.site.sent.map(\.path) == ["/sent-by-person"] })
        errand.handBack()
        try await asPage(errand, "fetch('/sent-after', {method: 'POST', body: 'a=1'}); return 1")
        try await Task.sleep(for: .milliseconds(300))
        #expect(answer.site.sent.map(\.path) == ["/sent-by-person"], "held again")
    }

    // MARK: Stop

    @Test func stopEndsTheErrandAndStartsNothingNew() async throws {
        let (answer, errand) = try await opened()
        var stopped: [UUID?] = []
        answer.agent.stopAnswer = { stopped.append($0) }
        _ = await answer.run("browser_click", ["number": try answer.number("Search")])
        let typing: [String: ToolJSON] = ["number": try answer.number("Name"), "text": .string("Alex")]
        let call = Task { await answer.run("browser_type", typing) }
        #expect(await eventually { errand.steps.last?.state == .now })
        errand.stop()
        #expect(await call.value.content == "The person stopped the browser. Do not open it again unless they ask.")
        #expect(stopped == [answer.chat] && errand.phase == .stopped)
        let requests = answer.site.all.count
        #expect(await answer.open("/menu").content.contains("stopped the browser"), "not in this answer")
        #expect(answer.agent.errand === errand && answer.site.all.count == requests && answer.site.sent.isEmpty)
        errand.stop()
        #expect(stopped.count == 1)
    }

    /// Mference ending the browser itself is not the person's Stop: the
    /// answer that opens the next page goes on.
    @Test func anotherChatsEndDoesNotStopTheRunningAnswer() async throws {
        let (answer, _) = try await opened()
        var stopped = 0
        answer.agent.stopAnswer = { _ in stopped += 1 }
        answer.agent.chatEnded(answer.chat)
        #expect(stopped == 0 && answer.agent.window == nil)
    }

    /// A page that saves by itself holds what Mference typed. Stop and the
    /// end of an answer do not let it go; the person's own press does.
    @Test func whatThePageDoesByItselfStaysHeldUntilThePersonTouchesIt() async throws {
        for isStop in [true, false] {
            let (answer, errand) = try await opened()
            _ = await answer.run("browser_type", ["number": try answer.number("Name"), "text": .string("Alex Rivera")])
            isStop ? errand.stop() : errand.finish()
            try await asPage(errand, "fetch('/sent-by-itself', {method: 'POST', body: document.querySelector('[name=name]').value}); return 1")
            try await Task.sleep(for: .milliseconds(300))
            #expect(answer.site.sent.isEmpty)

            try await BrowserPromiseTests.press(errand, at: CGPoint(x: 600, y: 500))
            try await asPage(errand, "fetch('/sent-by-person', {method: 'POST', body: 'a=1'}); return 1")
            #expect(await eventually { answer.site.sent.map(\.path) == ["/sent-by-person"] }, "\(answer.site.sent)")
        }
    }

    /// A press made by a script is not the person's.
    @Test func aPageCannotPretendToBeThePerson() async throws {
        let (answer, errand) = try await opened()
        errand.finish()
        try await asPage(errand, "document.body.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true})); document.querySelector('a').click(); "
            + "const label = document.createElement('label'), box = document.createElement('input'); box.type = 'checkbox'; label.append(box); document.body.append(label); label.click(); return 1")
        try await Task.sleep(for: .milliseconds(300))
        try await asPage(errand, "fetch('/sent-by-itself', {method: 'POST', body: 'x'}); return 1")
        try await Task.sleep(for: .milliseconds(300))
        #expect(answer.site.sent.isEmpty)
    }

    /// The record names a page that a press led to, and no jump within one.
    @Test func aPressThatLeadsToANewPageIsTold() async throws {
        let (answer, errand) = try await opened(["/book": "<a href='#top'>Top</a><a href='/menu'>Menu</a>", "/menu": "<p>Soup</p>"])
        let told = Mutex<[String]>([])
        for name in ["Top", "Menu"] {
            guard case .integer(let number) = try answer.number(name) else { return }
            _ = await errand.run(.click(Int(number)), scope: nil, progress: { _ in }) { url in told.withLock { $0.append(url.path) } }
        }
        #expect(told.withLock { $0 } == ["/menu"])
    }

    // MARK: What the window shows

    /// The person may scroll while Mference has the page.
    @Test func theNumbersFollowTheirControls() async throws {
        let (_, errand) = try await opened(["/book": "<button style='position:absolute;top:300px'>Far</button><div style='height:4000px'></div>"])
        #expect(errand.marks.map(\.corner.y) == [300])
        try await asPage(errand, "scrollTo(0, 120)")
        #expect(await eventually { errand.marks.map(\.corner.y) == [180] }, "\(errand.marks)")
        try await asPage(errand, "scrollTo(0, 2000)")
        // Longer than the numbers stay away while a page moves.
        try await Task.sleep(for: .milliseconds(800))
        #expect(errand.marks.isEmpty)
    }

    @Test func theWindowSaysWhatIsDoneAndNeverWhatWasTyped() async throws {
        let (answer, errand) = try await opened()
        _ = await answer.run("browser_type", ["number": try answer.number("Name"), "text": .string("Alex Rivera")])
        #expect(errand.title == "Booking a table" && errand.site == "127.0.0.1" && errand.path == "/book" && !errand.isSecure)
        #expect(errand.steps.map(\.text) == ["Open 127.0.0.1", "Fill in “Name”"] && errand.steps.allSatisfy { $0.state == .done })
        #expect(errand.marks.count == answer.agent.pages.page(of: answer.chat).reading?.controls.count, "all of them are on screen")
        // The one the question is about stands out.
        let button = try answer.number("Confirm")
        _ = await answer.plugin.approvalPresentation(of: Answer.call("browser_submit", ["number": button, "what": .string("Book")]))
        #expect(errand.marks.filter(\.isCurrent).map { ToolJSON.integer(Int64($0.number)) } == [button])
        errand.isAsking(true)
        #expect(errand.phase == .asking && errand.steps.last?.state == .waiting)
        errand.isAsking(false)
        #expect(errand.phase == .working && errand.steps.count == 2)
    }
}
