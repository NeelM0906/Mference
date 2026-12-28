import AppKit
@testable import MferenceAppCore
import Testing
import WebKit

/// Take over, Stop and the end of an answer in the middle of something: a
/// page that is busy, a call on its way, the person at work.
@MainActor
@Suite(.serialized) struct BrowserHandOverTests {
    typealias Answer = BrowserPluginTests.Answer

    /// The page is busy when Take over is pressed, so the press is still on its way.
    @Test(arguments: ["browser_click", "browser_type"]) func aCallOnItsWayIsNotCarriedOutOnThePersonsPage(_ tool: String) async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("<input aria-label='Name'><button type='button' onclick=\"document.title = 'pressed'; fetch('/sent', {method: 'POST', body: 'a=1'})\">Next</button>")
        let number = try answer.number(tool == "browser_click" ? "Next" : "Name")
        let busy = Task { try await BrowserPromiseTests.asPage(errand, "for (const end = Date.now() + 900; Date.now() < end;)") }
        try await Task.sleep(for: .milliseconds(100))
        let call = Task { await answer.run(tool, ["number": number, "text": .string("Mference was here")]) }
        try await Task.sleep(for: .milliseconds(200))
        errand.takeOver()
        try await busy.value
        try await Task.sleep(for: .milliseconds(300))
        let state = try await errand.webView.callAsyncJavaScript("return document.title + document.querySelector('input').value", arguments: [:], in: nil, contentWorld: .page) as? String
        #expect(state == "", "nothing was done on the person's page")
        #expect(answer.site.sent.isEmpty)
        errand.handBack()
        #expect(await call.value.steps.map(\.kind) == [.failed])
    }

    /// The page answers what was typed only after Take over.
    @Test func whatAppearsAfterTakeOverIsNotTold() async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("""
            <h1>Before</h1><input aria-label="Name" oninput="for (const end = Date.now() + 700; Date.now() < end;); document.querySelector('h1').textContent = 'Only the person saw this'">
            """)
        let number = try answer.number("Name")
        var isBack = false
        let call = Task { let outcome = await answer.run("browser_type", ["number": number, "text": .string("Alex")]); isBack = true; return outcome }
        try await Task.sleep(for: .milliseconds(250))
        errand.takeOver()
        try await Task.sleep(for: .milliseconds(1800))
        #expect(!isBack, "it waits for Hand back")
        try await BrowserPromiseTests.asPage(errand, "document.querySelector('h1').textContent = 'Handed back'")
        errand.handBack()
        let content = await call.value.content
        #expect(content.contains("Handed back") && !content.contains("Only the person saw this"), "\(content)")
    }

    /// The answer ends, or is stopped, while the person signs in.
    @Test(arguments: [true, false]) func thePersonsWorkGoesOnWhenTheAnswerEnds(_ isStop: Bool) async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("""
            <button type="button" style="position:absolute;left:0;top:0;width:300px;height:100px" onclick="
              fetch('/sent-first', {method: 'POST', body: 'a'}); setTimeout(() => fetch('/sent-second', {method: 'POST', body: 'b'}), 700)">Sign in</button>
            """)
        errand.takeOver()
        try await BrowserPromiseTests.press(errand, at: CGPoint(x: 100, y: 50))
        #expect(await eventually { answer.site.sent.map(\.path) == ["/sent-first"] })
        if isStop { errand.stop() } else { answer.agent.answerEnded(answer.chat) }
        #expect(await eventually { answer.site.sent.map(\.path) == ["/sent-first", "/sent-second"] }, "\(answer.site.sent)")
    }

    /// Cancelling a call leaves the page usable. Ending the answer then gives it to the person.
    @Test(arguments: [20, 200, 450]) func aCancelledCallLeavesThePageUsable(_ milliseconds: Int) async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("<input aria-label='Name'><input aria-label='City' value='Oslo'>")
        let number = try answer.number("Name")
        let call = Task { await answer.run("browser_type", ["number": number, "text": .string("Alex")]) }
        try await Task.sleep(for: .milliseconds(milliseconds))
        call.cancel()
        _ = await call.value
        let next = await answer.run("browser_read")
        #expect(next.content.contains("City") && errand.phase == .working, "\(next.content)")
        answer.agent.answerEnded(answer.chat)
        #expect(errand.phase == .finished)
        #expect(await answer.run("browser_read").content == "refused: \(BrowserTools.nothingOpen)")
        let reopened = await answer.open()
        #expect(reopened.content.contains("City") && errand.phase == .working, "\(reopened.content)")
        #expect(await answer.run("browser_read").content.contains("City"))
    }

    /// Taking the page over is no yes to what Mference typed.
    @Test func whatMferenceTypedIsNotSentByTakingOver() async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("""
            <input aria-label="Name" oninput="setTimeout(() => fetch('/sent-draft', {method: 'POST', body: this.value}), 900)">
            """)
        _ = await answer.run("browser_type", ["number": try answer.number("Name"), "text": .string("Alex Rivera")])
        errand.takeOver()
        try await Task.sleep(for: .milliseconds(1000))
        #expect(answer.site.sent.isEmpty, "\(answer.site.sent)")
        try await BrowserPromiseTests.press(errand, at: CGPoint(x: 600, y: 300))
        try await BrowserPromiseTests.asPage(errand, "fetch('/sent-by-person', {method: 'POST', body: 'a=1'})")
        #expect(await eventually { answer.site.sent.map(\.path) == ["/sent-by-person"] }, "\(answer.site.sent)")
    }

    @Test func openingAnotherPageDoesNotThrowAwayWhatThePersonDid() async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("<input aria-label='Name'>", ["/menu": "<p>Soup</p>"])
        errand.takeOver()
        try await BrowserPromiseTests.press(errand, at: CGPoint(x: 600, y: 300))
        try await BrowserPromiseTests.asPage(errand, "document.querySelector('input').value = 'Typed by the person'")
        errand.handBack()
        let outcome = await answer.open("/menu")
        #expect(outcome.steps.map(\.kind) == [.failed] && errand.webView.url?.path == "/book")
        #expect(await answer.open("/menu").content.contains("Soup"), "it has read the page since")
    }

    @Test func aWaitingCallDoesNotTakeThePageBackAfterTheAnswer() async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("<input aria-label='Name'>")
        errand.takeOver()
        let call = Task { await answer.run("browser_read") }
        try await Task.sleep(for: .milliseconds(200))
        answer.agent.answerEnded(answer.chat)
        call.cancel()
        _ = await call.value
        #expect(errand.phase == .personHasPage)
        errand.handBack()
        #expect(errand.phase == .finished && errand.phase.isPersonsPage)
    }

    /// A page that waits to send something after the answer still goes with its chat.
    @Test func nothingOfTheBrowserOutlivesItsChat() async throws {
        weak var view: WKWebView?
        let answer: Answer
        do {
            let (one, errand) = try await BrowserPromiseTests.opened("<form method='post' action='/sent'><input name='n' value='1'></form>")
            (answer, view) = (one, errand.webView)
            errand.finish()
            try await BrowserPromiseTests.asPage(errand, "document.forms[0].submit()")
            try await Task.sleep(for: .milliseconds(200))
        }
        answer.agent.chatEnded(answer.chat)
        #expect(answer.agent.pages.page(of: answer.chat) == BrowserPage())
        #expect(await eventually { view == nil })
        #expect(answer.site.sent.isEmpty)
    }
}
