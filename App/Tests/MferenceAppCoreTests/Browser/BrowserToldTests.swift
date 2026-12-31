import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// What a call says about sending is what the site saw. "Nothing was sent" for
/// a form that is on its way leads to a second booking, and "Done" for one
/// that never left leads to none.
@MainActor
@Suite(.serialized) struct BrowserToldTests {
    typealias Answer = BrowserPluginTests.Answer

    private func submit(_ answer: Answer, _ name: String = "Book") async throws -> ToolOutcome {
        await answer.run("browser_submit", ["number": try answer.number(name), "what": .string("x")])
    }

    private func waiting(_ answer: Answer) -> [BrowserSend] { answer.agent.pages.page(of: answer.chat).held.values.sorted { $0.id < $1.id } }
    private func isFailed(_ outcome: ToolOutcome) -> Bool { outcome.steps.map(\.kind) == [.failed] }

    // MARK: Sends that come late, or beside others

    /// Shops count a press first and book a moment later. The count is asked about; the booking is what was allowed.
    @Test(arguments: ["setTimeout(() => f.submit(), 900)", "setTimeout(() => fetch('/sent-booking', {method: 'POST', body: new URLSearchParams(new FormData(f))}), 900)"])
    func aCountThatIsSentFirstDoesNotTakeTheBookingsPlace(_ book: String) async throws {
        let (answer, _) = try await BrowserPromiseTests.opened("""
            <form method="post" action="/sent-booking" id="f" onsubmit="event.preventDefault(); fetch('/sent-count', {method: 'POST', body: 'pressed=1'}).catch(() => {}); \(book)"><input name="n" value="1"><input name="who" value="Ada Lovelace"><button>Book</button></form>
            """)
        let outcome = try await submit(answer)
        #expect(!isFailed(outcome), "\(outcome.content)")
        #expect(await eventually { answer.site.sent.map(\.path) == ["/sent-booking"] }, "\(answer.site.sent)")
    }

    /// Whatever is told as not sent does not leave afterwards on the old yes.
    @Test func whatIsToldAsNotSentDoesNotLeaveLater() async throws {
        let (answer, _) = try await BrowserPromiseTests.opened("""
            <form method="post" action="/sent-booking" id="f" onsubmit="event.preventDefault(); fetch('/sent-count', {method: 'POST', body: 'pressed=1'}).catch(() => {}); setTimeout(() => f.submit(), 8000)"><input name="n" value="1"><input name="who" value="Ada Lovelace"><button>Book</button></form>
            """)
        let outcome = try await submit(answer)
        #expect(isFailed(outcome) && outcome.content.contains("waits to send"), "\(outcome.content)")
        try await Task.sleep(for: .milliseconds(4_500))
        #expect(answer.site.sent.isEmpty, "\(answer.site.sent)")
    }

    /// Buttons outside a form, and forms without a method, send by script.
    @Test(arguments: ["<input id='n' value='1'><button onclick=\"SEND\">Book</button>", "<form onsubmit=\"event.preventDefault(); SEND\"><input id='n' value='1'><button>Book</button></form>"])
    func aSendByScriptIsLookedForToo(_ html: String) async throws {
        func page(_ url: String, _ body: String) -> String { html.replacing("SEND", with: "setTimeout(() => fetch(\(url), {method: 'POST', body: '\(body)'}).catch(() => {}), 900)") }
        // A script with no matching form destination needs its own approval.
        let (answer, _) = try await BrowserPromiseTests.opened(page("'/sent'", "n=1"))
        let held = try await submit(answer)
        #expect(isFailed(held) && answer.site.sent.isEmpty)
        let number = try #require(answer.agent.pages.page(of: answer.chat).held.keys.first)
        let done = await answer.run("browser_submit", ["number": .integer(Int64(number)), "what": .string("Book")])
        #expect(!isFailed(done), "\(done.content)")
        #expect(await eventually { answer.site.sent.map(\.body) == ["n=1"] })
        // One value more waits for its own yes.
        let (more, _) = try await BrowserPromiseTests.opened(page("'/sent'", "n=1&source=web"))
        let asked = try await submit(more)
        #expect(isFailed(asked), "\(asked.content)")
        #expect(waiting(more).map(\.body) == ["n=1&source=web"] && more.site.sent.isEmpty)
        // To another site nothing goes at all.
        let (elsewhere, _) = try await BrowserPromiseTests.opened(page("`http://localhost:${location.port}/sent`", "n=1"))
        let dropped = try await submit(elsewhere)
        #expect(isFailed(dropped) && dropped.content.contains("another site"), "\(dropped.content)")
        #expect(elsewhere.site.sent.isEmpty)
    }

    /// Nothing left, and nobody says that something did.
    @Test func aPressThatSendsNothingSaysSo() async throws {
        let (answer, _) = try await BrowserPromiseTests.opened("<input id='n' value='1'><button onclick=\"this.textContent = 'Book now?'\">Book</button>")
        let outcome = try await submit(answer)
        #expect(outcome.content.contains("Nothing was sent"), "\(outcome.content)")
        let field = await answer.run("browser_submit", ["number": .integer(Int64(try #require(answer.agent.pages.page(of: answer.chat).reading?.controls.first { $0.kind == .field }).number)), "what": .string("x")])
        #expect(!field.content.contains("Done"), "\(field.content)")
    }

    // MARK: Ended in the middle

    /// The site has the form already when the answer ends, or the person stops the browser or takes the page.
    @Test(arguments: ["answer", "stop", "take over"]) func aFormThatArrivedIsNeverToldAsNotSent(_ way: String) async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("<form method='post' action='/sent'><input name='n' value='1'><button>Book</button></form><script>addEventListener('pagehide', () => { const end = Date.now() + 300; while (Date.now() < end); })</script>")
        async let result = submit(answer)
        #expect(await eventually { !answer.site.sent.isEmpty })
        switch way {
        case "answer": errand.finish()
        case "stop": errand.stop()
        default:
            errand.takeOver()
            try await Task.sleep(for: .milliseconds(200))
            errand.stop()
        }
        let outcome = try await result
        #expect(outcome.content.contains("Do not send it again"), "\(outcome.content)")
        #expect(!outcome.content.contains("nothing was done"))
        #expect(!isFailed(outcome), "the chat does not show it as not done")
        if way != "answer" { #expect(errand.steps.last?.text.contains("already sent") == true, "\(errand.steps.map(\.text))") }
    }

    /// Pressed, but the person had the page before anything left: that is no booking.
    @Test func aSendThePersonsTurnRefusedIsToldAsNotSent() async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("<form method='post' action='/sent' onsubmit=\"event.preventDefault(); setTimeout(() => this.submit(), 1500)\"><input name='n' value='1'><button>Book</button></form>")
        async let result = submit(answer)
        try await Task.sleep(for: .milliseconds(600))
        errand.takeOver()
        try await Task.sleep(for: .milliseconds(1_500))
        errand.handBack()
        let outcome = try await result
        #expect(answer.site.sent.isEmpty)
        #expect(isFailed(outcome) && outcome.content.contains("nothing had been sent"), "\(outcome.content)")
    }

    // MARK: Whose site it is

    /// The person went on to another site after the answer. That was their visit, and no yes for Mference.
    @Test func aSiteThePersonWentToAloneIsNotRead() async throws {
        let (answer, errand) = try await BrowserPromiseTests.opened("<p>Here</p>", ["/other": "<p>My private page</p><button>Go</button>"])
        errand.finish()
        errand.personTouchedPage()
        try await BrowserPromiseTests.asPage(errand, "location.href = `http://localhost:${location.port}/other`")
        #expect(await eventually { errand.webView.url?.host() == "localhost" && !errand.webView.isLoading })
        for tool in ["browser_read", "browser_scroll"] {
            let outcome = await answer.run(tool, tool == "browser_scroll" ? ["direction": .string("down")] : [:])
            #expect(!outcome.content.contains("My private page"), "\(tool): \(outcome.content)")
            if tool == "browser_read" { #expect(outcome.content.contains("browser_open")) }
        }
    }

    // MARK: The card

    /// Once a text is in a page, the page can do with it what it likes. So the question is asked before, and says so.
    @Test func theCardSaysThatATextGoesIntoThePage() async throws {
        let (answer, _) = try await BrowserPromiseTests.opened("<label>Note <input></label><label>Size <select><option>Small</option><option>Large</option></select></label>")
        let calls: [(String, [String: ToolJSON], String)] = [
            ("browser_type", ["number": try answer.number("Note"), "text": .string("Ada's diagnosis")], "Ada's diagnosis"),
            ("browser_select", ["number": try answer.number("Size"), "choice": .string("Large")], "Large"),
            ("browser_open", ["url": .string(answer.site.address("/find?q=diagnosis")), "goal": .string("x")], "/find?q=diagnosis"),
        ]
        for (name, arguments, text) in calls {
            let call = Answer.call(name, arguments), preview = await answer.plugin.approvalPresentation(of: call).preview ?? ""
            #expect(preview.hasPrefix("Goes into this page: 127.0.0.1. The site can use it from then on."), "\(name): \(preview)")
            #expect(preview.contains(text))
            // The check for private text sees the same words, before anything runs.
            #expect(answer.plugin.outbound(for: call)?.fields.contains { $0.text.contains(text) } == true)
        }
        #expect(answer.plugin.needsPrivateTextCheck)
        #expect(answer.site.all.allSatisfy { !$0.path.contains("diagnosis") })
    }
}
