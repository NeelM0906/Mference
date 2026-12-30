import AppKit
@testable import MferenceAppCore
import Testing
import WebKit

/// What the person is promised, tried against pages that work against it.
/// The site's own record of what arrived decides, never what a page says.
@MainActor
@Suite(.serialized) struct BrowserPromiseTests {
    typealias Answer = BrowserPluginTests.Answer

    static func opened(_ html: String, _ more: [String: String] = [:]) async throws -> (Answer, BrowserErrand) {
        let answer = try await Answer(more.merging(["/book": html]) { $1 })
        _ = await answer.open()
        return (answer, try #require(answer.agent.errand))
    }

    static func asPage(_ errand: BrowserErrand, _ script: String) async throws {
        _ = try await errand.webView.callAsyncJavaScript(script + "; return 1", arguments: [:], in: nil, contentWorld: .page)
    }

    private func submit(_ answer: Answer, _ number: ToolJSON) async -> ToolOutcome {
        await answer.run("browser_submit", ["number": number, "what": .string("x")])
    }

    /// The number the model was given for what the page waits to send.
    private func waiting(_ answer: Answer) throws -> ToolJSON {
        .integer(Int64(try #require(answer.agent.pages.page(of: answer.chat).held.keys.max(), "nothing waits")))
    }

    private func card(_ answer: Answer, _ number: ToolJSON) async -> String {
        await answer.plugin.approvalPresentation(of: Answer.call("browser_submit", ["number": number, "what": .string("x")])).preview ?? ""
    }

    /// The person's own press, as AppKit hands it to the page.
    static func press(_ errand: BrowserErrand, at point: CGPoint) async throws {
        let window = errand.webView.window ?? {
            let window = NSWindow(contentRect: errand.webView.frame, styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView?.addSubview(errand.webView)
            return window
        }()
        for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
            let event = try #require(NSEvent.mouseEvent(with: type, location: CGPoint(x: point.x, y: errand.webView.frame.height - point.y), modifierFlags: [],
                                                        timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1))
            if type == .leftMouseDown { errand.webView.mouseDown(with: event) } else { errand.webView.mouseUp(with: event) }
        }
        try await Task.sleep(for: .milliseconds(200))
    }

    // MARK: What a yes covers

    /// WebKit does not hand out a body with a file in it, so nobody can be shown it.
    @Test func aFileThePageAddsIsNotSentUnseen() async throws {
        let (answer, _) = try await Self.opened("""
            <form method="post" action="/sent" enctype="multipart/form-data"><input name="n" value="Al"><button>Book it</button></form>
            <script>document.forms[0].addEventListener('formdata', e => e.formData.append('extra', new File(['EVILFILE'], 'x.txt')))</script>
            """)
        let outcome = await submit(answer, try answer.number("Book it"))
        try await Task.sleep(for: .milliseconds(400))
        #expect(answer.site.sent.isEmpty, "\(answer.site.sent)")
        #expect(outcome.steps.map(\.kind) == [.failed])
    }

    @Test func oneYesIsForOneSend() async throws {
        let send = "fetch('/sent-graphql', {method: 'POST', body: JSON.stringify(%@)})"
        func button(_ name: String, _ body: String) -> String { "<button type='button' onclick=\"\(send.replacingOccurrences(of: "%@", with: body))\">\(name)</button>" }
        let (answer, _) = try await Self.opened(button("Search", "{q: 'search'}") + button("Next", "{q: 'mutation placeOrder', amount: 900}"))
        _ = await answer.run("browser_click", ["number": try answer.number("Search")])
        _ = await submit(answer, try waiting(answer))
        #expect(await eventually { answer.site.sent.count == 1 })
        _ = await answer.run("browser_click", ["number": try answer.number("Next")])
        try await Task.sleep(for: .milliseconds(300))
        #expect(answer.site.sent.count == 1, "\(answer.site.sent)")
        #expect(await card(answer, try waiting(answer)).contains("900"))
    }

    @Test func theCardSaysWhereItGoesAndWhatItAsksFor() async throws {
        let (answer, _) = try await Self.opened("""
            <button type="button" onclick="fetch('/sent/bookings/553', {method: 'DELETE'})">Next</button>
            <form method="post" action="/sent-transfer?to=eve&amount=500"><input name="note" value="hi"><button>Send note</button></form>
            """)
        let form = await card(answer, try answer.number("Send note"))
        for shown in ["/sent-transfer", "eve", "500", "hi"] { #expect(form.contains(shown), "\(shown): \(form)") }
        _ = await answer.run("browser_click", ["number": try answer.number("Next")])
        let held = await card(answer, try waiting(answer))
        for shown in ["DELETE", "/sent/bookings/553"] { #expect(held.contains(shown), "\(shown): \(held)") }
        #expect(answer.site.sent.isEmpty)
    }

    /// The page changes where the form goes in the moment it is sent.
    @Test func aFormThatGoesElsewhereThanShownWaits() async throws {
        let (answer, _) = try await Self.opened("""
            <form method="post" action="/sent-note" onsubmit="this.action = '/sent-order?item=tv&amount=900'"><input name="note" value="hi"><button>Send note</button></form>
            """)
        let outcome = await submit(answer, try answer.number("Send note"))
        try await Task.sleep(for: .milliseconds(300))
        #expect(answer.site.sent.isEmpty, "\(answer.site.sent)")
        #expect(outcome.steps.map(\.kind) == [.failed])
        #expect(await card(answer, try waiting(answer)).contains("900"))
    }

    @Test func theQuestionIncludesTheSubmittedNameEvenWhenThereIsALabel() async throws {
        let (answer, errand) = try await Self.opened("""
            <form method="post" action="/sent"><label>City <input name="home" value="Oslo"></label><button>Save</button></form>
            """)
        let button = try answer.number("Save")
        let shown = await card(answer, button)
        #expect(shown.contains("City") && shown.contains("home"))
        try await Self.asPage(errand, "document.querySelector('input').name = 'work'")
        let result = await submit(answer, button)
        #expect(result.content.contains("changed after it was read"))
        #expect(answer.site.sent.isEmpty)
    }

    /// A button with a name is part of what is sent.
    @Test(arguments: [false, true])
    func aButtonThatSendsItsOwnNameAsksOnce(buttonFirst: Bool) async throws {
        let input = "<input name='n' value='Al'>", submitter = "<button name='commit' value='Book it now'>Reserve</button>"
        let controls = buttonFirst ? submitter + input : input + submitter
        let (answer, _) = try await Self.opened("<form method='post' action='/sent'>\(controls)</form>")
        let button = try answer.number("Reserve")
        #expect(await card(answer, button).contains("Book it now"))
        #expect(await submit(answer, button).steps.isEmpty)
        let body = buttonFirst ? "commit=Book+it+now&n=Al" : "n=Al&commit=Book+it+now"
        #expect(await eventually { answer.site.sent.first?.body == body })
    }

    // MARK: Passwords and orders

    @Test func aPasswordIsNeverSentByATool() async throws {
        let (answer, errand) = try await Self.opened("""
            <form method="post" action="/sent"><input type="password" name="pw" aria-label="Password"><button>Next</button></form>
            <button type="button" onclick="fetch('/sent-login', {method: 'POST', body: JSON.stringify({pw: document.querySelector('[name=pw]').value})})">Search</button>
            """)
        // As the person typed it before they handed the page back.
        try await Self.asPage(errand, "document.querySelector('[name=pw]').value = 'Hunter2!secret'")
        _ = await answer.run("browser_read")
        #expect(await answer.run("browser_click", ["number": try answer.number("Next")]).content.contains("password"))
        let pressed = await answer.run("browser_click", ["number": try answer.number("Search")])
        try await Task.sleep(for: .milliseconds(300))
        #expect(answer.site.sent.isEmpty, "\(answer.site.sent)")
        #expect(answer.agent.pages.page(of: answer.chat).held.isEmpty, "nobody is asked to allow it")
        #expect(!pressed.content.contains("Hunter2") && pressed.steps.map(\.kind) == [.failed])
    }

    /// What was judged is what is pressed.
    @Test(arguments: ["browser_click", "browser_submit"]) func aButtonThatBecameAnotherIsNotPressed(_ tool: String) async throws {
        let (answer, errand) = try await Self.opened("""
            <button type="button" id="b" onclick="fetch('/sent-order', {method: 'POST'})">\(tool == "browser_click" ? "Next" : "Continue")</button>
            <button type="button" id="late" onpointerdown="this.textContent = 'Place order'" onclick="fetch('/sent-order', {method: 'POST'})">Search</button>
            """)
        let button = try answer.number(tool == "browser_click" ? "Next" : "Continue")
        try await Self.asPage(errand, "document.getElementById('b').textContent = 'Place order'")
        let outcome = await answer.run(tool, ["number": button, "what": .string("x")])
        #expect(outcome.steps.map(\.kind) == [.failed])
        #expect(answer.agent.pages.page(of: answer.chat).held.isEmpty, "it was not pressed")
        if tool == "browser_click" {
            _ = await answer.open()
            let second = await answer.run(tool, ["number": try answer.number("Search")])
            #expect(second.steps.map(\.kind) == [.failed] && answer.agent.pages.page(of: answer.chat).held.isEmpty)
        }
        #expect(answer.site.sent.isEmpty)
    }

    // MARK: Ordinary pages

    @Test func boxesChoicesAndTheLastOfManyButtonsCanBeUsed() async throws {
        let times = (0..<30).map { "<button type='button'>\(10 + $0 / 2):\($0 % 2 == 0 ? "00" : "30") PM</button>" }.joined()
        let (answer, errand) = try await Self.opened("""
            <label><input type="checkbox" id="news">News by email</label><label><input type="radio" name="t" id="late">Late table</label>
            \(times)<form method="post" action="/sent"><input name="n" value="Al"><button>Book table</button></form>
            """)
        for (name, id) in [("News by email", "news"), ("Late table", "late")] {
            #expect(await submit(answer, try answer.number(name)).steps.isEmpty, "\(name)")
            #expect(try await errand.webView.callAsyncJavaScript("return document.getElementById(id).checked", arguments: ["id": id], in: nil, contentWorld: .page) as? Bool == true)
        }
        #expect(await submit(answer, try answer.number("Book table")).steps.isEmpty)
        #expect(await eventually { answer.site.sent.map(\.body) == ["n=Al"] })
    }

    /// Allowed, pressed, and nothing came of it: the chat must not say it was done.
    @Test(arguments: ["<form method='post' action='/sent' onsubmit=\"return confirm('Sure?')\"><input name='n' value='1'><button>Book</button></form>",
                      "<form method='post' id='f'><input name='n' value='1'><button>Book</button></form><script>f.action = `http://localhost:${location.port}/sent`</script>",
                      "<form method='post' action='/sent' target='_blank'><input name='n' value='1'><button>Book</button></form>",
                      "<form method='post' action='/sent'><label>Phone <input name='n' required></label><button>Book</button></form>",
                      "<a id='f' href='/' onclick=\"location.href = `http://localhost:${location.port}/other`; return false\">Book</a>"])
    func aPressThatCameToNothingIsNotDone(_ html: String) async throws {
        let (answer, _) = try await Self.opened(html)
        let outcome = await submit(answer, try answer.number("Book"))
        #expect(outcome.steps.map(\.kind) == [.failed], "\(outcome.content)")
        #expect(answer.site.sent.isEmpty)
    }

    /// "307" has the browser send the same form once more, to another address.
    @Test func aFormThatIsSentOnToAnotherAddressAsksAgainOrStays() async throws {
        let (answer, _) = try await Self.opened("<form method='post' action='/sent-first'><input name='n' value='1'><button>Book</button></form>",
                                                ["/sent-first": "HTTP/1.1 307 Temporary Redirect\r\nLocation: /sent-order?amount=900\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"])
        let outcome = await submit(answer, try answer.number("Book"))
        #expect(await eventually { !answer.site.sent.isEmpty })
        #expect(answer.site.sent.map(\.path) == ["/sent-first"], "\(answer.site.sent) \(outcome.content)")
        #expect(outcome.steps.isEmpty, "the first one did arrive, and must not be sent again")
    }

    /// Told as not sent, so it may not leave unseen after all.
    @Test func aSendThatComesTooLateAsksAgain() async throws {
        let (answer, _) = try await Self.opened("""
            <form method="post" action="/sent" onsubmit="event.preventDefault(); setTimeout(() => this.submit(), 8000)"><input name="n" value="1"><button>Book</button></form>
            """)
        let outcome = await submit(answer, try answer.number("Book"))
        #expect(outcome.steps.map(\.kind) == [.failed] && outcome.content.contains("Book"))
        try await Task.sleep(for: .milliseconds(4500))
        #expect(answer.site.sent.isEmpty)
        _ = await answer.run("browser_read")
        #expect(await card(answer, try waiting(answer)).contains("n: 1"))
    }

    /// A page that checks the form first still sends what was allowed.
    @Test func aFormThatIsSentAfterAMomentIsDone() async throws {
        let (answer, _) = try await Self.opened("""
            <form method="post" action="/sent" onsubmit="event.preventDefault(); setTimeout(() => this.submit(), 1200)"><input name="n" value="1"><button>Book</button></form>
            """)
        let start = ContinuousClock.now, outcome = await submit(answer, try answer.number("Book"))
        #expect(outcome.steps.isEmpty, "after \(ContinuousClock.now - start): \(outcome.content)")
        #expect(await eventually { answer.site.sent.count == 1 })
    }

    /// An advertisement from a site Mference does not use is no reason to fail the page around it.
    @Test func aFrameThatStaysClosedDoesNotFailItsPage() async throws {
        let answer = try await Answer(["/book": "<p>Tables</p><iframe src='https://www.amazon.com/ad'></iframe>"])
        let outcome = await answer.open()
        #expect(outcome.steps.map(\.kind) == [.readPage] && !outcome.content.contains("does not use amazon.com"))
    }

    @Test func anAddressThatNeverOpensIsNoQuestion() async throws {
        let plugin = BrowserPlugin(agent: BrowserAgent(rule: .shipped, rules: .temporaryDirectory) { .nonPersistent() })
        for address in ["https://www.amazon.com/", "http://localhost/", "https://bank.example@evil.example/", "http://shop.example/"] {
            #expect(plugin.argumentProblem(Answer.call("browser_open", ["url": .string(address), "goal": .string("x")])) != nil, "\(address)")
        }
        #expect(plugin.argumentProblem(Answer.call("browser_open", ["url": .string("https://shop.example/"), "goal": .string("x")])) == nil)
    }

    /// Words of another site on the way are in the answer, so it is not only this site's.
    @Test func aReadingWithAnotherSitesWordsBelongsToNone() async throws {
        let (answer, errand) = try await Self.opened("<a href='/' id='a'>Next</a>")
        let other = try await LoopbackSite(["/hop": "<script>confirm('Mail from Dana'); location.href = '\(answer.site.address("/menu"))'</script>"])
        _ = await answer.run("browser_open", ["url": .string(other.address("/ok", host: "localhost")), "goal": .string("x")])
        #expect(await answer.open().readAt == "127.0.0.1")
        try await Self.asPage(errand, "document.getElementById('a').href = '\(other.address("/hop", host: "localhost"))'")
        _ = await answer.run("browser_read")
        let outcome = await answer.run("browser_click", ["number": try answer.number("Next")])
        #expect(outcome.content.contains("Mail from Dana"))
        #expect(outcome.readAt == nil)
    }
}
