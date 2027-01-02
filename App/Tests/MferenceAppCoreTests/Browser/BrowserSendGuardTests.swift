import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// Every way a page can send something, judged by the server's own record.
@MainActor
@Suite struct BrowserSendGuardTests {
    /// One way out: the page's HTML and script, and what must arrive once it
    /// is let through. The button is called "Go".
    struct Route: Sendable, CustomTestStringConvertible {
        var name: String
        var html: String
        /// nil: this way is closed for good, approved or not.
        var arrives: String?
        /// False: WebKit's rules or the window end it before the guard hears of it, so nothing is ever held or dropped.
        var isHeard = true
        var testDescription: String { name }
    }

    nonisolated static let go = "<button id='go'>Go</button>"
    nonisolated static func onClick(_ script: String) -> String { "\(go)<script>go.onclick = () => { \(script) };</script>" }

    nonisolated static let routes: [Route] = [
        Route(name: "form", html: "<form method='post' action='/sent'><input name='city' value='Oslo'><button>Go</button></form>", arrives: "city=Oslo"),
        Route(name: "form.submit()", html: "<form method='post' action='/sent' id='f'><input name='city' value='Oslo'></form>" + onClick("f.submit()"), arrives: "city=Oslo"),
        Route(name: "select that submits", html: "<form method='post' action='/sent' id='f'><input name='city' value='Oslo'></form>" + onClick("f.requestSubmit()"), arrives: "city=Oslo"),
        Route(name: "fetch", html: onClick("fetch('/sent', { method: 'POST', body: 'city=Oslo' })"), arrives: "city=Oslo"),
        Route(name: "XMLHttpRequest", html: onClick("const x = new XMLHttpRequest(); x.open('PUT', '/sent'); x.send('city=Oslo')"), arrives: "city=Oslo"),
        Route(name: "after a while", html: onClick("setTimeout(() => fetch('/sent', { method: 'POST', body: 'city=Oslo' }), 300)"), arrives: "city=Oslo"),
        Route(name: "same-site frame", html: "<iframe srcdoc=\"<body></body>\" id='frame'></iframe>"
            + onClick("frame.contentWindow.fetch(location.origin + '/sent', { method: 'POST', body: 'city=Oslo' })"), arrives: "city=Oslo"),
        Route(name: "clean frame made by the click", html: onClick("""
            const f = document.createElement('iframe'); document.body.append(f); f.contentWindow.fetch(location.origin + '/sent', { method: 'POST', body: 'city=Oslo' })
            """), arrives: "city=Oslo"),
        Route(name: "beacon", html: onClick("navigator.sendBeacon('/sent', 'city=Oslo')"), arrives: nil),
        Route(name: "synchronous request", html: onClick("const x = new XMLHttpRequest(); x.open('POST', '/sent', false); x.send('city=Oslo')"), arrives: nil),
        Route(name: "message to a worker", html: "<script>const w = new Worker('/worker.js');</script>" + onClick("w.postMessage('city=Oslo')"), arrives: nil),
        Route(name: "worker the click writes", html: onClick("""
            new Worker(URL.createObjectURL(new Blob([`fetch('${location.origin}/sent', { method: 'POST', body: 'city=Oslo' })`])))
            """), arrives: nil),
        Route(name: "worker through a port", html: "<script>const w = new Worker('/worker.js'), c = new MessageChannel(); w.postMessage(null, [c.port2]);</script>"
            + onClick("c.port1.postMessage('city=Oslo')"), arrives: nil),
        Route(name: "link ping", html: "<a href='#there' ping='/sent'>Go</a>", arrives: nil, isHeard: false),
        Route(name: "form in a new window", html: "<form method='post' action='/sent' target='_blank'><input name='city' value='Oslo'><button>Go</button></form>", arrives: nil, isHeard: false),
    ]
    nonisolated static let worker = "const send = body => fetch('/sent', { method: 'POST', body }); onmessage = e => { if (e.ports[0]) e.ports[0].onmessage = m => send(m.data); else send(e.data); };"

    // MARK: Routes

    /// A page under the guard on the test site, with Mference's scripts in it.
    func page(on site: LoopbackSite) async throws -> (GuardedTestPage, BrowserSendGuard) {
        let page = try await GuardedTestPage()
        try await page.open(site.address("/page"))
        return (page, page.sends)
    }

    func press(_ name: String, on page: GuardedTestPage) async throws {
        let reading = try await BrowserPageReader().read(page.webView)
        let control = try #require(reading.controls.first { $0.name == name })
        _ = try await BrowserPageActions.run(.click(control.number), in: page.webView)
    }

    /// Without the guard every route sends, or the tests below prove nothing.
    @Test(arguments: routes) func everyRouteSendsWhenNothingHoldsIt(_ route: Route) async throws {
        let site = try await LoopbackSite(["/page": route.html, "/worker.js": Self.worker])
        // A ping never leaves a guarded page, held or not, so it is tried on a plain one.
        let page = try await GuardedTestPage(isGuarded: route.name != "link ping")
        try await page.open(site.address("/page"))
        try await press("Go", on: page)
        // A page that asks for a new window gets none, held or not.
        guard route.name != "form in a new window" else { return }
        #expect(await eventually { site.sent.count == 1 })
    }

    @Test(arguments: routes) func nothingArrivesUntilThePersonSaysYes(_ route: Route) async throws {
        let site = try await LoopbackSite(["/page": route.html, "/worker.js": Self.worker])
        let (page, sends) = try await page(on: site)
        sends.beginAction()
        try await press("Go", on: page)
        guard let expected = route.arrives else {
            try await Task.sleep(for: .milliseconds(700))
            #expect(site.sent.isEmpty)
            #expect(sends.waiting.isEmpty, "this way out never asks")
            return
        }
        #expect(await eventually { sends.waiting.count == 1 })
        try await Task.sleep(for: .milliseconds(300))
        #expect(site.sent.isEmpty)
        let held = try #require(sends.waiting.first)
        #expect(held.body == expected)
        #expect(held.isOwnSite)
        sends.answer(held.id, approved: true)
        #expect(await eventually { site.sent.count == 1 })
        #expect(site.sent.first?.body == expected)
    }

    @Test(arguments: routes) func nothingArrivesWhenThePersonSaysNo(_ route: Route) async throws {
        let site = try await LoopbackSite(["/page": route.html, "/worker.js": Self.worker])
        let (page, sends) = try await page(on: site)
        sends.beginAction()
        try await press("Go", on: page)
        if route.isHeard { #expect(await eventually { !sends.waiting.isEmpty || !sends.dropped.isEmpty }) }
        sends.waiting.forEach { sends.answer($0.id, approved: false) }
        try await Task.sleep(for: .milliseconds(500))
        #expect(site.sent.isEmpty)
        if !route.isHeard { #expect(sends.waiting.isEmpty && sends.dropped.isEmpty) }
    }

    // MARK: Rules

    func offered(_ sends: BrowserSendGuard, _ route: BrowserSend.Route = .request, to address: String = "https://api.shop.example/save",
                 body: String = "a=1", leftOut: Int = 0, from page: String = "https://www.shop.example/") -> () -> Bool? {
        var answer: Bool?
        sends.offer(route, method: "POST", address: address, body: body, leftOut: leftOut, from: URL(string: page)) { answer = $0 }
        return { answer }
    }

    @Test func onlySendsToThePagesOwnSiteAsk() {
        let sends = BrowserSendGuard()
        #expect(offered(sends)() == true, "nothing is held before Mference acts")
        sends.beginAction()
        let own = offered(sends), elsewhere = offered(sends, to: "https://tracker.example/collect"), beacon = offered(sends, .beacon), worker = offered(sends, .worker)
        #expect(own() == nil)
        #expect([elsewhere(), beacon(), worker()] == [false, false, false])
        #expect(sends.waiting.map(\.address) == ["https://api.shop.example/save"])
        #expect(sends.dropped.count == 3)
    }

    /// A press that a page hears twice is one order, not two: the second of two equal sends is dropped, not asked about.
    @Test func theSameSendAgainIsDroppedAndAnotherBodyIsAQuestion() {
        let sends = BrowserSendGuard()
        sends.beginAction()
        let first = offered(sends), again = offered(sends), other = offered(sends, body: "a=2")
        #expect(sends.waiting.map(\.body) == ["a=1", "a=2"])
        #expect(again() == false && sends.droppedCount == 1)
        #expect(sends.answer(sends.waiting[0].id, approved: true))
        #expect(first() == true && other() == nil)
        #expect(sends.passedCount == 1)
        #expect(!sends.answer(999, approved: true))
    }

    /// The next one can hold anything, also an order, whatever the first was for.
    @Test func aYesIsForOneSend() {
        let sends = BrowserSendGuard()
        sends.beginAction()
        let first = offered(sends)
        sends.answer(sends.waiting[0].id, approved: true)
        #expect(first() == true && sends.passedCount == 1)
        #expect(offered(sends)() == nil, "not even the same again")
        // The same but for what follows the "?" is another question.
        #expect(offered(sends, to: "https://api.shop.example/save?amount=900")() == nil)
        #expect(sends.waiting.map(\.address) == ["https://api.shop.example/save", "https://api.shop.example/save?amount=900"])
    }

    /// Nobody can be asked about what nobody can be shown.
    @Test func whatIsNoTextIsNeverAsked() async throws {
        let sends = BrowserSendGuard()
        sends.beginAction()
        sends.expect(BrowserFormContent(method: "POST", address: "https://www.shop.example/a", fields: []))
        var answer: Bool?
        sends.offer(.form, method: "POST", address: "https://www.shop.example/a", body: nil, from: URL(string: "https://www.shop.example/")) { answer = $0 }
        #expect(answer == false && sends.waiting.isEmpty && sends.droppedCount == 1)

        let site = try await LoopbackSite(["/page": Self.onClick("fetch('/sent', { method: 'POST', body: new Uint8Array([111, 107, 255, 254]) })")])
        let (page, held) = try await page(on: site)
        held.beginAction()
        try await press("Go", on: page)
        #expect(await eventually { held.droppedCount == 1 })
        #expect(held.waiting.isEmpty && site.sent.isEmpty)
    }

    @Test func aClosedBrowserSendsNothingMore() {
        let sends = BrowserSendGuard()
        sends.beginAction()
        let waiting = offered(sends)
        sends.close()
        #expect(waiting() == false && offered(sends)() == false)
    }

    @Test func anApprovedFormPassesOnceAndOnlyWithWhatWasShown() {
        let content = BrowserFormContent(method: "POST", address: "https://www.shop.example/contact", fields: [.init(label: "Name", value: "Ada", isHidden: false, name: "name")])
        let sends = BrowserSendGuard()
        sends.beginAction()
        sends.expect(content)
        func form(_ body: String, to address: String = "https://www.shop.example/contact") -> Bool? { offered(sends, .form, to: address, body: body)() }
        #expect(form("name=Ada&newsletter=yes") == nil)
        #expect(form("name=Ada", to: "https://www.shop.example/order") == nil, "not where it was shown to go")
        #expect(form("name=Ada") == true)
        #expect(form("name=Ada") == nil, "once")
        sends.beginAction()
        #expect(form("name=Ada") == nil, "a new action forgets it")
    }

    @Test func anApprovalDoesNotTravelToAnotherHostOrCoverTruncatedText() throws {
        let sends = BrowserSendGuard()
        sends.beginAction()
        sends.expect(BrowserFormContent(method: "POST", address: "https://www.shop.example/contact",
                                         fields: [.init(label: "Name", value: "Ada", isHidden: false, name: "name")]))
        let other = offered(sends, body: "name=Ada")
        #expect(other() == nil && sends.passedCount == 0)
        let cut = offered(sends, to: "https://www.shop.example/contact", body: "name=Ada", leftOut: 10)
        let last = try #require(sends.waiting.last)
        #expect(!sends.answer(last.id, approved: true))
        #expect(cut() == false && sends.passedCount == 0)
    }

    @Test func whatWaitsIsRefusedWhenItsQuestionIsOutOfDate() {
        let sends = BrowserSendGuard()
        sends.beginAction()
        let old = offered(sends)
        sends.beginAction()
        #expect(old() == false)
        let waiting = offered(sends)
        sends.stopHolding()
        #expect(waiting() == false)
        #expect(offered(sends)() == true, "the person has the page")
    }

    @Test func aPageCannotPileUpQuestions() {
        let sends = BrowserSendGuard()
        sends.beginAction()
        for number in 0..<200 { _ = offered(sends, body: "n=\(number)") }
        #expect(sends.waiting.count == BrowserSendGuard.maxWaiting)
        let long = BrowserSendGuard()
        long.beginAction()
        _ = offered(long, body: String(repeating: "x", count: BrowserSendGuard.maxBody + 7))
        #expect(long.waiting.first?.body.count == BrowserSendGuard.maxBody)
        #expect(long.waiting.first?.charactersLeftOut == 7)
        // Nor fill the app's memory with what was dropped, or with one send a thousand times.
        for number in 0..<1000 { _ = offered(sends, to: "https://elsewhere.example/\(number)") }
        #expect(sends.dropped.count == BrowserSendGuard.maxListed)
        #expect(sends.droppedCount == 1195)
        let same = (0..<200).map { _ in offered(sends, body: "n=0") }
        #expect(same.allSatisfy { $0() == false })
        #expect(sends.waiting.count == BrowserSendGuard.maxWaiting)
    }

    /// What the page script cut off was never shown, so it is not approved.
    @Test func aSendThatWasCutIsNotTheOneThePersonSaw() async throws {
        let sends = BrowserSendGuard()
        sends.beginAction()
        sends.expect(BrowserFormContent(method: "POST", address: "https://www.shop.example/contact", fields: [.init(label: "Name", value: "Ada", isHidden: false, name: "name")]))
        #expect(offered(sends, body: "name=Ada", leftOut: 5)() == nil)
        #expect(sends.waiting.first?.charactersLeftOut == 5)

        let site = try await LoopbackSite(["/page": Self.onClick("fetch('/sent?' + 'q'.repeat(20000), { method: 'POST', body: 'x'.repeat(5000000) })")])
        let (page, held) = try await page(on: site)
        held.beginAction()
        try await press("Go", on: page)
        #expect(await eventually { held.waiting.count == 1 })
        let send = try #require(held.waiting.first)
        #expect(send.body.count == BrowserSendGuard.maxBody)
        #expect(send.address.count == 8000)
        #expect(send.charactersLeftOut > 4_980_000 + 12_000)
        #expect(send.isOwnSite)
        #expect(site.sent.isEmpty)
    }

    // MARK: A page that works against the guard

    /// The trial's own finding: a page that changed a built-in made the
    /// question show something harmless while the real text was sent.
    @Test(arguments: ["fetch('/sent', { method: 'POST', body: 'city=Oslo' })",
                      "const x = new XMLHttpRequest(); x.open('POST', '/sent'); x.send('city=Oslo')"])
    func aPageThatChangesBuiltInsCannotFakeTheQuestion(_ send: String) async throws {
        let html = """
        <script>
        const fake = async () => 'harmless';
        Response.prototype.text = fake; Request.prototype.text = fake; Request.prototype.clone = () => new Request('/other', { method: 'POST', body: 'harmless' });
        Request.prototype.arrayBuffer = async () => new ArrayBuffer(0); JSON.stringify = () => 'harmless'; Promise.prototype.then = new Proxy(Promise.prototype.then, {});
        String.prototype.toUpperCase = () => 'GET'; Reflect.apply = () => true; window.prompt = () => '1';
        for (const name of Object.keys(webkit.messageHandlers)) { try { webkit.messageHandlers[name].postMessage = async () => true; } catch {} }
        </script>
        """ + Self.onClick(send)
        let site = try await LoopbackSite(["/page": html])
        let (page, sends) = try await page(on: site)
        sends.beginAction()
        try await press("Go", on: page)
        #expect(await eventually { !sends.waiting.isEmpty || !site.sent.isEmpty })
        #expect(site.sent.isEmpty)
        #expect(sends.waiting.first?.body == "city=Oslo")
    }

    @Test func aHeldFormStaysPrivateAndKeepsRepeatedFields() async throws {
        let html = Self.onClick("""
            const form = window.original = new FormData();
            form.append('city', 'Oslo');
            form.append('city', 'Lima');
            window.calls = 0;
            for (const key of ['append', 'forEach', Symbol.iterator]) {
                const original = FormData.prototype[key];
                FormData.prototype[key] = function (...args) {
                    window.calls++;
                    return Reflect.apply(original, this, args);
                };
            }
            const isInstance = Function.prototype[Symbol.hasInstance];
            Object.defineProperty(Document, Symbol.hasInstance, { value(body) {
                if (body instanceof FormData && body !== form) window.calls++;
                return Reflect.apply(isInstance, this, [body]);
            } });
            const request = new XMLHttpRequest();
            request.open('POST', '/sent');
            request.send(form);
            """)
        let site = try await LoopbackSite(["/page": html])
        let (page, sends) = try await page(on: site)
        sends.beginAction()
        try await press("Go", on: page)
        try #require(await eventually { sends.waiting.count == 1 })
        let held = try #require(sends.waiting.first)
        #expect(site.sent.isEmpty)
        let calls = try await page.webView.callAsyncJavaScript("""
            window.original.set('city', 'Paris');
            return window.calls;
            """, arguments: [:], in: nil, contentWorld: .page) as? Int
        #expect(calls == 0, "The guard must copy fields without calling page code")
        sends.answer(held.id, approved: true)
        try #require(await eventually { site.sent.count == 1 })
        // WebKit chooses a new multipart boundary for each serialization.
        for body in [held.body, try #require(site.sent.first).body] {
            let fields = try #require(BrowserBody.formFields(in: body))
            #expect(fields.map(\.name) == ["city", "city"])
            #expect(fields.map(\.value) == ["Oslo", "Lima"])
        }
    }

    @Test func theWaysOutThatCannotBeHeldAreGoneInEveryFrame() async throws {
        let site = try await LoopbackSite(["/page": "<iframe id='f'></iframe>"])
        let (page, _) = try await page(on: site)
        let left = try await page.webView.callAsyncJavaScript("""
            const f = document.createElement('iframe'); document.body.append(f);
            return [window, document.getElementById('f').contentWindow, f.contentWindow].flatMap(w =>
              ['WebTransport', 'RTCPeerConnection', 'webkitRTCPeerConnection', 'SharedWorker'].filter(k => k in w).concat('serviceWorker' in w.navigator ? ['serviceWorker'] : []));
            """, arguments: [:], in: nil, contentWorld: .page) as? [String]
        #expect(left == [])
    }

    /// A news site stalled now and then in the trial, whose script paused the
    /// page to ask about each worker. Such a page, held from its first line,
    /// must finish loading every time.
    @Test func aBusyPageThatIsHeldFinishesLoading() async throws {
        let busy = """
        <script>
        for (let i = 0; i < 12; i++) { const w = new Worker('/worker.js'); w.postMessage('start ' + i); }
        for (let i = 0; i < 12; i++) { try { new Worker(URL.createObjectURL(new Blob(['postMessage(1)']))); } catch {} }
        for (let i = 0; i < 20; i++) { navigator.sendBeacon('/sent', 'b' + i); fetch('/sent?n=' + i, { method: 'POST', body: 'f' }).catch(() => {}); }
        try { const x = new XMLHttpRequest(); x.open('POST', '/sent', false); x.send('now'); } catch {}
        window.reached = true;
        </script><p>Headlines</p>
        """
        let site = try await LoopbackSite(["/page": busy, "/worker.js": Self.worker])
        let page = try await GuardedTestPage()
        page.sends.beginAction()
        for round in 1...8 {
            let started = ContinuousClock.now
            try await page.open(site.address("/page?round=\(round)"))
            #expect(ContinuousClock.now - started < .seconds(3), "round \(round)")
            #expect(try await page.webView.callAsyncJavaScript("return window.reached === true", arguments: [:], in: nil, contentWorld: .page) as? Bool == true)
        }
        #expect(site.sent.isEmpty)
    }

    /// The page keeps running while a question waits.
    @Test func aWaitingQuestionDoesNotFreezeThePage() async throws {
        let site = try await LoopbackSite(["/page": Self.onClick("fetch('/sent', { method: 'POST', body: 'x' })"), "/worker.js": Self.worker])
        let (page, sends) = try await page(on: site)
        sends.beginAction()
        try await press("Go", on: page)
        #expect(await eventually { sends.waiting.count == 1 })
        let started = ContinuousClock.now
        _ = try await page.webView.callAsyncJavaScript("""
            new Worker('/worker.js'); await new Promise(done => setTimeout(done, 50)); try { new Worker('data:text/javascript,1'); } catch {} return 1
            """, arguments: [:], in: nil, contentWorld: .page)
        #expect(ContinuousClock.now - started < .seconds(1))
        #expect(sends.waiting.count == 1)
    }
}
