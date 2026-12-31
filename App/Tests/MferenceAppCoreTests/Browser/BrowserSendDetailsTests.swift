import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// What the person is shown, what they say yes to and what leaves are one and
/// the same thing, on pages as they are ordinarily written.
@MainActor
@Suite struct BrowserSendDetailsTests {
    private typealias Guard = BrowserSendGuardTests

    private func shown(_ html: String, _ more: [String: String] = [:]) async throws -> (GuardedTestPage, BrowserSendGuard, LoopbackSite) {
        let site = try await LoopbackSite(["/page": html, "/worker.js": Guard.worker].merging(more) { $1 }), page = try await GuardedTestPage()
        try await page.open(site.address("/page"))
        return (page, page.sends, site)
    }

    // MARK: Requests

    /// Pages keep one request object and use it again while the first question waits.
    @Test func aRequestUsedAgainWhileItsQuestionWaitsSendsOnlyWhatWasAllowed() async throws {
        let (page, sends, site) = try await shown(Guard.onClick("const x = new XMLHttpRequest(); x.open('POST', '/sent'); x.send('name=Ada'); setTimeout(() => x.open('DELETE', '/account'), 0)"))
        sends.beginAction()
        try await Guard().press("Go", on: page)
        #expect(await eventually { sends.waiting.count == 1 })
        try await Task.sleep(for: .milliseconds(200))
        sends.answer(sends.waiting[0].id, approved: true)
        try await Task.sleep(for: .milliseconds(500))
        #expect(site.sent.isEmpty, "\(site.sent)")

        let (twice, held, other) = try await shown(Guard.onClick("const x = new XMLHttpRequest(); for (const one of ['a', 'b']) { x.open('POST', '/sent'); x.send('name=' + one); }"))
        held.beginAction()
        try await Guard().press("Go", on: twice)
        #expect(await eventually { held.waiting.count == 2 })
        for send in held.waiting { held.answer(send.id, approved: true) }
        #expect(await eventually { !other.sent.isEmpty })
        try await Task.sleep(for: .milliseconds(300))
        #expect(other.sent.map(\.body) == ["name=b"])
    }

    /// Anything else a page can hand over is turned into text once, and a page of its own is no text.
    @Test func whatIsShownIsWhatIsSentWhateverItWas() async throws {
        let odd = "let n = 0; const body = { toString: () => 'n=' + ++n }"
        let (page, sends, site) = try await shown(Guard.onClick("\(odd); const x = new XMLHttpRequest(); x.open('POST', { toString: () => '/sent?a=' + ++n }); x.send(body)"))
        sends.beginAction()
        try await Guard().press("Go", on: page)
        #expect(await eventually { sends.waiting.count == 1 })
        let asked = try #require(sends.waiting.first)
        sends.answer(asked.id, approved: true)
        #expect(await eventually { site.sent.count == 1 })
        #expect(site.sent.first?.body == asked.body && asked.address.hasSuffix(site.sent.first?.path ?? "-"))

        let (whole, held, _) = try await shown(Guard.onClick("const x = new XMLHttpRequest(); x.open('POST', '/sent'); x.send(document)"))
        held.beginAction()
        try await Guard().press("Go", on: whole)
        #expect(await eventually { held.droppedCount == 1 })
        #expect(held.waiting.isEmpty)
    }

    // MARK: A yes

    @Test func onlyWhatWasShownIsCovered() {
        let form = BrowserFormContent(method: "POST", address: "https://shop.example/contact", fields: [.init(label: "City", value: "Oslo", isHidden: false, name: "city")])
        func covers(_ body: String, to address: String = "https://shop.example/contact") -> Bool { form.covers(.request, method: "POST", address: address, body: body) }
        // JSON requires its own review. Keep the names in the preview and
        // fall back to the original text if a duplicate key would be lost.
        let json = #"{"city":"Oslo","tags":["Oslo"],"to":{"city":"Oslo"}}"#
        #expect(!covers(json))
        #expect(BrowserBody.fields(in: json)?.map(\.name) == ["city", "tags[0]", "to.city"])
        #expect(BrowserBody.fields(in: #"{"city" : "Oslo", "note": "a \"city\": b"}"#)?.count == 2)
        #expect(!covers(#"[{"city":"Oslo"},{"city":"Oslo"}]"#))
        #expect(BrowserBody.fields(in: #"{"city":"Oslo","city":"order 900 kettles"}"#) == nil)
        #expect(BrowserBody.fields(in: #"{"a":{"city":"order","city":"Oslo"}}"#) == nil)
        #expect(BrowserBody.fields(in: #"{"city":"Oslo","c\u0069ty":"order"}"#) == nil)
        let part = "--X1\r\nContent-Disposition: form-data; name=\"city\"\r\n\r\nOslo\r\n--X1--"
        #expect(covers(part + "\r\n") && !covers(part + "\r\norder 900 kettles"))
        // Nothing that was shown is in it, and it goes somewhere else.
        #expect(!covers("", to: "https://shop.example/order/900/confirm") && !covers("note=", to: "https://shop.example/order/900/confirm"))
        #expect(!covers("", to: "https://shop.example/contact"))
    }

    /// Many pages count a press before they send the form. That holds nothing but a "1", and must not use up the yes.
    @Test func aCountOfThePressIsNotTheForm() {
        let form = BrowserFormContent(method: "POST", address: "https://shop.example/contact", fields: [.init(label: "Guests", value: "1", isHidden: false, name: "guests"), .init(label: "Name", value: "Ada Lovelace", isHidden: false, name: "name")])
        func covers(_ body: String, to address: String) -> Bool { form.covers(.request, method: "POST", address: address, body: body) }
        #expect(!covers("pressed=1", to: "https://shop.example/count"))
        #expect(!covers("guests=1&name=Ada+Lovelace", to: "https://api.shop.example/book"))
        #expect(!covers("guests=1", to: "https://shop.example/contact"))
        #expect(covers("guests=1&name=Ada+Lovelace", to: "https://shop.example/contact"))
    }

    /// What nobody could read is given up quickly.
    @Test func aLongHeaderCostsNothing() {
        let start = ContinuousClock.now
        for junk in ["content-disposition:" + String(repeating: " ;", count: 100_000), String(repeating: "content-disposition: ", count: 20_000)] {
            #expect(BrowserBody.fields(in: "--X1\r\n\(junk)\r\n\r\nOslo\r\n--X1--") == nil)
        }
        #expect(ContinuousClock.now - start < .seconds(1))
    }

    /// A page can speak to the guard itself, with a text of any length.
    @Test func whatAPageSaysToTheGuardIsCut() async throws {
        let (page, sends, _) = try await shown("<p>Here</p>")
        sends.beginAction()
        _ = try? await page.webView.callAsyncJavaScript("""
            const long = 'x'.repeat(3e6);
            for (const kind of ['fetch', 'worker']) webkit.messageHandlers.mferenceSend.postMessage({ kind, method: long, url: location.origin + '/' + long, body: long, left: 0 });
            """, arguments: [:], in: nil, contentWorld: .page)
        #expect(await eventually { sends.waiting.count + sends.droppedCount == 2 })
        for send in sends.waiting + sends.dropped {
            #expect(send.method.count <= 40 && send.address.count <= 8_000 && send.body.count <= BrowserSendGuard.maxBody)
            #expect(send.charactersLeftOut >= 3_000_000 - 8_000)
        }
    }

    // MARK: The control that was judged

    nonisolated static let changes: [(String, String, String)] = [
        ("other words shown", "<button><span>Next</span><span hidden>Place order</span></button>", "const [a, b] = document.querySelectorAll('span'); a.hidden = true; b.hidden = false"),
        ("other words by style", "<button><span>Next</span><span style='display:none'>Place order</span></button>", "const [a, b] = document.querySelectorAll('span'); a.style.display = 'none'; b.style.display = 'inline'"),
        ("another picture", "<button><img alt='Next' width='20' height='20'></button>", "document.querySelector('img').alt = 'Place order'"),
        ("another drawing", "<button><svg aria-label='Next' width='20' height='20'></svg></button>", "document.querySelector('svg').setAttribute('aria-label', 'Place order')"),
        ("words before it", "<style>.pay::before { content: 'Place order' }</style><button>Next</button>", "document.querySelector('button').className = 'pay'"),
        ("words in a slot", "<my-b>Next</my-b><script>document.querySelector('my-b').attachShadow({mode:'open'}).innerHTML = '<button><slot></slot></button>'</script>", "document.querySelector('my-b').textContent = 'Place order'"),
        ("another form", "<form id='a'></form><form id='b' action='/order' method='post'></form><button form='a'>Next</button>", "document.querySelector('button').setAttribute('form', 'b')"),
        ("another base", "<base href='/a/'><a href='next'>Next</a>", "document.querySelector('base').href = '/order/'"),
    ]

    @Test(arguments: changes.indices) func aControlThatBecameAnotherIsNotPressed(_ index: Int) async throws {
        let (what, html, change) = Self.changes[index]
        for isChanged in [false, true] {
            let page = try await BrowserTestPage.showing(html + "<script>addEventListener('click', e => { e.preventDefault(); document.title = 'pressed' }, true)</script>")
            let control = try #require(try await BrowserPageReader().read(page.webView).controls.first, "\(what)")
            if isChanged { try await page.asPage(change + "; return 1") }
            let outcome = try await BrowserPageActions.run(.click(control.number), check: .control, in: page.webView)
            #expect(outcome.result == (isChanged ? .changed : .done), "\(what)")
            #expect((try await page.asPage("return document.title") as? String == "pressed") == !isChanged, "\(what)")
        }
    }

    /// Between the last question and the press the page does not get a turn.
    @Test func aPressNeverComesAfterItWasTakenBack() async throws {
        let (page, sends, _) = try await shown("<button onmousedown='at = Date.now()'>Next</button><script>at = 0; const busy = () => { const end = Date.now() + 60; while (Date.now() < end); channel.port2.postMessage(1) }, channel = new MessageChannel(); channel.port1.onmessage = busy</script>")
        let number = try #require(try await BrowserPageReader().read(page.webView).controls.first).number
        _ = try await page.webView.evaluateJavaScript("busy()")
        var stopped = 0
        for wait in [0, 20, 45, 70, 95, 120, 150] {
            let permit = sends.permit.give()
            async let outcome = BrowserPageActions.run(.click(number), permit: permit, in: page.webView)
            try await Task.sleep(for: .milliseconds(wait))
            sends.permit.withdraw()
            let withdrawn = Date.now.timeIntervalSince1970 * 1000, result = try await outcome.result
            let at = try await page.webView.callAsyncJavaScript("const was = at; at = 0; return was", arguments: [:], in: nil, contentWorld: .page) as? Double ?? 0
            #expect(at <= withdrawn + 5, "\(at - withdrawn) ms late")
            #expect(result == (at == 0 ? .withdrawn : .done))
            if at == 0 { stopped += 1 }
        }
        #expect(stopped > 0)
        #expect(try await BrowserPageActions.run(.click(number), permit: sends.permit.give(), in: page.webView).result == .done)
    }

    // MARK: Secrets on their way out

    @Test func aTypedSecretIsKnownInWhatIsSent() async throws {
        let page = try await BrowserTestPage.showing("""
            <p>We sent you a code</p><div>\((0..<6).map { _ in "<input maxlength='1' autocomplete='one-time-code'>" }.joined())</div>
            <label>CVC <input autocomplete="cc-csc" id="cvc"></label><label>Social security number <input id="ssn"></label><label>City <input id="city"></label>
            """)
        _ = try await BrowserPageReader().read(page.webView)
        try await page.asPage("""
            const type = (field, text) => { field.focus(); field.value = text; field.dispatchEvent(new InputEvent('input', { bubbles: true })); };
            [...document.querySelectorAll('input[maxlength]')].forEach((field, i) => type(field, '884213'[i]));
            type(cvc, '737'); type(ssn, '987-65-4321'); type(city, 'Oslo');
            """)
        func secret(_ body: String) async throws -> BrowserControl.Secret? {
            try await BrowserFormContent.secret(in: BrowserSend(id: 1, route: .request, method: "POST", address: "https://shop.example/a", body: body, charactersLeftOut: 0, isOwnSite: true), on: page.webView)
        }
        #expect(try await secret("code=884213") == .code)
        #expect(try await secret(#"{"cvc":"737"}"#) == .card)
        #expect(try await secret("id=987654321") == .identity)
        #expect(try await secret("id=987-65-4321") == .identity)
        for harmless in ["city=Oslo", "room=7370", "total=1737", "note=8842"] { #expect(try await secret(harmless) == nil, "\(harmless)") }
    }

    // MARK: Words

    @Test(arguments: ["Place order $24.00", "Place order now", "Place your order for $24", "Buy now for $24", "Buy now", "Order now – €12", "Complete purchase ($24.00)"])
    func aButtonThatOrdersIsThePersonsWhateverStandsBehindIt(_ name: String) {
        #expect(BrowserClickRule.verdict(on: BrowserClickRuleTests.control(name), page: BrowserClickRuleTests.page()) == .personOnly)
    }

    @Test func applyingIsNoSearch() {
        #expect(BrowserClickRule.verdict(on: BrowserClickRuleTests.control("Search and apply"), page: BrowserClickRuleTests.page()) == .asks(.word("apply")))
        #expect(BrowserClickRule.verdict(on: BrowserClickRuleTests.control("Apply filters"), page: BrowserClickRuleTests.page()) == .harmless)
    }

    // MARK: While the person has the page

    /// A page that works with its workers is as quick as without Mference, and its messages arrive as they were when it sent them.
    @Test func messagesToWorkersAreLeftAloneWhileNothingIsHeld() async throws {
        let (page, _, site) = try await shown("<p>Here</p>", ["/echo.js": "onmessage = e => postMessage(e.data.id ?? e.data.length)"])
        let told = try await page.webView.callAsyncJavaScript("""
            const w = new Worker('/echo.js'), heard = []; let done; const all = new Promise(end => done = end);
            w.onmessage = e => { heard.push(e.data); if (heard.length === 3) done(); };
            const message = { id: 1, bytes: new ArrayBuffer(8) };
            w.postMessage(message, [message.bytes]); message.id = 2; message.bytes = new ArrayBuffer(8); w.postMessage(message, [message.bytes]); message.id = 9;
            const bytes = new Uint8Array(4e6), start = performance.now();
            w.postMessage(bytes);
            const took = performance.now() - start;
            await all;
            return [heard.join(), took];
            """, arguments: [:], in: nil, contentWorld: .page) as? [Any]
        #expect(site.all.contains { $0.path == "/echo.js" })
        #expect(told?.first as? String == "1,2,4000000")
        #expect((told?.last as? Double ?? 9_999) < 150)
    }
}
