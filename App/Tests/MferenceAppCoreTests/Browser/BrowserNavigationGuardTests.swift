import AppKit
import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// Where a page may go, and what it may ask. "127.0.0.1" and "localhost" are
/// two sites here, both on this Mac.
@MainActor
@Suite(.serialized) struct BrowserNavigationGuardTests {
    /// The shipped rule refuses this Mac (`theShippedRuleOpensOnlyPublicSites`), so tests bring their own.
    nonisolated static let here = rule { _ in }

    nonisolated static func rule(_ wait: @escaping @Sendable (String) async -> Void) -> BrowserAddressRule {
        BrowserAddressRule(isAllowedHost: { ["127.0.0.1", "localhost"].contains($0) }, resolve: { await wait($0); return [IPAddress("127.0.0.1")!] }, isForPagesOnThisMac: true)
    }

    /// A page behind the real guard, on a site the person allowed.
    @MainActor final class Browser {
        let guardian: BrowserNavigationGuard, webView: WKWebView, site: LoopbackSite
        private let store = FileManager.default.temporaryDirectory.appending(path: "browser-rules-\(UUID().uuidString)")

        init(_ pages: [String: String] = [:], delays: [String: Double] = [:], rule: BrowserAddressRule = here) async throws {
            site = try await LoopbackSite(pages.merging(["/page": "<p>Here</p>"]) { given, _ in given }, delays: delays)
            guardian = BrowserNavigationGuard(rule: rule)
            try FileManager.default.createDirectory(at: store, withIntermediateDirectories: true)
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            try await guardian.install(in: configuration, rules: try #require(WKContentRuleListStore(url: store)))
            webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 800, height: 600), configuration: configuration)
            (webView.navigationDelegate, webView.uiDelegate) = (guardian, guardian)
            guardian.allow(URL(string: site.address("/"))!)
            try await open("/page")
        }

        deinit { try? FileManager.default.removeItem(at: store) }

        func open(_ path: String, host: String = "127.0.0.1") async throws {
            webView.load(URLRequest(url: URL(string: site.address(path, host: host))!))
            #expect(await eventually { self.webView.url?.path == path && !self.webView.isLoading })
        }

        func asPage(_ script: String) async throws { _ = try? await webView.callAsyncJavaScript(script, arguments: [:], in: nil, contentWorld: .page) }
        /// Without waiting for its end: a page stands still while its box is up.
        func start(_ script: String) { webView.evaluateJavaScript(script) { _, _ in } }
        func other(_ path: String) -> String { site.address(path, host: "localhost") }
    }

    // MARK: Addresses

    @Test func theShippedRuleOpensOnlyPublicSites() async {
        let rule = BrowserAddressRule.shipped
        #expect(!rule.isForPagesOnThisMac)
        let refused: [(String, BrowserAddressRule.Refusal)] = [
            ("file:///etc/passwd", .notAWebPage), ("javascript:alert(1)", .notAWebPage), ("data:text/html,x", .notAWebPage), ("about:blank", .notAWebPage), ("mailto:a@b.c", .notAWebPage),
            ("https://bank.example@evil.example/", .hidesItsSite), ("https://a:b@evil.example/", .hidesItsSite),
            ("http://localhost/", .notPublic), ("http://127.0.0.1:8080/", .notPublic), ("http://192.168.1.1/", .notPublic), ("http://10.0.0.8/", .notPublic),
            ("http://169.254.169.254/latest", .notPublic), ("http://[::1]/", .notPublic), ("http://printer.local/", .notPublic),
            ("https://doordash.com/", .notWithTheAgent("doordash.com")), ("https://www.DoorDash.com./store", .notWithTheAgent("doordash.com")),
            ("https://smile.amazon.com/", .notWithTheAgent("amazon.com")), ("http://shop.example/", .notEncrypted),
            ("https://shop.example/?q=" + String(repeating: "a", count: 40_000), .tooLong),
        ]
        for (address, refusal) in refused { #expect(rule.refusal(for: URL(string: address)!) == refusal, "\(address.prefix(80))") }
        for address in ["https://shop.example/", "https://93.184.215.14/", "https://notdoordash.com/", "https://amazon.com.shop.example/"] {
            #expect(rule.refusal(for: URL(string: address)!) == nil, "\(address)")
        }
    }

    /// A public name can lead to an address that is not.
    @Test func aNameThatLeadsHomeIsNotPublic() async {
        func check(_ addresses: [String]) async -> BrowserAddressRule.Refusal? {
            let rule = BrowserAddressRule(isAllowedHost: HostPolicy.isAllowedHost, resolve: { _ in addresses.compactMap { IPAddress($0) } })
            do throws(BrowserAddressRule.Refusal) { try await rule.check(URL(string: "https://shop.example/")!); return nil } catch { return error }
        }
        #expect(await check(["93.184.215.14"]) == nil)
        #expect(await check(["93.184.215.14", "192.168.1.1"]) == .notPublic)
        #expect(await check(["127.0.0.1"]) == .notPublic)
        #expect(await check([]) == .notFound("shop.example"))
    }

    /// The rules for pictures and scripts, and the one for pages, agree on what is not public.
    @Test func theRulesKnowEveryAddressThatIsNotPublic() throws {
        struct Rule: Decodable { struct Trigger: Decodable { var filter: String; enum CodingKeys: String, CodingKey { case filter = "url-filter" } }; var trigger: Trigger }
        let filters = try JSONDecoder().decode([Rule].self, from: Data(BrowserAddressRule.localRules.utf8)).map { try NSRegularExpression(pattern: $0.trigger.filter, options: .caseInsensitive) }
        func isBlocked(_ address: String) -> Bool { filters.contains { $0.firstMatch(in: address, range: NSRange(location: 0, length: address.utf16.count)) != nil } }
        let local = ["localhost", "a.localhost", "printer", "nas.lan", "wiki.corp", "db.internal", "box.home", "tv.home.arpa", "mac.local", "x.localdomain", "a.intranet", "a.private", "[::1]", "[fe80::1]",
                     "0.0.0.0", "10.1.2.3", "100.64.0.7", "100.99.1.1", "100.127.255.254", "127.0.0.1", "169.254.169.254", "172.16.0.1", "172.31.9.9", "192.0.0.8", "192.0.2.1", "192.88.99.1", "192.168.1.1",
                     "198.18.0.1", "198.19.3.3", "198.51.100.4", "203.0.113.9", "224.0.0.251", "239.255.255.250", "240.0.0.1", "255.255.255.255"]
        for host in local {
            #expect(!HostPolicy.isAllowedHost(host), "\(host)")
            for address in ["http://\(host)/x", "https://\(host):8443/x", "wss://\(host)/", "http://a@\(host)/"] { #expect(isBlocked(address), "\(address)") }
        }
        for host in ["shop.example", "www.localhost.example", "lan.example", "100.63.1.1", "100.128.0.1", "172.15.0.1", "172.32.0.1", "192.0.1.1", "198.17.1.1", "198.20.1.1", "223.1.1.1", "8.8.8.8", "a.homes"] {
            #expect(HostPolicy.isAllowedHost(host), "\(host)")
            #expect(!isBlocked("https://\(host)/x") && !isBlocked("https://\(host):8443/localhost/10.0.0.1/"), "\(host)")
        }
    }

    /// Pictures and scripts never reach the delegate: the rules keep them away from this Mac.
    @Test func aPageReachesNothingOnThisMac() async throws {
        let store = FileManager.default.temporaryDirectory.appending(path: "browser-rules-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: store, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: store) }
        let site = try await LoopbackSite([:]), rules = try #require(WKContentRuleListStore(url: store))
        for isShipped in [false, true] {
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            try await BrowserNavigationGuard(rule: isShipped ? .shipped : Self.here).install(in: configuration, rules: rules)
            let page = WKWebView(frame: CGRect(x: 0, y: 0, width: 400, height: 300), configuration: configuration), name = isShipped ? "shipped" : "open"
            page.loadHTMLString("<img src='\(site.address("/\(name)-picture"))'><script>fetch('\(site.address("/\(name)-fetch", host: "localhost"))').catch(() => {})</script>",
                                baseURL: URL(string: "http://shop.example/"))
            if isShipped { try await Task.sleep(for: .milliseconds(700)) } else { #expect(await eventually { site.all.count == 2 }) }
        }
        #expect(Set(site.paths) == ["/open-picture", "/open-fetch"])
    }

    // MARK: Moves

    /// By link, script or redirect: the page stays, nothing is asked of
    /// the other site, and the address is there for the person's question.
    @Test(arguments: [
        "const a = document.createElement('a'); a.href = OTHER; document.body.append(a); a.click()", "location.href = OTHER",
        "document.head.innerHTML = `<meta http-equiv='refresh' content='0;url=${OTHER}'>`", "location.href = '/redirect'",
    ]) func everyMoveToANewSiteIsStoppedAndKept(_ script: String) async throws {
        let target = try await LoopbackSite([:]), address = target.address("/other", host: "localhost")
        let browser = try await Browser(["/redirect": "HTTP/1.1 302 Found\r\nLocation: \(address)\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"])
        browser.guardian.beginAction()
        try await browser.asPage("const OTHER = '\(address)'; " + script)
        #expect(await eventually { !browser.guardian.stopped.isEmpty })
        guard case .newSite(let wanted)? = browser.guardian.stopped.first else { Issue.record("\(browser.guardian.stopped)"); return }
        #expect(wanted.host() == "localhost" && wanted.path == "/other")
        #expect(browser.guardian.page?.path == "/page" && target.all.isEmpty)
    }

    @Test func aMoveOnTheSameSiteOrAnAllowedOneGoesThrough() async throws {
        let browser = try await Browser(["/next": "<p>Next</p>", "/other": "<p>Other</p>"])
        try await browser.asPage("location.href = '/next'")
        #expect(await eventually { browser.guardian.page?.path == "/next" })
        browser.guardian.allow(URL(string: browser.other("/"))!)
        try await browser.asPage("location.href = `http://localhost:${location.port}/other`")
        #expect(await eventually { browser.guardian.page?.host() == "localhost" })
        #expect(browser.guardian.stopped.isEmpty)
    }

    /// While Mference has the page, no form leaves it and no window opens.
    @Test func onlyThePersonSendsAFormOrOpensAWindow() async throws {
        let browser = try await Browser(["/sent": "<p>Sent</p>", "/other": "<p>Other</p>"])
        let send = "document.body.innerHTML = `<form method='post' action='/sent'><input name=q value=1></form>`; document.forms[0].submit()"
        browser.guardian.beginAction()
        try await browser.asPage(send)
        #expect(await eventually { browser.guardian.stopped == [.form] })
        browser.guardian.beginAction()
        try await browser.asPage("window.open('/other')")
        #expect(await eventually { browser.guardian.stopped == [.newWindow] })
        #expect(browser.site.paths == ["/page"])
        browser.guardian.personHasPage = true
        try await browser.asPage(send)
        #expect(await eventually { browser.guardian.page?.path == "/sent" })
        // What was meant for a new window opens in this one.
        try await browser.asPage("window.open('/other')")
        #expect(await eventually { browser.guardian.page?.path == "/other" })
    }

    /// Whatever way it is sent and wherever it goes, into a frame too.
    @Test(arguments: ["method='get' action='/sent'", "method='get' action='OTHER'", "method='get' action='/sent' target='inside'", "method='post' action='/sent' target='inside'"])
    func noFormLeavesThePageInMferencesTurn(_ form: String) async throws {
        let browser = try await Browser(["/sent": "<p>Sent</p>", "/frame": "<p>Frame</p>"])
        browser.guardian.allow(URL(string: browser.other("/"))!)
        let send = "document.body.innerHTML = `<iframe name='inside' src='/frame'></iframe><form \(form.replacing("OTHER", with: browser.other("/sent")))><input name=q value=1></form>`; "
            + "await new Promise(done => { document.querySelector('iframe').onload = done }); document.forms[0].submit()"
        func sent() -> [LoopbackSite.Request] { browser.site.all.filter { $0.path.hasPrefix("/sent") } }
        browser.guardian.beginAction()
        try await browser.asPage(send)
        try await Task.sleep(for: .milliseconds(400))
        #expect(sent().isEmpty && browser.guardian.page?.path == "/page")
        #expect(browser.guardian.stopped == (form.contains("inside") ? [] : [.form]))
        browser.guardian.personHasPage = true
        try await browser.asPage(send)
        #expect(await eventually { sent().count == 1 })
    }

    /// The person sent it, and the site's answer to it leads on after Hand back.
    @Test func thePersonsFormArrivesAfterHandBack() async throws {
        let browser = try await Browser(["/sent": "HTTP/1.1 303 See Other\r\nLocation: /thanks\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", "/thanks": "<p>Thanks</p>"], delays: ["/sent": 0.4])
        browser.guardian.personHasPage = true
        try await browser.asPage("document.body.innerHTML = `<form method='post' action='/sent'><input name=q value=1></form>`; document.forms[0].submit()")
        #expect(await eventually { browser.site.paths.contains("/sent") })
        browser.guardian.beginAction()
        browser.guardian.personHasPage = false
        #expect(await eventually { browser.guardian.page?.path == "/thanks" })
        #expect(browser.guardian.stopped.isEmpty)
    }

    /// One that never arrived leaves nothing open for the page's own.
    @Test(arguments: ["HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n",
                      "HTTP/1.1 200 OK\r\nContent-Disposition: attachment; filename=a.txt\r\nContent-Length: 1\r\nConnection: close\r\n\r\na", "HTTP/1.1 303 See Other\r\nLocation: https://www.amazon.com/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"])
    func aFormThatNeverArrivedOpensNothing(_ response: String) async throws {
        let browser = try await Browser(["/sent": response])
        func send(_ method: String, _ path: String) async throws {
            try await browser.asPage("document.body.innerHTML = `<form method='\(method)' action='\(path)'><input name=q value=1></form>`; document.forms[0].submit()")
        }
        browser.guardian.personHasPage = true
        try await send("post", "/sent")
        #expect(await eventually { browser.site.paths.contains("/sent") })
        try await Task.sleep(for: .milliseconds(300))
        browser.guardian.personHasPage = false
        browser.guardian.beginAction()
        try await send("get", "/own")
        #expect(await eventually { browser.guardian.stopped == [.form] })
        #expect(!browser.site.paths.contains { $0.hasPrefix("/own") })
    }

    /// What follows the path can hold a sign-in or a copy of what the person typed.
    @Test func whereThePageWantedToGoIsToldWithoutItsQuery() {
        let said = BrowserNavigationGuard.Stop.newSite(URL(string: "https://id.example/in?login_hint=alex%40example.com&state=abc123#x")!).message
        #expect(said.contains("\nhttps://id.example/in\n") && said.contains("left out") && !said.contains("alex") && !said.contains("abc123"))
        #expect(!BrowserNavigationGuard.Stop.newSite(URL(string: "https://id.example/in")!).message.contains("left out"))
    }

    /// The person may go anywhere public. The sites the owner ruled out stay closed for them here too.
    @Test func thePersonMayGoToANewSite() async throws {
        let browser = try await Browser(["/other": "<p>Other</p>"])
        browser.guardian.personHasPage = true
        try await browser.asPage("location.href = 'https://www.amazon.com/'")
        #expect(await eventually { browser.guardian.stopped == [.refused(.notWithTheAgent("amazon.com"))] })
        try await browser.asPage("location.href = `http://localhost:${location.port}/other`")
        #expect(await eventually { browser.guardian.page?.host() == "localhost" })
        #expect(!browser.guardian.allowedSites.contains("localhost"), "that is no permission for Mference")
    }

    /// Who has the page changes while a name is looked up: the move is no
    /// longer the person's, or was never theirs.
    @Test(arguments: [true, false]) func aMoveKeepsNoPermissionAcrossTheTurns(_ beganAsPersons: Bool) async throws {
        let browser = try await Browser(rule: Self.rule { if $0 == "localhost" { try? await Task.sleep(for: .milliseconds(400)) } })
        browser.guardian.personHasPage = beganAsPersons
        browser.guardian.beginAction()
        try await browser.asPage("location.href = `http://localhost:${location.port}/other`")
        browser.guardian.personHasPage = !beganAsPersons
        #expect(await eventually { browser.guardian.stopped == [.newSite(URL(string: browser.other("/other"))!)] })
        #expect(browser.site.paths == ["/page"])
    }

    // MARK: Look-ups

    /// Card fields, captchas and videos stand in frames. None of them may use up a look-up of the page's own.
    @Test func aPageWithManyFramesKeepsThemAll() async throws {
        actor Lookups {
            var hosts: [String] = []
            func record(_ host: String) { hosts.append(host) }
        }
        let lookups = Lookups()
        let frames = (0..<12).map { "<iframe src='/frame-\($0)'></iframe>" }.joined()
        let browser = try await Browser(["/many": "<p>Many</p>" + frames, "/next": "<p>Next</p>"], rule: Self.rule { await lookups.record($0) })
        // A numeric address skips the resolver. Only the two top-level pages should need it.
        browser.guardian.allow(URL(string: browser.other("/many"))!)
        try await browser.open("/many", host: "localhost")
        let expected = Set((0..<12).map { "/frame-\($0)" })
        try #require(await eventually { expected.isSubset(of: browser.site.paths) }, "\(browser.site.paths)")

        // Let WebKit start the frame requests before asking the page to leave.
        _ = try await browser.webView.evaluateJavaScript("document.querySelectorAll('iframe').forEach((frame, i) => frame.src = `/again-${i}`)")
        try #require(await eventually { browser.site.paths.contains { $0.hasPrefix("/again-") } }, "\(browser.site.paths)")
        try await browser.asPage("location.href = '/next'")
        #expect(await eventually { browser.guardian.page?.path == "/next" }, "\(browser.site.paths)")
        #expect(await lookups.hosts == ["localhost", "localhost"])
    }

    /// A page that moves to one new name after another leaves the rest of the
    /// app its look-ups, and the last move is the one that counts.
    @Test func onlyAFewNamesAreLookedUpAtOnceAndTheLastMoveWins() async throws {
        actor Count { var now = 0, most = 0; func up() { now += 1; most = max(most, now) }; func down() { now -= 1 } }
        let count = Count()
        let rule = BrowserAddressRule(isAllowedHost: { _ in true }, resolve: { host in
            guard host.hasPrefix("n") else { return [IPAddress("127.0.0.1")!] }
            await count.up(); try? await Task.sleep(for: .milliseconds(600)); await count.down()
            return []
        }, isForPagesOnThisMac: true)
        let browser = try await Browser(["/last": "<p>Last</p>"], rule: rule)
        for i in 0..<20 { try await browser.asPage("location.href = 'http://n\(i).example/'") }
        try await browser.asPage("location.href = '/last'")
        #expect(await eventually { browser.guardian.page?.path == "/last" })
        let most = await count.most
        #expect(most >= 2 && most <= BrowserNavigationGuard.maxLookUps, "\(most)")
    }

    // MARK: What a browser would also do

    @Test func downloadsUploadsAndSignInBoxesAreRefused() async throws {
        let file = "HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Disposition: attachment; filename=a.zip\r\nContent-Length: 2\r\nConnection: close\r\n\r\nPK"
        let box = "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Basic realm=\"Mference password\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        let browser = try await Browser(["/page": "<a id='save' download href='/page'>Save</a><input type='file'>", "/file": file, "/box": box])
        for (script, reason) in [("document.getElementById('save').click()", BrowserNavigationGuard.Stop.download), ("location.href = '/file'", .download),
                                 ("document.querySelector('input').click()", .upload), ("location.href = '/box'", .signInBox)] {
            browser.guardian.beginAction()
            try await browser.asPage(script)
            #expect(await eventually { browser.guardian.stopped == [reason] }, "\(script): \(browser.guardian.stopped)")
        }
    }

    /// A page that asks gets "no" at once and goes on; only the person says yes.
    @Test func aPagesOwnQuestionsAreAnsweredWithNo() async throws {
        let browser = try await Browser()
        browser.guardian.beginAction()
        let answers = try await browser.webView.callAsyncJavaScript("alert('hi'); return [confirm('Delete everything?'), prompt('Your name?')]", arguments: [:], in: nil, contentWorld: .page) as? [Any]
        #expect(answers?.first as? Bool == false && answers?.last is NSNull)
        #expect(browser.guardian.stopped == [.said("hi"), .question("Delete everything?"), .question("Your name?")])
        // Boxes do not push out where the page wanted to go, nor does a text without end cost anything.
        try await browser.asPage("prompt('x y '.repeat(2000000)); for (let i = 0; i < 50; i++) confirm('again'); location.href = `http://localhost:${location.port}/other`")
        #expect(await eventually { browser.guardian.stopped.last == .newSite(URL(string: browser.other("/other"))!) })
        #expect(browser.guardian.stopped.count == BrowserNavigationGuard.maxStopped)
    }

    /// The boxes a page puts up, answered here. A real sheet would stop the
    /// run loop as it ends, and with it a test process that has no running app.
    @MainActor private final class Person {
        let window = NSWindow(contentRect: CGRect(x: -4_000, y: -4_000, width: 800, height: 600), styleMask: [.titled], backing: .buffered, defer: false)
        private(set) var up: [(box: NSAlert, pressed: @MainActor (Bool) -> Void)] = []

        init(at browser: Browser) {
            window.isReleasedWhenClosed = false
            window.contentView = browser.webView
            browser.guardian.show = { [weak self] box, _, pressed in self?.up.append((box, pressed)) }
            browser.guardian.personHasPage = true
        }

        func press(ok: Bool, silencing: Bool = false) {
            guard !up.isEmpty else { return }
            let (box, pressed) = up.removeFirst()
            if silencing { box.suppressionButton?.state = .on }
            pressed(ok)
        }
    }

    /// The person answers. Hand back, or the window closing, answers no.
    @Test(arguments: ["yes", "no", "hand back", "close"]) func thePersonAnswersWhatThePageAsks(_ way: String) async throws {
        let browser = try await Browser(), person = Person(at: browser)
        browser.start("document.title = String(confirm('Leave the shop?'))")
        #expect(await eventually { person.up.count == 1 })
        #expect(person.up.first?.box.messageText == "127.0.0.1 says" && person.up.first?.box.informativeText == "Leave the shop?")
        switch way {
        case "hand back": browser.guardian.personHasPage = false
        case "close": person.window.close()
        default: person.press(ok: way == "yes")
        }
        #expect(await eventually { browser.webView.title == String(way == "yes") })
    }

    /// From the second box on the person can make the page stop, also one that loads itself again.
    @Test func aPageThatAsksWithoutEndCanBeSilenced() async throws {
        let browser = try await Browser(["/again": "<script>alert('one'); alert('two'); document.title = 'through'</script>"]), person = Person(at: browser)
        browser.webView.load(URLRequest(url: URL(string: browser.site.address("/again"))!))
        #expect(await eventually { person.up.count == 1 })
        #expect(person.up.first?.box.showsSuppressionButton == false)
        person.press(ok: true)
        #expect(await eventually { person.up.first?.box.showsSuppressionButton == true })
        person.press(ok: true, silencing: true)
        #expect(await eventually { browser.webView.title == "through" })
        browser.start("document.title = ''; location.reload()")
        #expect(await eventually { browser.guardian.pageCount == 3 && browser.webView.title == "through" })
        #expect(person.up.isEmpty)
        // Another page may ask again.
        try await browser.open("/page")
        browser.start("alert('hello')")
        #expect(await eventually { person.up.first?.box.informativeText == "hello" })
        person.press(ok: true)
    }
}

/// Polls a condition for up to ten seconds.
@MainActor
func eventually(_ condition: () -> Bool) async -> Bool { await eventuallyAsync { condition() } }
