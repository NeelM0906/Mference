import AppKit
import WebKit

/// Decides where a page may go and opens nothing else: no downloads, uploads,
/// new windows, sign-in boxes or questions of the page's own.
///
/// While Mference has the page, it stays on the sites the person allowed for
/// this chat. Any other move, by a link, a script or a redirect, is stopped and
/// kept in `stopped`, and `browser_open` with that address asks the person.
/// Forms wait for explicit approval. The person may go to any public site.
///
/// Not caught: a picture, a script's request or a frame whose public name
/// leads to this Mac or the local network. Only the main page's name is looked
/// up, and WebKit looks it up again when it connects.
@MainActor
final class BrowserNavigationGuard: NSObject {
    enum Stop: Sendable, Hashable {
        /// The page wanted to go to a site nobody allowed yet.
        case newSite(URL)
        case refused(BrowserAddressRule.Refusal)
        case download, upload, newWindow
        /// The page sent a form by itself.
        case form
        /// "Are you sure?" from the page itself. Only the person answers it.
        case question(String)
        /// The page said something and asked nothing.
        case said(String)
        case signInBox
        /// The site did not answer, or not safely.
        case failed(String)
    }

    let rule: BrowserAddressRule
    private let sends: BrowserSendGuard?
    /// Sites `browser_open` was allowed to open in this chat.
    private(set) var allowedSites: Set<String> = []
    /// What was stopped since the last action, oldest first.
    private(set) var stopped: [Stop] = []
    /// The sites whose words or addresses `stopped` holds. Nil for a page of no site.
    private(set) var saidBy: Set<String?> = []
    /// The sites that can have named the next address: the page's, and those its move has gone through since.
    private var movedThrough: Set<String?> = []
    /// The page that is there now. The web view gives the next one's address
    /// while that is still on its way.
    private(set) var page: URL?
    /// How many pages have come, so an address that did not open is known.
    private(set) var pageCount = 0
    /// The person has the page: they may go to any public site, send forms,
    /// and answer what the page asks.
    var personHasPage = false { didSet { if !personHasPage { closeBoxes() } } }
    /// The person sent a form that has not arrived yet: where the site's answer to it leads is still theirs.
    private var isPersonsForm = false
    /// `browser_back` is under way. Otherwise no page moves in the history while Mference has it: that could lead back to one the person left.
    var mayGoBack = false
    /// A page can ask for the same thing without end.
    static let maxStopped = 20, maxLookUps = 4
    private var lookUps = 0
    /// Counts the moves of the main page: only the newest may go on.
    private var newestMove = 0
    /// Puts a page's box on its window and tells whether the person pressed OK.
    var show: @MainActor (NSAlert, NSWindow, @escaping @MainActor (Bool) -> Void) -> Void = { box, window, pressed in
        box.beginSheetModal(for: window) { pressed($0 == .alertFirstButtonReturn) }
    }
    /// The page's boxes that are up, with the answer each still owes, and how many it has shown since it was opened.
    private var openBoxes: [ObjectIdentifier: (box: NSAlert, answer: @MainActor (Bool) -> Void)] = [:], boxCount = 0
    /// The person made this page stop asking.
    private var isSilenced = false

    init(rule: BrowserAddressRule, sends: BrowserSendGuard? = nil) {
        self.rule = rule
        self.sends = sends
    }

    /// The delegate never hears about a picture, a script's request or a style
    /// sheet. This keeps them off this Mac and the local network, wherever an
    /// address says so itself. Throws when the rules cannot be compiled: a
    /// browser without them must not open.
    func install(in configuration: WKWebViewConfiguration, rules store: WKContentRuleListStore) async throws {
        // "window.open" without a press would replace the page the person is on.
        configuration.preferences.javaScriptCanOpenWindowsAutomatically = false
        guard !rule.isForPagesOnThisMac else { return }
        guard let local = try await store.compileContentRuleList(forIdentifier: "MferenceLocal", encodedContentRuleList: BrowserAddressRule.localRules) else {
            throw BrowserPageError.unreadable
        }
        configuration.userContentController.add(local)
    }

    func allow(_ url: URL) { BrowserSite.allowed(by: url).map { _ = allowedSites.insert($0) } }
    func isAllowed(_ url: URL?) -> Bool { BrowserSite.allowed(by: url).map(allowedSites.contains) ?? false }
    func beginAction() { (stopped, saidBy, mayGoBack) = ([], [], false) }

    /// No move that has begun goes on: after Stop nothing new opens.
    func endMoves() { newestMove += 1 }

    /// Nil when the main page may go to `url`. `wasPersons` is who had the page
    /// when the move began. Taking over is no permission for an earlier move,
    /// and one the person began does not take Mference to a new site with it.
    private func refusal(moving url: URL, wasPersons: Bool) async -> Stop? {
        do throws(BrowserAddressRule.Refusal) { try await rule.check(url) } catch { return .refused(error) }
        return (wasPersons && personHasPage) || isAllowed(url) ? nil : .newSite(url)
    }
}

extension BrowserNavigationGuard: WKNavigationDelegate, WKUIDelegate {
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        guard !action.shouldPerformDownload else { return stop(.download, decisionHandler) }
        guard let url = action.request.url else { return decisionHandler(.cancel) }
        let isGet = (action.request.httpMethod?.uppercased() ?? "GET") == "GET"
        // Also one that only asks for a page: what is in its fields goes with it.
        let isForm = !isGet || [.formSubmitted, .formResubmitted].contains(action.navigationType)
        guard let frame = action.targetFrame else {
            // A new window never opens. The person's link meant for one opens here instead (`createWebViewWith`).
            return personHasPage && isGet ? decisionHandler(.allow) : stop(.newWindow, decisionHandler)
        }
        guard frame.isMainFrame else {
            // Frames a page writes itself have no address of their own. One that stays closed is nothing the page around it did.
            let isWritten = ["about", "blob", "data"].contains(url.scheme?.lowercased())
            return decisionHandler((isWritten || rule.refusal(for: url) == nil) && (personHasPage || !isForm) ? .allow : .cancel)
        }
        // A page may show nothing, never a script or a file.
        if url.absoluteString == "about:blank" { return decisionHandler(.allow) }
        let wasPersons = personHasPage
        if action.navigationType == .backForward, !wasPersons {
            guard mayGoBack else { return decisionHandler(.cancel) }
            mayGoBack = false
        }
        let needsApproval = (!wasPersons || sends?.isHolding == true) && isForm && !(isGet && isPersonsForm)
        guard !needsApproval || sends?.isHolding == true else { return stop(.form, decisionHandler) }
        isPersonsForm = wasPersons && isForm && !needsApproval
        let from = page, method = action.request.httpMethod?.uppercased() ?? "GET"
        let body = isGet ? "" : action.request.httpBody.flatMap { String(data: $0, encoding: .utf8) }

        newestMove += 1
        // Another page can come while the name is looked up.
        let move = newestMove, namedBy = movedThrough
        Task { [self] in
            // A page that moves to one new name after another must not keep every look-up of the app busy. The last move wins.
            while lookUps >= Self.maxLookUps, move == newestMove { try? await Task.sleep(for: .milliseconds(50)) }
            guard move == newestMove else { return decisionHandler(.cancel) }
            lookUps += 1
            let refusal = await refusal(moving: url, wasPersons: wasPersons)
            lookUps -= 1
            guard move == newestMove else { return decisionHandler(.cancel) }
            if let refusal {
                isPersonsForm = false
                if case .newSite = refusal { saidBy.formUnion(namedBy) }
                return stop(refusal, decisionHandler)
            }
            if needsApproval {
                // The check may have waited for DNS. Taking over never releases an old send.
                guard let sends, sends.isHolding, !personHasPage, body != nil else { return stop(.form, decisionHandler) }
                sends.offer(.form, method: method, address: url.absoluteString, body: body, from: from) { [weak self] allowed in
                    guard let self, allowed, move == self.newestMove else { return decisionHandler(.cancel) }
                    self.movedThrough.insert(BrowserSite.allowed(by: url))
                    decisionHandler(.allow)
                }
            } else {
                movedThrough.insert(BrowserSite.allowed(by: url))
                decisionHandler(.allow)
            }
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse,
                 decisionHandler: @escaping @MainActor @Sendable (WKNavigationResponsePolicy) -> Void) {
        let disposition = (response.response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Disposition")?.lowercased() ?? ""
        guard response.canShowMIMEType, !disposition.hasPrefix("attachment") else {
            note(.download)
            isPersonsForm = false
            return decisionHandler(.cancel)
        }
        decisionHandler(.allow)
    }

    private func stop(_ reason: Stop, _ decide: (WKNavigationActionPolicy) -> Void) {
        note(reason)
        decide(.cancel)
    }

    private func note(_ reason: Stop) {
        if stopped.count >= Self.maxStopped {
            // What a page says never pushes out where it wanted to go.
            func isWords(_ one: Stop) -> Bool { switch one { case .question, .said: true; default: false } }
            guard !isWords(reason), let oldest = stopped.firstIndex(where: isWords) else { return }
            stopped.remove(at: oldest)
        }
        stopped.append(reason)
    }

    /// Notes what the page said, for the next answer. A page's text can be of
    /// any length, so it is cut before anything looks at it.
    func heard(_ message: String, isQuestion: Bool) {
        let line = Self.line(message)
        saidBy.insert(BrowserSite.allowed(by: page))
        note(isQuestion ? .question(line) : .said(line))
    }

    private static func line(_ message: String) -> String { ToolPresentation.line(String(String.UnicodeScalarView(message.unicodeScalars.prefix(2_000))), limit: 300) }

    func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
        // A page that loads itself again stays silenced.
        if webView.url?.absoluteString.withoutFragment != page?.absoluteString.withoutFragment { (boxCount, isSilenced) = (0, false) }
        page = webView.url
        movedThrough = [BrowserSite.allowed(by: page)]
        pageCount += 1
        isPersonsForm = false
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: any Error) {
        isPersonsForm = false
        let error = error as NSError
        // Not failures: a move this guard stopped, and one replaced by the next.
        let isOwn = (error.domain == "WebKitErrorDomain" && error.code == 102) || (error.domain == NSURLErrorDomain && error.code == NSURLErrorCancelled)
        if !isOwn { note(.failed(ToolPresentation.line(error.localizedDescription))) }
    }

    /// A name and password for the whole site: never Mference's to give, and a
    /// box the person could not tell from the page's own. Everything else is
    /// WebKit's own check of the site's certificate.
    func webView(_ webView: WKWebView, didReceive challenge: URLAuthenticationChallenge,
                 completionHandler: @escaping @MainActor @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard challenge.protectionSpace.authenticationMethod != NSURLAuthenticationMethodServerTrust else { return completionHandler(.performDefaultHandling, nil) }
        note(.signInBox)
        completionHandler(.cancelAuthenticationChallenge, nil)
    }

    /// One window: what the person's press meant for a new one opens here, by the same rules.
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for action: WKNavigationAction,
                 windowFeatures: WKWindowFeatures) -> WKWebView? {
        if personHasPage, let url = action.request.url, ["https", "http"].contains(url.scheme?.lowercased()) { webView.load(URLRequest(url: url)) } else { note(.newWindow) }
        return nil
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor @Sendable ([URL]?) -> Void) {
        note(.upload)
        completionHandler(nil)
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin, initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping @MainActor @Sendable (WKPermissionDecision) -> Void) { decisionHandler(.deny) }

    // MARK: What a page asks

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor @Sendable () -> Void) {
        ask(webView, message, frame, mayCancel: false) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor @Sendable (Bool) -> Void) {
        ask(webView, message, frame, mayCancel: true, completionHandler)
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor @Sendable (String?) -> Void) {
        if let answer = sends?.answer(prompt: prompt) { return completionHandler(answer) }
        heard(prompt, isQuestion: true)
        completionHandler(nil)
    }

    /// "Are you sure?" is a question only the person answers. While Mference
    /// has the page it is answered with no at once: a page that waits for an
    /// answer stands still, and so would everything after it.
    private func ask(_ webView: WKWebView, _ message: String, _ frame: WKFrameInfo, mayCancel: Bool, _ answer: @escaping @MainActor @Sendable (Bool) -> Void) {
        guard personHasPage, let window = webView.window, window.isVisible || rule.isForPagesOnThisMac else {
            heard(message, isQuestion: mayCancel)
            return answer(false)
        }
        guard !isSilenced else { return answer(false) }
        boxCount += 1
        let alert = NSAlert()
        // Whose words these are, so a page cannot speak for Mference, nor an advertisement for the page around it.
        // Not the web view's address: that one is already the next page's while it loads.
        let origin = frame.securityOrigin
        alert.messageText = "\(URL(string: "\(origin.protocol)://\(origin.host)").flatMap(BrowserSite.name) ?? "The page") says"
        alert.informativeText = Self.line(message)
        alert.addButton(withTitle: "OK")
        if mayCancel { alert.addButton(withTitle: "Cancel") }
        if boxCount > 1 {
            alert.showsSuppressionButton = true
            alert.suppressionButton?.title = "Don’t let this page ask again"
        }
        // A page that waits for an answer stands still: when its window goes, that is a no.
        let closing = NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: window, queue: nil) { [weak self] _ in
            MainActor.assumeIsolated { self?.closeBoxes() }
        }
        openBoxes[ObjectIdentifier(alert)] = (alert, { isYes in
            NotificationCenter.default.removeObserver(closing)
            answer(isYes)
        })
        show(alert, window) { [weak self] isYes in self?.close(alert, isYes: isYes) }
    }

    /// Answers the page once, whoever ends the box first.
    private func close(_ box: NSAlert, isYes: Bool) {
        guard let open = openBoxes.removeValue(forKey: ObjectIdentifier(box)) else { return }
        if box.suppressionButton?.state == .on { isSilenced = true }
        open.answer(isYes)
    }

    /// Answers every box that is still up with no.
    func closeBoxes() {
        for (box, _) in openBoxes.values {
            close(box, isYes: false)
            box.window.sheetParent?.endSheet(box.window, returnCode: .cancel)
        }
    }
}

extension BrowserNavigationGuard.Stop {
    /// For the model.
    var message: String {
        switch self {
        case .newSite(let url):
            "The page wanted to go to another site, and stays here. If the task needs that address, call browser_open with it; it asks the person."
                + Self.fenced(Self.siteAndPath(url), limit: 500) + (Self.siteAndPath(url) == url.absoluteString ? "" : "\nThe rest of the address was left out: it can hold a sign-in.")
        // Its name is the page's to choose.
        case .refused(.notFound): "The page wanted to go to a site that does not exist."
        case .refused(let refusal): refusal.message
        case .download: "The page started a download. Mference's browser never downloads."
        case .upload: "The page asked for a file. Mference's browser never gives one."
        case .newWindow: "The page tried to open a new window, which stays closed."
        case .form: "The page tried to send a form by itself. It was not sent. \(BrowserTools.askThem)"
        case .question(let text): "The page asked a question and was told no. Only the person answers it. \(BrowserTools.askThem)" + Self.fenced(text, limit: 200)
        case .said(let text): "The page put up a message." + Self.fenced(text, limit: 200)
        case .signInBox: "The site asks for a name and password before it opens, which Mference's browser never gives."
        case .failed(let reason): "The page did not open: \(reason)"
        }
    }

    /// The rest can hold a sign-in, or a copy of what the person typed.
    private static func siteAndPath(_ url: URL) -> String {
        guard var parts = URLComponents(url: url, resolvingAgainstBaseURL: true) else { return url.host() ?? "" }
        (parts.query, parts.fragment, parts.user, parts.password) = (nil, nil, nil, nil)
        return parts.string ?? url.host() ?? ""
    }

    /// What the page wrote, an address it chose too, stands inside the
    /// untrusted-content markers like the page's text.
    private static func fenced(_ text: String, limit: Int) -> String {
        let markers = WebToolbox.markers()
        return "\n\(markers.start)\n\(WebToolbox.neutralize(ToolPresentation.line(text, limit: limit)))\n\(markers.end)"
    }
}

extension String {
    /// An address without the place on its page.
    var withoutFragment: Substring { prefix { $0 != "#" } }
}
