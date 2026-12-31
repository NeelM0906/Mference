import Foundation
import WebKit

/// Something a page tried to send after Mference acted on it.
struct BrowserSend: Sendable, Hashable, Identifiable {
    /// How the page tried. Only a form and a request carry something to a
    /// server the person can judge; the rest never asks.
    enum Route: String, Sendable, Hashable {
        case form, request, socket, beacon, worker, refused
    }

    let id: Int
    var route: Route
    var method: String
    var address: String
    /// As it would be sent, up to `BrowserSendGuard.maxBody` characters.
    var body: String
    /// The rest of a body longer than that.
    var charactersLeftOut: Int
    /// Goes to the site the page is on.
    var isOwnSite: Bool
}

/// Holds what a page sends once Mference has acted on it, so nothing goes to a
/// site the person has not seen.
///
/// Each send to the page's own site waits and becomes a question of its own; a
/// yes is for that send and no later one. What goes elsewhere, background
/// reports and what cannot be shown (a file) are dropped and counted. While
/// the person has the page (`isHolding` false) everything passes.
///
/// What it cannot hold: a request that only reads (GET), also one made by a
/// script or a picture, so a page can carry text out in an address.
@MainActor
final class BrowserSendGuard: NSObject {
    static let maxBody = 20_000
    static let maxWaiting = 5
    /// Dropped sends listed.
    static let maxListed = 100
    /// Asked by the page right before Mference acts on it.
    let permit = BrowserPermit()

    /// Set before Mference's first action on a page.
    private(set) var isHolding = false
    /// Waiting for the person, oldest first.
    private(set) var waiting: [BrowserSend] = []
    /// Dropped without a question since the last action: the first ones, and how many in all.
    private(set) var dropped: [BrowserSend] = []
    private(set) var droppedCount = 0
    /// Let through since the last action, because the person said yes.
    private(set) var passedCount = 0 { didSet { passedInAll += max(0, passedCount - oldValue) } }
    /// The same since the browser opened: a call that ends in the middle still has to say whether something left.
    private(set) var passedInAll = 0

    private var replies: [Int: @MainActor (Bool) -> Void] = [:]

    private var nextID = 1
    private var isClosed = false
    /// What the person has just been shown and approved; see `expect(_:)`.
    private var expected: BrowserFormContent?
    /// Marks Mference's own prompts from the page script.
    private let secret = UUID().uuidString

    // MARK: The agent's side

    /// Holds from here on. Called before every action; what an earlier action
    /// left waiting is refused, because its question is out of date.
    func beginAction() {
        refuseWaiting()
        (dropped, droppedCount, passedCount) = ([], 0, 0)
        expected = nil
        isHolding = true
    }

    /// The person approved a press and saw `content`: the send it causes
    /// passes once if it holds nothing else. Nil ends that: what comes later
    /// asks again.
    func expect(_ content: BrowserFormContent?) { expected = content }

    /// The person's answer to a waiting send. False when it is no longer there.
    @discardableResult
    func answer(_ id: Int, approved: Bool) -> Bool {
        guard let index = waiting.firstIndex(where: { $0.id == id }) else { return false }
        let waitingSend = waiting.remove(at: index)
        let canSend = approved && waitingSend.charactersLeftOut == 0
        if canSend { passedCount += 1 }
        replies.removeValue(forKey: id)?(canSend)
        return !approved || canSend
    }

    /// The browser closes: nothing leaves any more, now or later.
    func close() {
        isClosed = true
        refuseWaiting()
    }

    /// The person has the page: nothing more is held.
    /// What was waiting is refused, not sent.
    func stopHolding() {
        refuseWaiting()
        expected = nil
        isHolding = false
    }

    private func refuseWaiting() {
        waiting = []
        let open = Array(replies.values)
        replies = [:]
        open.forEach { $0(false) }
    }

    // MARK: The page's side

    private func drop(_ send: BrowserSend) {
        droppedCount += 1
        if dropped.count < Self.maxListed { dropped.append(send) }
    }

    /// Every send the page script or the navigation guard meets. `body` is nil
    /// when it is no text that could be shown; `leftOut` counts what the page
    /// script has already cut off the address and body.
    func offer(_ route: BrowserSend.Route, method: String, address: String, body: String?, leftOut: Int = 0, from page: URL?,
               reply: @escaping @MainActor (Bool) -> Void) {
        guard !isClosed else { return reply(false) }
        guard isHolding else { return reply(true) }
        let isReadable = body != nil, body = body ?? ""
        let send = BrowserSend(id: nextID, route: route, method: method, address: address, body: String(body.prefix(Self.maxBody)),
                               charactersLeftOut: leftOut + max(0, body.count - Self.maxBody),
                               isOwnSite: BrowserSite.isSame(URL(string: address), page))
        let mayAsk = isReadable && send.isOwnSite && (route == .form || route == .request || route == .socket)
        // A related host can ask, but cannot use an approval for this page.
        // Neither can a different port or transport on the same host.
        if mayAsk, send.charactersLeftOut == 0, let expected,
           let approved = expected.address.flatMap(URL.init(string:)) ?? page, let target = URL(string: address),
           approved.scheme == target.scheme, BrowserSite.name(of: approved) == BrowserSite.name(of: target), approved.port == target.port,
           expected.covers(route, method: method, address: address, body: body) {
            self.expected = nil
            passedCount += 1
            return reply(true)
        }
        // One yes is for one send. The same again is a page that heard a press twice, or one that would like two for one.
        let isAgain = waiting.contains { $0.method == method && $0.address == address && $0.body == send.body && $0.charactersLeftOut == send.charactersLeftOut }
        guard mayAsk, !isAgain, waiting.count < Self.maxWaiting else {
            drop(send)
            return reply(false)
        }
        nextID += 1
        waiting.append(send)
        replies[send.id] = reply
    }
}

// MARK: WebKit

extension BrowserSendGuard: WKScriptMessageHandlerWithReply {
    /// Pings are the one way out that neither a script nor the navigation
    /// delegate sees, so they never leave, held or not.
    private static let pingRule = #"[{"trigger":{"url-filter":".*","resource-type":["ping"]},"action":{"type":"block"}}]"#

    /// Puts the hold script and the ping rule into every page of a web view
    /// made with `configuration`. Throws when the rule cannot be compiled: a
    /// browser without it must not open.
    func install(in configuration: WKWebViewConfiguration, rules store: WKContentRuleListStore) async throws {
        guard let rule = try await store.compileContentRuleList(forIdentifier: "MferencePings", encodedContentRuleList: Self.pingRule) else {
            throw BrowserPageError.unreadable
        }
        let content = configuration.userContentController
        content.add(rule)
        content.addScriptMessageHandler(self, contentWorld: .page, name: "mferenceSend")
        content.addUserScript(WKUserScript(source: BrowserHoldScript.source(secret: secret), injectionTime: .atDocumentStart,
                                           forMainFrameOnly: false, in: .page))
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage,
                               replyHandler: @escaping @MainActor @Sendable (Any?, String?) -> Void) {
        guard let said = message.body as? [String: Any], let kind = said["kind"] as? String, let address = said["url"] as? String else {
            return replyHandler(false, nil)
        }
        let route: BrowserSend.Route = switch kind {
        case "fetch", "xhr": .request
        case "socket": .socket
        case "beacon": .beacon
        default: .worker
        }
        // The script has cut all of it already. A page can speak here too, and its text can be of any length.
        var leftOut = min(max(0, said["left"] as? Int ?? 0), 1 << 40)
        func cut(_ text: String, _ most: Int) -> String {
            let units = text.utf16, kept = units.prefix(most)
            leftOut += units.count - kept.count
            return String(decoding: kept, as: UTF16.self)
        }
        let method = cut(said["method"] as? String ?? "", 40), to = cut(address, 8_000), body = cut(said["body"] as? String ?? "", 200_000)
        offer(route, method: method, address: to, body: said["isUnreadable"] == nil ? body : nil, leftOut: leftOut, from: message.webView?.url) {
            replyHandler($0, nil)
        }
    }

    /// Answers the hold script's own `prompt()`, which cannot wait for the
    /// person. Nil when the prompt is the page's.
    func answer(prompt: String) -> String? {
        if let may = permit.answer(prompt: prompt) { return may }
        guard prompt.hasPrefix(secret) else { return nil }
        guard isHolding else { return "1" }
        let said = (try? JSONDecoder().decode([String: String].self, from: Data(prompt.dropFirst(secret.count).utf8))) ?? [:]
        drop(BrowserSend(id: 0, route: .refused, method: said["method"] ?? "", address: said["url"] ?? "", body: "", charactersLeftOut: 0, isOwnSite: false))
        return "0"
    }
}
