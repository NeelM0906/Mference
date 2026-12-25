import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// A page made in the test. Nothing here touches the network: pages are
/// strings, frames of "other sites" come from memory, and the web store is a
/// temporary one. No page uses WebCrypto: WebKit would leave a keychain item.
@MainActor
final class BrowserTestPage: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    /// Frames of the other site that were asked for and answered.
    var framesServed: Int { frames.served }
    private let frames = FrameSource()
    private var loaded: CheckedContinuation<Void, any Error>?

    init(size: CGSize = CGSize(width: 1000, height: 800)) {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        BrowserPageReader.install(in: configuration.userContentController)
        configuration.setURLSchemeHandler(frames, forURLScheme: "othersite")
        webView = WKWebView(frame: CGRect(origin: .zero, size: size), configuration: configuration)
        super.init()
        webView.navigationDelegate = self
    }

    static func showing(_ body: String, at address: String = "http://shop.example/kettles") async throws -> BrowserTestPage {
        let page = BrowserTestPage()
        try await page.show(body, at: address)
        return page
    }

    func show(_ body: String, at address: String = "http://shop.example/kettles") async throws {
        try await withCheckedThrowingContinuation { continuation in
            loaded = continuation
            webView.loadHTMLString("<!doctype html><title>Kettles</title><body>\(body)</body>", baseURL: URL(string: address))
        }
    }

    /// Another page body in the same document, much faster than a new page.
    func replaceBody(_ html: String) async throws {
        _ = try await webView.callAsyncJavaScript("document.body.innerHTML = html; scrollTo(0, 0)", arguments: ["html": html], in: nil, contentWorld: .page)
    }

    /// Runs a script as the page itself would.
    @discardableResult
    func asPage(_ script: String) async throws -> Any? {
        try await webView.callAsyncJavaScript(script, arguments: [:], in: nil, contentWorld: .page)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { end(.success(())) }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: any Error) { end(.failure(error)) }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: any Error) {
        end(.failure(error))
    }

    private func end(_ result: Result<Void, any Error>) {
        loaded?.resume(with: result)
        loaded = nil
    }
}

/// Serves "othersite://name/" from memory: a frame of another site.
@MainActor
private final class FrameSource: NSObject, WKURLSchemeHandler {
    private(set) var served = 0

    func webView(_ webView: WKWebView, start task: any WKURLSchemeTask) {
        let html = Data("<!doctype html><button>Pay from the other site</button>".utf8)
        let url = task.request.url!
        task.didReceive(URLResponse(url: url, mimeType: "text/html", expectedContentLength: html.count, textEncodingName: "utf-8"))
        task.didReceive(html)
        task.didFinish()
        served += 1
    }

    func webView(_ webView: WKWebView, stop task: any WKURLSchemeTask) {}
}
