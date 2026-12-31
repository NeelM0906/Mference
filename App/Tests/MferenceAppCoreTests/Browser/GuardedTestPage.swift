import Foundation
@testable import MferenceAppCore
import WebKit

/// A test page under the send guard, as the browser window will set it up:
/// the navigation delegate offers forms, the page script the rest.
@MainActor
final class GuardedTestPage: NSObject, WKNavigationDelegate, WKUIDelegate {
    let webView: WKWebView
    let sends = BrowserSendGuard()
    private var loaded: CheckedContinuation<Void, any Error>?
    private let store: URL

    /// `isGuarded` false: a plain web view, to show that something would leave.
    init(size: CGSize = CGSize(width: 1000, height: 800), isGuarded: Bool = true) async throws {
        store = FileManager.default.temporaryDirectory.appending(path: "browser-rules-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: store, withIntermediateDirectories: true)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        if isGuarded { try await sends.install(in: configuration, rules: WKContentRuleListStore(url: store)) }
        webView = WKWebView(frame: CGRect(origin: .zero, size: size), configuration: configuration)
        super.init()
        webView.navigationDelegate = self
        webView.uiDelegate = self
    }

    deinit { try? FileManager.default.removeItem(at: store) }

    func open(_ address: String) async throws {
        try await withCheckedThrowingContinuation { continuation in
            loaded = continuation
            webView.load(URLRequest(url: URL(string: address)!))
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void) {
        let method = action.request.httpMethod?.uppercased() ?? "GET"
        guard method != "GET" else { return decisionHandler(.allow) }
        // As in the browser: nothing opens a new window.
        guard action.targetFrame != nil else { return decisionHandler(.cancel) }
        sends.offer(.form, method: method, address: action.request.url?.absoluteString ?? "",
                    body: action.request.httpBody.map { String(decoding: $0, as: UTF8.self) } ?? "", from: webView.url) {
            decisionHandler($0 ? .allow : .cancel)
        }
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping @MainActor @Sendable (String?) -> Void) {
        completionHandler(sends.answer(prompt: prompt))
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { end(.success(())) }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: any Error) { end(.failure(error)) }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: any Error) { end(.failure(error)) }

    private func end(_ result: Result<Void, any Error>) {
        loaded?.resume(with: result)
        loaded = nil
    }
}
