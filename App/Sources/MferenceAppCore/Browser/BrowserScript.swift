import Foundation
import WebKit

/// Why a page could not be read or acted on, in words for the model.
enum BrowserPageError: Error, Sendable, Hashable {
    /// The page did not answer in time (a busy script, or one that waits for the person).
    case notResponding
    /// The page closed, moved on or is not something a script can read.
    case unreadable
    /// It went on to another site while it was being read.
    case moving

    var message: String {
        switch self {
        case .notResponding: "The page is not responding."
        case .unreadable: "The page could not be read. It may have closed or moved on."
        case .moving: "The page was still moving. Call browser_read."
        }
    }
}

/// Runs Mference's own scripts inside a page.
@MainActor
enum BrowserScript {
    /// Mference's own script world. A page shares its document with it but
    /// can neither see nor change the scripts, values and built-ins in it.
    static let world = WKContentWorld.world(name: "Mference")

    /// Runs `source` as the body of a function and returns the text it
    /// returns. A page can keep its script process busy for ever, so this
    /// gives up after `limit`, and at once when the task is cancelled; the
    /// script itself cannot be stopped and its late answer is dropped.
    static func run(_ source: String, arguments: [String: Any] = [:], in webView: WKWebView,
                    limit: Duration = .seconds(10)) async throws -> String {
        try Task.checkCancellation()
        let answer = Answer()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                answer.continuation = continuation
                // Cancelled before there was anything to end.
                if Task.isCancelled { return answer.finish(.failure(CancellationError())) }
                answer.timer = Task {
                    try? await Task.sleep(for: limit)
                    if !Task.isCancelled { answer.finish(.failure(BrowserPageError.notResponding)) }
                }
                webView.callAsyncJavaScript(source, arguments: arguments, in: nil, in: world) { result in
                    // The error's own text can quote the page, so it goes no further.
                    let text = (try? result.get()) as? String
                    answer.finish(text.map { .success($0) } ?? .failure(BrowserPageError.unreadable))
                }
            }
        } onCancel: {
            Task { @MainActor in answer.finish(.failure(CancellationError())) }
        }
    }

    /// Whichever comes first: the page's answer, the time limit or a cancel.
    @MainActor private final class Answer {
        var continuation: CheckedContinuation<String, any Error>?
        var timer: Task<Void, Never>?

        func finish(_ result: Result<String, any Error>) {
            timer?.cancel()
            continuation?.resume(with: result)
            continuation = nil
        }
    }
}
