import Foundation
import WebKit

/// Reads the page a web view shows: its controls, each with a number the
/// browser tools take, and its main text.
///
/// One per browser window, for as long as the window lives: a number is never
/// given out twice, so "press 12" can only ever mean one control, also after
/// the page changed or another opened.
///
/// What is typed in a password, code, card or ID field never leaves the page,
/// also not where the page shows a copy of it or draws it sign by sign. A copy
/// that is spelled backwards or encoded is not recognised, nor a password
/// spread over several lines. A typed field that does not say what it is, or
/// says only "Code" or "Key", tells whether it is filled in and no more.
///
/// It reads the page and same-origin frames, open shadow trees included. What
/// it cannot read: frames from other sites (named in the reading), closed
/// shadow trees, and text drawn as a picture. Text a person cannot see
/// (transparent, tiny, clipped or off the page) is left out, because that is
/// where instructions to a model hide; text in the colour of its background
/// is not recognised.
@MainActor
final class BrowserPageReader {
    static let maxControls = 150
    /// Characters of main text in one reading, like a page read with `open_page`.
    static let maxTextCharacters = 6_000

    private var nextNumber = 1

    /// Watches the secret fields from the moment a document starts, so what is
    /// typed in one stays secret also when the page shows it, or takes the
    /// field away, before the first reading. What was typed stays inside the
    /// page and goes with it. Call it once for a web view's configuration.
    static func install(in content: WKUserContentController) {
        content.addUserScript(WKUserScript(source: BrowserCommonScript.watcher, injectionTime: .atDocumentStart, forMainFrameOnly: false,
                                           in: BrowserScript.world))
    }

    func read(_ webView: WKWebView, limit: Duration = .seconds(10)) async throws -> BrowserPageReading {
        // Set aside before the page answers: a reading that is given up on may
        // still hand its numbers out inside the page.
        let first = nextNumber, reserved = first + Self.maxControls
        nextNumber = reserved
        let json = try await BrowserScript.run(BrowserReaderScript.source, arguments: [
            "first": first, "maxControls": Self.maxControls, "maxText": Self.maxTextCharacters,
        ], in: webView, limit: limit)
        guard let reading = try? JSONDecoder().decode(BrowserPageReading.self, from: Data(json.utf8)) else {
            throw BrowserPageError.unreadable
        }
        if nextNumber == reserved { nextNumber = first + reading.controls.count }
        return reading
    }
}
