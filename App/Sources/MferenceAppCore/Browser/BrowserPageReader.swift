import Foundation
import WebKit

/// Reads the page a web view shows: its controls, each with a number the
/// browser tools take, and its main text.
///
/// One per browser window, for as long as the window lives: a number is never
/// given out twice, so "press 12" can only ever mean one control, also after
/// the page changed or another opened.
///
/// **What a field holds is never told, only whether it holds something.** No
/// list of labels knows every secret field, so none decides this. A reading
/// tells only: what Mference typed there itself while the field holds exactly
/// that, an address in a field the page marks for email, days and times, and
/// the choice in a menu or box that has nothing to do with a card.
///
/// Page text hides copies of what was typed: of anything in a password, code,
/// card or ID field it knows, and elsewhere of one word with a digit in it or a
/// number of four digits or more. It cannot catch a copy that is spelled
/// backwards or encoded, words without a digit from a field it does not know
/// for a secret one ("Rex", the answer to a question), or a text spread over
/// several lines, unless it is a short code or a card number. Nor anything
/// typed on an earlier page, but for card numbers, which are known by their
/// check digit: what was typed never leaves its page, so "Check your answers"
/// shows a passport number as the site wrote it. It looks at the first 5,000
/// fields of a page and 8,000 characters of each, or about 400 of a field for
/// rich text.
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

    /// What Mference typed or chose on any page of this window. The model
    /// knows it already, so its copies in page text stay readable.
    var ownWords: [String] = []

    /// Listens to what is typed from the moment a document starts, so its
    /// copies are hidden also when the page shows them, or takes the field
    /// away, before the first reading. What was typed stays inside the page and
    /// goes with it. Call it once for a web view's configuration.
    static func install(in content: WKUserContentController) {
        content.addUserScript(WKUserScript(source: BrowserCommonScript.watcher, injectionTime: .atDocumentStart, forMainFrameOnly: false,
                                           in: BrowserScript.world))
    }

    /// A number no control has or will have.
    func takeNumber() -> Int {
        nextNumber += 1
        return nextNumber - 1
    }

    func read(_ webView: WKWebView, limit: Duration = .seconds(10)) async throws -> BrowserPageReading {
        // Set aside before the page answers: a reading that is given up on may
        // still hand its numbers out inside the page.
        let first = nextNumber, reserved = first + Self.maxControls
        nextNumber = reserved
        let json = try await BrowserScript.run(BrowserReaderScript.source, arguments: [
            "first": first, "maxControls": Self.maxControls, "maxText": Self.maxTextCharacters, "ownWords": ownWords,
        ], in: webView, limit: limit)
        guard let reading = try? JSONDecoder().decode(BrowserPageReading.self, from: Data(json.utf8)) else {
            throw BrowserPageError.unreadable
        }
        if nextNumber == reserved { nextNumber = first + reading.controls.count }
        return reading
    }
}
