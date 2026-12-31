import Foundation
import WebKit

/// One thing to do on a page, on a control `BrowserPageReader` numbered.
enum BrowserAction: Sendable, Hashable {
    case click(Int)
    /// Replaces what the field holds; an empty text clears it.
    case type(Int, String)
    /// Picks a menu's choice by its label.
    case choose(Int, String)
    case scroll(Direction)

    enum Direction: String, Sendable, Hashable { case up, down }
}

/// How an action ended, as the page itself shows it afterwards.
struct BrowserActionOutcome: Sendable, Hashable, Decodable {
    enum Result: String, Sendable, Hashable, Decodable {
        /// The page took it. What the page then does is for the next reading.
        case done
        /// The page already was that way, or cannot scroll further.
        case unchanged
        /// The control is no longer on the page, or no longer shown.
        case gone
        /// Something is in front of it, or it is out of reach: a person could
        /// not press it either.
        case covered
        case disabled
        /// The control, or what pressing it would send, is no longer what was
        /// read. It was not pressed.
        case changed
        /// The person took the page over, or the call was stopped, before the
        /// page came to it. Nothing was done.
        case withdrawn
        /// The text has a line break or another control character, which
        /// typing never carries, because it could send a form.
        case notOneLine
        /// Only the person enters this; see `secret`. Nothing was typed.
        case needsPerson
        case notAField, notAMenu, noSuchChoice, tooLong, wrongFormat
        /// The page put its own value back.
        case notTaken
    }

    var result: Result
    /// What the field or menu holds now, when that is exactly what was typed
    /// or chosen. Nil when the page made something else of it.
    var value: String?
    var secret: BrowserControl.Secret?
    var choices: [String]?
    var limit: Int?
    var type: String?
    /// Pressed, but the form is not sent: this field is empty or not as the
    /// page wants it.
    var missing: String?
}

/// Acts inside a page with the page's own events.
///
/// It never makes an event of the app (`NSEvent`, `CGEvent`) and never uses
/// Accessibility: a letter "pressed" here exists only in the page, so it
/// cannot reach a menu command of Mference. It decides nothing about whether
/// an action is allowed; that is the caller's.
@MainActor
enum BrowserPageActions {
    /// What a press compares with the latest reading, in the same instant.
    enum Check: String { case none, control, send }

    /// - Parameter permit: from `BrowserPermit.give()`; the page asks for it
    ///   right before it acts. Nil asks nothing.
    static func run(_ action: BrowserAction, check: Check = .none, permit: String? = nil, in webView: WKWebView, limit: Duration = .seconds(10)) async throws -> BrowserActionOutcome {
        var arguments: [String: Any] = ["number": 0, "text": ""]
        switch action {
        case .click(let number): arguments = ["action": "click", "number": number, "text": ""]
        case .type(let number, let text): arguments = ["action": "type", "number": number, "text": text]
        case .choose(let number, let label): arguments = ["action": "choose", "number": number, "text": label]
        case .scroll(let direction):
            let result = try await BrowserScript.run(BrowserScrollScript.source, arguments: ["isUp": direction == .up], in: webView, limit: limit)
            return BrowserActionOutcome(result: result == "done" ? .done : .unchanged)
        }
        arguments["check"] = check.rawValue
        arguments["permit"] = permit.map { $0 as Any } ?? NSNull()
        if case .type(_, let text) = action, !isOneLine(text) { return BrowserActionOutcome(result: .notOneLine) }
        // A script that waited behind a busy page must not act after this call has given up; a tenth is left for its answer.
        let seconds = Double(limit.components.seconds) + Double(limit.components.attoseconds) / 1e18
        arguments["until"] = (Date.now.timeIntervalSince1970 + seconds * 0.9) * 1000
        let json = try await BrowserScript.run(BrowserActionScript.source, arguments: arguments, in: webView, limit: limit)
        if json == #"{"result":"late"}"# { throw BrowserPageError.notResponding }
        guard let outcome = try? JSONDecoder().decode(BrowserActionOutcome.self, from: Data(json.utf8)) else {
            throw BrowserPageError.unreadable
        }
        return outcome
    }

    private static func isOneLine(_ text: String) -> Bool {
        !text.unicodeScalars.contains { CharacterSet.newlines.contains($0) || $0.properties.generalCategory == .control }
    }
}

/// Whether an action may still be done. A page can be busy for seconds before
/// it comes to one, and by then the person may have the page.
///
/// The page asks with `prompt()`, which stands still until the answer is here:
/// asked any other way, the page could be busy again between the answer and
/// the press. `BrowserSendGuard.answer(prompt:)` answers for it.
@MainActor
final class BrowserPermit {
    private var current: String?

    /// For one action. The one before it is no longer good. No page can guess it.
    func give() -> String {
        let permit = "mference-permit-" + UUID().uuidString
        current = permit
        return permit
    }

    /// - Parameter permit: nil for whichever is good now.
    func withdraw(_ permit: String? = nil) { if permit == nil || permit == current { current = nil } }

    /// Nil when the prompt asks for no permit.
    func answer(prompt: String) -> String? {
        guard prompt.hasPrefix("mference-permit-") else { return nil }
        return prompt == current ? "1" : "0"
    }
}
