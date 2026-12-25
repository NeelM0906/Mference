import Foundation
import Synchronization

/// What a chat's browser has open, as Mference last read it. The permission
/// check reads it off the main actor and without asking the page, so a
/// question and the call after it are about the same thing.
struct BrowserPage: Sendable, Hashable {
    /// The site a permission is given for; nil while no page is open.
    var site: String?
    var reading: BrowserPageReading?
    /// The person had the page since `reading`, or still has it.
    var isOutOfDate = false
}

/// The one open browser and the chat it belongs to.
final class BrowserPages: Sendable {
    private let open = Mutex<(chat: UUID?, page: BrowserPage)?>(nil)

    /// Empty for a chat that has no browser.
    func page(of chat: UUID?) -> BrowserPage { open.withLock { $0.flatMap { $0.chat == chat ? $0.page : nil } ?? BrowserPage() } }
    func set(_ page: BrowserPage, of chat: UUID?) { open.withLock { $0 = (chat, page) } }
    /// Never the page of another chat, which may have the browser by now.
    func clear(_ chat: UUID?) { open.withLock { if let now = $0, now.chat == chat { $0 = nil } } }
}
