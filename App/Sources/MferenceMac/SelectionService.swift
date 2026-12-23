import AppKit
import MferenceAppUI

/// The Services menu supplies its own pasteboard for the requested selection.
/// There is no fallback to the user's general clipboard.
@MainActor
final class SelectionService: NSObject {
    static let shared = SelectionService()
    private var review: ((AskSelection) -> Void)?

    init(review: ((AskSelection) -> Void)? = nil) {
        self.review = review
    }

    func install(review: @escaping (AskSelection) -> Void) {
        self.review = review
        NSApp.servicesProvider = self
    }

    @objc(askSelection:userData:error:)
    func askSelection(_ board: NSPasteboard, userData: String?, error: AutoreleasingUnsafeMutablePointer<NSString?>) {
        guard let review, let selection = AskSelection.read(board) else {
            error.pointee = "Select text or local files to review in Mference."
            return
        }
        review(selection)
    }
}
