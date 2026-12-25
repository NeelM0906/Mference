import AppKit
import MferenceAppUI

/// The Services menu supplies its own pasteboard for the requested selection.
/// There is no fallback to the user's general clipboard.
@MainActor
final class SelectionService: NSObject {
    static let shared = SelectionService()
    private var review: ((AskSelection) -> Void)?
    private var isLocked: () -> Bool

    init(review: ((AskSelection) -> Void)? = nil, isLocked: @escaping () -> Bool = { false }) {
        self.review = review
        self.isLocked = isLocked
    }

    func install(review: @escaping (AskSelection) -> Void, isLocked: @escaping () -> Bool) {
        self.review = review
        self.isLocked = isLocked
        NSApp.servicesProvider = self
    }

    @objc(askSelection:userData:error:)
    func askSelection(_ board: NSPasteboard, userData: String?, error: AutoreleasingUnsafeMutablePointer<NSString?>) {
        // Before the selection is read, so nothing of it is taken or kept.
        guard !isLocked() else {
            error.pointee = "Mference is locked. Unlock it, then try again."
            return
        }
        guard let review, let selection = AskSelection.read(board) else {
            error.pointee = "Select text or local files to review in Mference."
            return
        }
        review(selection)
    }
}
