import AppKit
import SwiftUI

/// Puts the page into the window. While Mference has it, the person can look
/// and scroll but not press or type: two pairs of hands on one form would
/// send something neither of them meant.
struct BrowserPageHost: NSViewRepresentable {
    let page: NSView
    let isLocked: Bool
    /// The person pressed on a page they do not have.
    var onBlockedPress: () -> Void = {}

    func makeNSView(context: Context) -> BrowserPageContainer { BrowserPageContainer() }

    func updateNSView(_ container: BrowserPageContainer, context: Context) {
        container.onBlockedPress = onBlockedPress
        container.show(page)
        container.isLocked = isLocked
    }
}

final class BrowserPageContainer: NSView {
    private(set) weak var page: NSView?
    var onBlockedPress: () -> Void = {}
    var isLocked = true { didSet { if isLocked { giveUpKeys() } } }
    private var focus: NSKeyValueObservation?

    func show(_ page: NSView) {
        guard page.superview !== self else { return }
        subviews.forEach { $0.removeFromSuperview() }
        page.frame = bounds
        page.autoresizingMask = [.width, .height]
        addSubview(page)
        self.page = page
    }

    override func hitTest(_ point: NSPoint) -> NSView? {
        super.hitTest(point).map { isLocked ? self : $0 }
    }

    override func mouseDown(with event: NSEvent) { if isLocked { onBlockedPress() } }
    override func rightMouseDown(with event: NSEvent) { if isLocked { onBlockedPress() } }
    /// A page sees a shortcut before the menus do, also without the keyboard.
    override func performKeyEquivalent(with event: NSEvent) -> Bool { !isLocked && super.performKeyEquivalent(with: event) }
    override func scrollWheel(with event: NSEvent) { page?.scrollWheel(with: event) }

    /// Tab, or a page that was typed in a moment ago, must not leave the keys
    /// with a page the person does not have.
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        focus = window?.observe(\.firstResponder) { [weak self] _, _ in
            MainActor.assumeIsolated { self?.giveUpKeys() }
        }
    }

    private func giveUpKeys() {
        guard isLocked, let page, let holder = window?.firstResponder as? NSView, holder.isDescendant(of: page) else { return }
        window?.makeFirstResponder(nil)
    }
}
