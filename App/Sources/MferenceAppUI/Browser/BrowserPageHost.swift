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
        container.lid.onPress = onBlockedPress
        container.show(page)
        container.isLocked = isLocked
    }
}

final class BrowserPageContainer: NSView {
    private(set) weak var page: NSView?
    let lid = BrowserPageLid()
    var isLocked = true { didSet { if isLocked != oldValue { lockChanged() } } }
    private var focus: NSKeyValueObservation?

    func show(_ page: NSView) {
        guard page.superview !== self else { return }
        subviews.forEach { $0.removeFromSuperview() }
        page.frame = bounds
        page.autoresizingMask = [.width, .height]
        addSubview(page)
        self.page = page
        lockChanged()
    }

    private func lockChanged() {
        lid.removeFromSuperview()
        guard isLocked, let page else { return }
        lid.cover(page, in: self)
        giveUpKeys()
    }

    /// A page sees a shortcut before the menus do, also without the keyboard.
    override func performKeyEquivalent(with event: NSEvent) -> Bool { !isLocked && super.performKeyEquivalent(with: event) }

    // VoiceOver and Voice Control press without a click. A locked page is one
    // thing that says what to do; the column beside it says what is going on.
    override func isAccessibilityElement() -> Bool { isLocked }
    override func accessibilityRole() -> NSAccessibility.Role? { isLocked ? .image : super.accessibilityRole() }
    override func accessibilityLabel() -> String? { isLocked ? "Web page. Mference has it. Take over to use it yourself." : "Web page" }
    override func accessibilityChildren() -> [Any]? { isLocked ? [] : super.accessibilityChildren() }
    nonisolated override func accessibilityHitTest(_ point: NSPoint) -> Any? { MainActor.assumeIsolated { isLocked } ? self : super.accessibilityHitTest(point) }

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

/// Lies over a locked page and takes what was meant for it, drops too. Only
/// scrolling goes through; what the page does not use of it goes on to the
/// page's own container, never back here.
final class BrowserPageLid: NSView {
    var onPress: () -> Void = {}
    private weak var page: NSView?

    fileprivate func cover(_ page: NSView, in container: NSView) {
        self.page = page
        frame = container.bounds
        autoresizingMask = [.width, .height]
        // AppKit gives a drop to the topmost view that takes its kind.
        unregisterDraggedTypes()
        registerForDraggedTypes(Array(Set(Self.allDraggedTypes(in: page) + [.fileURL, .URL, .string, .html, .rtf, .png, .tiff, .pdf])))
        container.addSubview(self, positioned: .above, relativeTo: page)
    }

    private static func allDraggedTypes(in view: NSView) -> [NSPasteboard.PasteboardType] {
        view.registeredDraggedTypes + view.subviews.flatMap(allDraggedTypes)
    }

    /// Also the press that first brings the window forward says why nothing happens.
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) { onPress() }
    override func rightMouseDown(with event: NSEvent) { onPress() }
    override func otherMouseDown(with event: NSEvent) { onPress() }
    // What a view leaves alone goes to the one below it, and that is the page.
    override func mouseUp(with event: NSEvent) {}
    override func mouseDragged(with event: NSEvent) {}
    override func rightMouseUp(with event: NSEvent) {}
    override func rightMouseDragged(with event: NSEvent) {}
    override func otherMouseUp(with event: NSEvent) {}
    override func otherMouseDragged(with event: NSEvent) {}
    override func pressureChange(with event: NSEvent) {}
    override func tabletPoint(with event: NSEvent) {}
    override func scrollWheel(with event: NSEvent) { page?.scrollWheel(with: event) }
    override func draggingEntered(_ sender: any NSDraggingInfo) -> NSDragOperation { [] }
    override func isAccessibilityElement() -> Bool { false }
}
