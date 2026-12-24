import AppKit
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The one browser window. An errand that starts while it is open is shown
/// in the same window. Closing it ends the errand, so nothing goes on in a
/// page the person can no longer see.
@MainActor
public final class BrowserWindow: NSObject, NSWindowDelegate {
    private(set) var window: NSWindow?
    private var model: (any BrowserWindowModel)?
    private var isHidden = false
    private let show: (NSWindow) -> Void

    public override convenience init() { self.init(show: Self.comeForward) }

    /// To the front without taking the keyboard: what the person is typing in
    /// the chat must not end up in a page.
    static func comeForward(_ window: NSWindow) { window.orderFront(nil) }

    init(show: @escaping (NSWindow) -> Void) { self.show = show }

    public func present(_ model: any BrowserWindowModel, @ViewBuilder approval: () -> some View) {
        if let old = self.model, old !== model, old.phase.isRunning { old.stop() }
        self.model = model
        let content = NSHostingView(rootView: BrowserWindowView(model: model, approval: approval))
        // The header is the title bar. With a safe area there, a scroll view
        // below it grows up behind the title bar and takes the header's clicks.
        content.safeAreaRegions = []
        let window = window ?? makeWindow()
        window.contentView = content
        self.window = window
        guard !isHidden else { return }
        if window.isMiniaturized { window.deminiaturize(nil) }
        show(window)
    }

    /// While the app is locked nobody may read the page. An errand under way
    /// goes on; one that starts meanwhile shows its window afterwards.
    public func setHidden(_ hides: Bool) {
        guard hides != isHidden else { return }
        isHidden = hides
        if hides { window?.orderOut(nil) } else { window.map(show) }
    }

    public func close() { window?.close() }

    private func makeWindow() -> NSWindow {
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: MFLayout.defaultWindow),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: true)
        window.title = "Mference browser"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        // Empty: it only puts the window's own buttons in the middle of the header.
        window.toolbar = NSToolbar()
        window.toolbarStyle = .unified
        window.contentMinSize = BrowserWindowMetrics.minimumSize
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.tabbingMode = .disallowed
        window.delegate = self
        window.center()
        return window
    }

    public func windowWillClose(_ notification: Notification) {
        guard let closing = notification.object as? NSWindow, closing === window else { return }
        let ending = model
        model = nil
        window = nil
        closing.delegate = nil
        closing.contentView = nil
        if let ending, ending.phase.isRunning { ending.stop() }
    }
}
