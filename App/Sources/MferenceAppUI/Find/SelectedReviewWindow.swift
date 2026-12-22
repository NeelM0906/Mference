import AppKit
import SwiftUI

/// One transient review workspace. Further selections go to the already
/// displayed model, preserving its editor, focus and unsaved changes.
@MainActor
public final class SelectedReviewWindow: NSObject, NSWindowDelegate {
    typealias Reply = @MainActor @Sendable (NSApplication.ModalResponse) -> Void
    typealias BeginSheet = @MainActor (NSAlert, NSWindow, @escaping Reply) -> Void
    private(set) var window: NSWindow?
    private let show: (NSWindow) -> Void
    private let beginSheet: BeginSheet
    private var shouldDiscard: (() -> Bool)?
    private var discardAlert: NSAlert?
    private var onClose: (() -> Void)?

    public override convenience init() {
        self.init(show: { window in
            NSApp.activate()
            window.makeKeyAndOrderFront(nil)
        })
    }

    init(show: @escaping (NSWindow) -> Void,
         beginSheet: @escaping BeginSheet = { alert, window, reply in
             alert.beginSheetModal(for: window) { response in reply(response) }
         }) {
        self.show = show
        self.beginSheet = beginSheet
    }

    public func present(content: some View, shouldDiscard: @escaping () -> Bool = { false },
                        onClose: @escaping () -> Void) {
        if let window {
            if window.isMiniaturized { window.deminiaturize(nil) }
            show(window)
            return
        }
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: FindMetrics.panelSize),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable],
                              backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.tabbingMode = .disallowed
        window.title = "Ask about sources"
        window.delegate = self
        window.contentView = NSHostingView(rootView: content)
        window.center()
        self.shouldDiscard = shouldDiscard
        self.onClose = onClose
        self.window = window
        show(window)
    }

    public func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard sender === window else { return true }
        guard discardAlert == nil, sender.attachedSheet == nil else { return false }
        guard shouldDiscard?() == true else { return true }
        let alert = NSAlert()
        alert.messageText = "Discard unsaved draft?"
        alert.informativeText = "Closing this window will discard your unsaved changes."
        alert.addButton(withTitle: "Keep Editing").keyEquivalent = "\r"
        alert.addButton(withTitle: "Discard").hasDestructiveAction = true
        discardAlert = alert
        beginSheet(alert, sender) { [weak self, weak sender, weak alert] response in
            guard let self, let sender, let alert,
                  sender === self.window, alert === self.discardAlert else { return }
            self.discardAlert = nil
            if response == .alertSecondButtonReturn { self.close() }
        }
        return false
    }

    /// Privacy changes and shutdown must not leave a draft visible behind a prompt.
    public func close() {
        if let window, let alert = discardAlert {
            discardAlert = nil
            if window.attachedSheet === alert.window { window.endSheet(alert.window, returnCode: .cancel) }
        }
        window?.close()
    }

    public func windowWillClose(_ notification: Notification) {
        guard let closing = notification.object as? NSWindow, closing === window else { return }
        let finish = onClose
        discardAlert = nil
        shouldDiscard = nil
        onClose = nil
        window = nil
        closing.delegate = nil
        closing.contentView = nil
        finish?()
    }
}
