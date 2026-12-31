import AppKit
import MferenceAppCore
import MferenceDesign
import Observation
import SwiftUI

/// The one browser window. An errand that starts while it is open is shown
/// in the same window. Closing it ends the errand, so nothing goes on in a
/// page the person can no longer see.
@MainActor
public final class BrowserWindow: NSObject, NSWindowDelegate {
    private(set) var window: NSWindow?
    private var model: (any BrowserWindowModel)?
    private var isHidden = false
    private var observationID = UUID()
    /// The person closed the window, also after its errand was over.
    public var onClose: () -> Void = {}
    private let show: (NSWindow) -> Void

    public override convenience init() { self.init(show: Self.comeForward) }

    /// To the front without taking the keyboard: what the person is typing in
    /// the chat must not end up in a page.
    static func comeForward(_ window: NSWindow) { window.orderFront(nil) }

    init(show: @escaping (NSWindow) -> Void) { self.show = show }

    /// The chat and the window answer the same request, including when another
    /// chat is selected. Never display or cancel a question from another tool.
    public func connect(agent: BrowserAgent, approvals: ToolApprovals) {
        onClose = { [weak agent] in agent?.end() }
        agent.withdrawQuestion = { [weak approvals] chat in
            guard let approvals else { return }
            for item in approvals.pending where item.conversation == chat && item.pluginID == "browser" {
                approvals.answer(item.id, with: .cancelled)
            }
        }
        agent.onWindowChange = { [weak self, weak agent, weak approvals] model, chat in
            guard let self, let agent, let approvals else { return }
            guard let model else { return self.close() }
            self.present(model) { BrowserApproval(approvals: approvals, chat: chat) }
            self.observationID = UUID()
            self.trackQuestion(agent: agent, approvals: approvals, chat: chat, id: self.observationID)
        }
    }

    private func trackQuestion(agent: BrowserAgent, approvals: ToolApprovals, chat: UUID?, id: UUID) {
        guard id == observationID, let model else { return }
        let asking = withObservationTracking {
            approvals.pending.contains { $0.conversation == chat && $0.pluginID == "browser" }
        } onChange: { [weak self, weak agent, weak approvals] in
            Task { @MainActor in
                guard let self, let agent, let approvals else { return }
                self.trackQuestion(agent: agent, approvals: approvals, chat: chat, id: id)
            }
        }
        if asking, model.phase == .personHasPage {
            agent.withdrawQuestion(chat)
        } else {
            agent.isAsking(asking, in: chat)
        }
    }

    public func present(_ model: any BrowserWindowModel, @ViewBuilder approval: () -> some View) {
        let old = self.model
        // Not shown any more, whatever its end does to this window.
        self.model = nil
        if let old, old !== model, old.phase.isRunning { old.stop() }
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

    /// The person asked to see it: out of the Dock, in front, and with the
    /// keyboard, which an errand itself never takes.
    public func bringForward() {
        guard let window, !isHidden else { return }
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.makeKeyAndOrderFront(nil)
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
        onClose()
    }
}

private struct BrowserApproval: View {
    let approvals: ToolApprovals
    let chat: UUID?

    var body: some View {
        if let item = approvals.pending.first(where: { $0.conversation == chat && $0.pluginID == "browser" }) {
            ComposerApprovalCard(request: LiveChatMapping.card(item, position: 1, total: 1),
                                 onTick: { approvals.tick($0, isOn: $1, in: item.id) },
                                 onAnswer: { approvals.answer(item.id, with: LiveChatMapping.answer($0)) })
                .id(item.id)
        }
    }
}
