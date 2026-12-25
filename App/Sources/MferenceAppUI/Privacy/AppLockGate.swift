import AppKit
import MferenceAppCore
import SwiftUI

/// A window's content, or the lock screen in its place. The content goes away
/// while Mference is locked, so nothing of it can be read, clicked or reached
/// by a shortcut.
public struct AppLockGate<Content: View>: View {
    private let lock: AppLock
    private let minimumSize: CGSize?
    private let content: () -> Content

    public init(lock: AppLock, minimumSize: CGSize? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.lock = lock
        self.minimumSize = minimumSize
        self.content = content
    }

    public var body: some View {
        // One container, so that `onAppear` and `task` on the gate run once per window.
        ZStack {
            if lock.isLocked {
                LockScreen(lock: lock)
                    .frame(minWidth: minimumSize?.width, minHeight: minimumSize?.height)
                    .toolbar(removing: .title)
                    .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
            } else {
                content()
            }
        }
        .background {
            if lock.isOn { NoWindowPicture() }
        }
    }
}

/// macOS keeps a picture of each window and shows it at the next launch, before
/// the app draws. None is kept while the lock is on.
private struct NoWindowPicture: NSViewRepresentable {
    func makeNSView(context: Context) -> NoWindowPictureView { NoWindowPictureView() }
    func updateNSView(_ view: NoWindowPictureView, context: Context) {}
}

final class NoWindowPictureView: NSView {
    override func viewWillMove(toWindow next: NSWindow?) {
        super.viewWillMove(toWindow: next)
        guard next !== window else { return }
        window?.enableSnapshotRestoration()
        next?.disableSnapshotRestoration()
    }
}
