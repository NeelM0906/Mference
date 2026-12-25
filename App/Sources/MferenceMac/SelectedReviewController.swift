import MferenceAppCore
import MferenceAppUI
import SwiftUI

/// Owned by AppRuntime, so Services and Find share both the window and the
/// existing engine. A privacy change retires the old generation and index.
final class SelectedReviewController {
    private var shuttingDown = false
    private let window: SelectedReviewWindow
    private let store: SelectedDraftStore
    private(set) var flow: SelectedReview?

    init(window: SelectedReviewWindow = SelectedReviewWindow(), store: SelectedDraftStore = .standard) {
        self.window = window
        self.store = store
    }

    /// The callback owns the selection before the main actor runs its next task.
    /// Never import it into a different chat or a different privacy session.
    @discardableResult
    func enqueue(_ selection: AskSelection, services: AppServices, chat: ChatViewModel) -> Task<Void, Never> {
        let privacy = chat.isPrivate
        let session = chat.reviewSession
        return Task {
            guard !Task.isCancelled, privacy == chat.isPrivate, session == chat.reviewSession else { return }
            await open(selection, services: services, chat: chat)
        }
    }

    func open(_ selection: AskSelection, services: AppServices, chat: ChatViewModel) async {
        // Also for a selection that was on its way when the lock fell.
        guard !shuttingDown, !services.appLock.isLocked else { return }
        let privacy = chat.isPrivate
        let session = chat.reviewSession
        if let flow, flow.isPrivate != privacy { close() }
        let review = flow ?? SelectedReview(engine: services.engine, model: chat.model,
                                            store: privacy ? .privateSession : store,
                                            sessionIsCurrent: { [weak chat] in
            chat?.isPrivate == privacy && (!privacy || chat?.reviewSession == session)
        })
        if flow == nil {
            // ChatViewModel mutates these properties on the main actor. Retire the
            // scope synchronously, including when the window is minimized.
            withObservationTracking {
                _ = chat.isPrivate
                if privacy { _ = chat.reviewSession }
            } onChange: { [weak self, weak review] in
                MainActor.assumeIsolated {
                    if let review, self?.flow === review { self?.close() }
                }
            }
        }
        flow = review
        let view = SelectedReviewView(flow: review, services: services)
        let content = ReviewContent(view: view, review: review, chat: chat, lock: services.appLock)
        window.present(content: content, shouldDiscard: { review.editing && !review.isSaved }) { [weak self] in
            review.close()
            guard let self else { return }
            if self.flow === review { self.flow = nil }
        }
        // A reused window can receive a selection before SwiftUI delivers
        // a picker change. Keep active imports and answers on their current path.
        if !review.running && !review.loading { review.selectModel(chat.model) }
        await view.receive(selection)
    }

    func close() { window.close() }

    func setHidden(_ hides: Bool) { window.setHidden(hides) }

    func shutdown() async {
        shuttingDown = true
        close()
    }

    private struct ReviewContent: View {
        let view: SelectedReviewView
        let review: SelectedReview
        let chat: ChatViewModel
        let lock: AppLock

        var body: some View {
            // The window is hidden too. This covers its sheets, and a
            // minimized window's picture in the Dock.
            AppLockGate(lock: lock) {
                view.onChange(of: chat.model) { _, model in review.selectModel(model) }
            }
        }
    }
}
