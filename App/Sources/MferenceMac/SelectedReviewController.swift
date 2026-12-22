import MferenceAppCore
import MferenceAppUI
import SwiftUI

/// Owned by AppRuntime, so Services and Find share both the window and the
/// existing engine. A privacy change retires the old generation and index.
final class SelectedReviewController {
    private let window: SelectedReviewWindow
    private let store: SelectedDraftStore
    private(set) var flow: SelectedReview?

    init(window: SelectedReviewWindow = SelectedReviewWindow(), store: SelectedDraftStore = .standard) {
        self.window = window
        self.store = store
    }

    func open(_ selection: AskSelection, services: AppServices, chat: ChatViewModel) async {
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
        let content = ReviewContent(view: view, review: review, chat: chat)
        window.present(content: content, shouldDiscard: { review.editing && !review.isSaved }) { [weak self] in
            review.close()
            if self?.flow === review { self?.flow = nil }
        }
        await view.receive(selection)
    }

    func close() { window.close() }

    private struct ReviewContent: View {
        let view: SelectedReviewView
        let review: SelectedReview
        let chat: ChatViewModel

        var body: some View {
            view.onChange(of: chat.model) { _, model in review.selectModel(model) }
        }
    }
}
