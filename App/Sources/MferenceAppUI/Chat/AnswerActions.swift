import AppKit
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The quiet row under an answer: small borderless icons (copy, regenerate)
/// and the model line (owner decision 2026-12-10). The latest answer always
/// shows its icons; older answers show them while the pointer is over the
/// answer, with their place kept so nothing moves.
enum AnswerActionsRow {
    static func showsActions(isLastAnswer: Bool, hovering: Bool) -> Bool {
        isLastAnswer || hovering
    }
}

/// An icon-only action: tertiary ink, a fill only on hover, its words in the
/// tooltip and the accessibility label. `confirmsWith` briefly swaps the
/// icon for a checkmark after the action (Copy).
struct AnswerActionButton: View {
    let title: String
    let systemImage: String
    var confirms = false
    let action: () -> Void
    @State private var hovering = false
    @State private var confirmed = false

    static let confirmation: Duration = .milliseconds(1_200)

    static func symbol(_ systemImage: String, confirmed: Bool) -> String {
        confirmed ? "checkmark" : systemImage
    }

    var body: some View {
        Button {
            action()
            guard confirms else { return }
            confirmed = true
            Task { @MainActor in
                try? await Task.sleep(for: Self.confirmation)
                confirmed = false
            }
        } label: {
            Image(systemName: Self.symbol(systemImage, confirmed: confirmed))
                .font(MFFont.caption.weight(.medium))
                .foregroundStyle(MFColor.tertiary)
                .frame(width: ChatMetrics.actionButton, height: ChatMetrics.actionButton)
                .background(hovering ? MFColor.fill : .clear, in: RoundedRectangle(cornerRadius: MFRadius.xs))
                .contentShape(RoundedRectangle(cornerRadius: MFRadius.xs))
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .help(confirmed ? "Copied" : title)
        .accessibilityLabel(confirmed ? "Copied" : title)
    }
}
