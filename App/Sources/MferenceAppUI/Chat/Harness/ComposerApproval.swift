import MferenceDesign
import SwiftUI

/// A tool's question in the composer's place (board 5): no modal, where the
/// person is already looking. Return allows once; "Allow for this chat"
/// needs its own click; Escape declines. The card handles those keys itself
/// while it has focus, never as window-wide shortcuts, so Return or Escape
/// typed in another control answers nothing. They arm only after
/// `ApprovalGate.keyArmDelay`, and key repeats never answer, so a key held
/// across two cards answers only the first.
struct ComposerApprovalCard: View {
    let request: ApprovalCardRequest
    /// Letters typed into the card, for the draft it took the place of.
    var onTyped: (String) -> Void = { _ in }
    let onAnswer: (ApprovalDecision) -> Void
    @State private var gate = ApprovalGate()
    @State private var keysArmed = false
    /// Bumped by every key that restarts the wait.
    @State private var armRound = 0
    @FocusState private var focused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack(spacing: MFSpacing.s) {
                Image(systemName: request.systemImage)
                    .foregroundStyle(MFColor.preview)
                    .accessibilityHidden(true)
                Text(request.question)
                    .font(MFFont.bodySmallEmphasis)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Spacer(minLength: MFSpacing.s)
                if let position = request.positionText {
                    Text(position)
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.preview)
                }
            }
            if request.previewTitle != nil || request.previewDetail != nil {
                preview
            }
            HStack(spacing: MFSpacing.s) {
                Button {
                    click(.decline)
                } label: {
                    HStack(spacing: MFSpacing.snug) {
                        Text("Decline")
                        Text("esc").font(MFFont.chip).foregroundStyle(MFColor.tertiary)
                    }
                }
                .buttonStyle(.mfSecondary)
                .accessibilityLabel("Decline")
                .accessibilityHint("Escape. The model is told you declined")
                Spacer(minLength: MFSpacing.s)
                if request.mayAllowForChat {
                    Button(request.allowTitle) { click(.allowForChat) }
                        .buttonStyle(.mfSecondary)
                        .accessibilityHint(request.allowNote
                            ?? "Allows this tool without asking for the rest of this chat")
                }
                Button {
                    click(.allowOnce)
                } label: {
                    HStack(spacing: MFSpacing.snug) {
                        Text("Allow once")
                        Image(systemName: "return").font(MFFont.chip).opacity(0.7)
                    }
                }
                .buttonStyle(.mfPrimary)
                .accessibilityLabel("Allow once")
                .accessibilityHint("Return")
            }
            if let note = request.allowNote {
                Text(note)
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(MFSpacing.comfortable)
        .background(MFColor.approvalFill, in: RoundedRectangle(cornerRadius: MFRadius.xl))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.xl).strokeBorder(MFColor.approvalBorder))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(request.question + (request.positionText.map { ", \($0)" } ?? ""))
        .accessibilityAddTraits(.isModal)
        .task(id: ArmID(request: request.id, round: armRound)) {
            keysArmed = false
            let shownAt = ProcessInfo.processInfo.systemUptime
            try? await Task.sleep(for: .seconds(ApprovalGate.keyArmDelay))
            keysArmed = ApprovalGate.keysArmed(shownAt: shownAt, now: ProcessInfo.processInfo.systemUptime)
        }
        .focusable()
        .focusEffectDisabled()
        .focused($focused)
        .onAppear { focused = true }
        .onKeyPress(phases: [.down, .repeat]) { press in
            // ⌘ shortcuts and Tab (to the card's buttons) pass through.
            if press.modifiers.contains(.command) || press.key == .tab { return .ignored }
            let key = ApprovalGate.key(for: press.key, modifiers: press.modifiers)
            switch ApprovalGate.cardKey(key, isRepeat: press.phase == .repeat, armed: keysArmed) {
            case .answer(let decision):
                answer(decision)
            case .rearm:
                keysArmed = false
                armRound += 1
                if let newline = ApprovalGate.typedNewline(for: press.key, modifiers: press.modifiers) {
                    onTyped(newline)
                } else if key == nil, let text = ApprovalGate.typedText(press.characters, command: false) {
                    onTyped(text)
                }
            case .ignore:
                break
            }
            return .handled
        }
    }

    private struct ArmID: Hashable {
        let request: UUID
        let round: Int
    }

    private var preview: some View {
        HStack(spacing: MFSpacing.m) {
            RoundedRectangle(cornerRadius: MFSpacing.xxs)
                .fill(MFColor.accent)
                .frame(width: HarnessMetrics.previewEdge)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                if let title = request.previewTitle {
                    Text(title).font(MFFont.bodySmallEmphasis).foregroundStyle(MFColor.ink)
                }
                if let detail = request.previewDetail {
                    Text(detail).font(MFFont.preview).foregroundStyle(MFColor.secondary)
                }
            }
            Spacer(minLength: 0)
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(.horizontal, MFSpacing.m)
        .padding(.vertical, MFSpacing.compact)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.m))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.approvalBorder))
        .accessibilityElement(children: .combine)
    }

    private func click(_ decision: ApprovalDecision) {
        if let decision = ApprovalGate.clickAnswer(decision, armed: keysArmed) { answer(decision) }
    }

    private func answer(_ decision: ApprovalDecision) {
        guard gate.admit(request) else { return }
        onAnswer(decision)
    }
}

/// Messages queued while an answer runs (board 5): Edit, Steer now, Remove;
/// kept after Stop, Send now in place of Steer now.
struct ComposerQueueList: View {
    let queue: any ChatQueueModel
    /// Edit puts the text back in the composer.
    let onEdit: (String) -> Void

    var body: some View {
        if !queue.queued.isEmpty {
            VStack(alignment: .leading, spacing: MFSpacing.snug) {
                Text("Queued · \(queue.queued.count)".uppercased())
                    .font(MFFont.sectionHeader)
                    .tracking(MFFont.sectionHeaderTracking)
                    .foregroundStyle(MFColor.tertiary)
                    .padding(.leading, MFSpacing.xs)
                    .accessibilityAddTraits(.isHeader)
                ForEach(queue.queued) { message in
                    row(message)
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Queued messages")
        }
    }

    private func row(_ message: QueuedChatMessage) -> some View {
        HStack(spacing: MFSpacing.snug) {
            Text(message.displayText)
                .font(MFFont.callout)
                .foregroundStyle(MFColor.ink)
                .lineLimit(2)
                .frame(maxWidth: .infinity, alignment: .leading)
            if message.isEditable {
                Button("Edit") {
                    if let text = queue.edit(message.id) { onEdit(text) }
                }
                .buttonStyle(QueueButtonStyle(kind: .quiet))
                .accessibilityHint("Moves it back into the message box")
            }
            let actions = ComposerLayout.queueActions(isAnswering: queue.isAnswering,
                                                      canSendNow: queue.canSendQueuedNow)
            if actions.contains(.steerNow) {
                Button("Steer now") { queue.steerNow(message.id) }
                    .buttonStyle(QueueButtonStyle(kind: .accent))
                    .accessibilityHint("Sends it into the running answer at its next step")
            } else if actions.contains(.sendNow) {
                Button("Send now") { queue.steerNow(message.id) }
                    .buttonStyle(QueueButtonStyle(kind: .accent))
                    .accessibilityHint("Sends it as the next message")
            }
            Button {
                queue.remove(message.id)
            } label: {
                Image(systemName: "xmark").imageScale(.small)
                    .frame(width: HarnessMetrics.smallButtonHeight, height: HarnessMetrics.smallButtonHeight)
            }
            .buttonStyle(QueueButtonStyle(kind: .icon))
            .accessibilityLabel("Remove “\(message.text)”")
        }
        .padding(.leading, MFSpacing.m)
        .padding([.trailing, .vertical], MFSpacing.s)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.m))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.hairline))
        .accessibilityElement(children: .contain)
    }
}

/// The queue row's small buttons.
private struct QueueButtonStyle: ButtonStyle {
    enum Kind { case quiet, accent, icon }
    let kind: Kind

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(kind == .accent ? MFFont.caption.weight(.medium) : MFFont.caption)
            .foregroundStyle(kind == .accent ? MFColor.accentStrong : kind == .icon ? MFColor.tertiary : MFColor.secondary)
            .padding(.horizontal, kind == .icon ? 0 : MFSpacing.s)
            .frame(height: HarnessMetrics.smallButtonHeight)
            .background(kind == .accent ? MFColor.accentFill : configuration.isPressed ? MFColor.fill : .clear,
                        in: RoundedRectangle(cornerRadius: MFRadius.s))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.s))
            .opacity(configuration.isPressed ? 0.8 : 1)
    }
}
