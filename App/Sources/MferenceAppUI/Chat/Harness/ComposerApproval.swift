import MferenceAppCore
import MferenceDesign
import SwiftUI

/// A tool's question in the composer's place (board 5): no modal, where the
/// person is already looking. Return allows once; "Allow for this chat"
/// needs its own click; Escape declines. The card handles those keys itself
/// while it has focus, never as window-wide shortcuts, so Return or Escape
/// typed in another control answers nothing. They arm only after
/// `ApprovalGate.keyArmDelay`, and key repeats never answer, so a key held
/// across two cards answers only the first. Text too long for the card
/// scrolls inside it, by the arrow, page, Home and End keys too, and the
/// card says so.
struct ComposerApprovalCard: View {
    let request: ApprovalCardRequest
    /// Letters typed into the card, for the draft it took the place of.
    let onTyped: (String) -> Void
    /// With the ids of the ticked boxes; nil for a card without boxes.
    let onAnswer: (ApprovalDecision, Set<String>?) -> Void
    @State private var gate = ApprovalGate()
    @State private var keysArmed = false
    /// Bumped by every key that restarts the wait.
    @State private var armRound = 0
    @State private var textScroll = ApprovalTextScroll()
    @State private var textPosition = ScrollPosition(edge: .top)
    @State private var ticked: Set<String>
    @FocusState private var focused: Bool

    init(request: ApprovalCardRequest, onTyped: @escaping (String) -> Void = { _ in },
         onAnswer: @escaping (ApprovalDecision, Set<String>?) -> Void) {
        self.request = request
        self.onTyped = onTyped
        self.onAnswer = onAnswer
        _ticked = State(initialValue: Set(request.choices.filter(\.isOn).map(\.id)))
    }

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
            if request.previewTitle != nil || request.previewDetail != nil || !request.choices.isEmpty {
                preview
            }
            // Side by side in the chat; one above the other in a narrow place
            // (the browser window) or beside a long site name.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: MFSpacing.s) {
                    declineButton
                    Spacer(minLength: MFSpacing.s)
                    allowForChatButton
                    allowOnceButton
                }
                VStack(alignment: .trailing, spacing: MFSpacing.s) {
                    allowOnceButton
                    allowForChatButton
                    declineButton
                }
                .frame(maxWidth: .infinity, alignment: .trailing)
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
            // Like any key but Return and Escape it also restarts the wait:
            // it may be meant for the message the card interrupted.
            if textScroll.isLong, press.modifiers.isDisjoint(with: [.shift, .option, .control]),
               let steps = ApprovalTextScroll.steps(for: press.key) {
                textPosition.scrollTo(y: textScroll.offset(after: steps))
            }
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
            VStack(alignment: .leading, spacing: MFSpacing.xs) {
                ScrollView {
                    VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                        if let title = request.previewTitle {
                            Text(title).font(MFFont.bodySmallEmphasis).foregroundStyle(MFColor.ink)
                        }
                        ForEach(request.choices) { choiceRow($0) }
                        if let detail = request.previewDetail {
                            Text(detail).font(MFFont.preview).foregroundStyle(MFColor.secondary)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .scrollPosition($textPosition)
                .scrollBounceBehavior(.basedOnSize)
                .onScrollGeometryChange(for: ApprovalTextScroll.self) { geometry in
                    ApprovalTextScroll(offset: geometry.contentOffset.y,
                                       room: geometry.contentSize.height - geometry.containerSize.height)
                } action: { _, now in
                    textScroll = now
                }
                .frame(maxHeight: HarnessMetrics.approvalTextMaxHeight)
                .fixedSize(horizontal: false, vertical: true)
                if !request.choices.isEmpty {
                    Text("\(ticked.count) of \(request.choices.count) chosen")
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.secondary)
                }
                if textScroll.isLong {
                    Text("Scroll to read all of it")
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.preview)
                        .accessibilityHidden(true)
                }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(.horizontal, MFSpacing.m)
        .padding(.vertical, MFSpacing.compact)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.m))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.approvalBorder))
        .accessibilityElement(children: request.choices.isEmpty ? .combine : .contain)
    }

    /// Title and detail wrap and are never cut off: ticking covers both.
    private func choiceRow(_ choice: ToolChoice) -> some View {
        Toggle(isOn: Binding { ticked.contains(choice.id) } set: { isOn in
            if isOn { ticked.insert(choice.id) } else { ticked.remove(choice.id) }
        }) {
            VStack(alignment: .leading, spacing: 0) {
                Text(choice.title).font(MFFont.preview).foregroundStyle(MFColor.ink)
                if !choice.detail.isEmpty {
                    Text(choice.detail).font(MFFont.caption).foregroundStyle(MFColor.secondary)
                }
            }
            .fixedSize(horizontal: false, vertical: true)
        }
        .toggleStyle(.checkbox)
        .padding(.vertical, MFSpacing.xxs)
    }

    // MARK: Buttons

    private var declineButton: some View {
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
    }

    @ViewBuilder
    private var allowForChatButton: some View {
        if request.mayAllowForChat {
            Button(request.allowTitle) { click(.allowForChat) }
                .buttonStyle(.mfSecondary)
                .accessibilityHint(request.allowNote
                    ?? "Allows this tool without asking for the rest of this chat")
        }
    }

    private var allowOnceButton: some View {
        Button {
            click(.allowOnce)
        } label: {
            HStack(spacing: MFSpacing.snug) {
                Text("Allow once")
                Image(systemName: "return").font(MFFont.chip).opacity(0.7)
            }
        }
        .buttonStyle(.mfPrimary)
        .disabled(!request.mayApprove(ticked))
        .accessibilityLabel("Allow once")
        .accessibilityHint(request.mayApprove(ticked) ? "Return" : "Choose at least one first")
    }

    private func click(_ decision: ApprovalDecision) {
        if let decision = ApprovalGate.clickAnswer(decision, armed: keysArmed) { answer(decision) }
    }

    private func answer(_ decision: ApprovalDecision) {
        guard decision == .decline || request.mayApprove(ticked), gate.admit(request) else { return }
        onAnswer(decision, request.choices.isEmpty ? nil : ticked)
    }
}

/// Where a long approval text stands in its scroll view.
struct ApprovalTextScroll: Equatable {
    var offset: CGFloat = 0
    /// How much of the text does not fit.
    var room: CGFloat = 0

    /// Layout rounds, so a point does not make a text long.
    var isLong: Bool { room > 1 }

    /// How far a key moves the text, in arrow presses; nil for other keys.
    static func steps(for key: KeyEquivalent) -> CGFloat? {
        switch key {
        case .downArrow: 1
        case .upArrow: -1
        case .pageDown: 5
        case .pageUp: -5
        case .end: .infinity
        case .home: -.infinity
        default: nil
        }
    }

    /// The place after `steps` arrow presses, down when positive.
    func offset(after steps: CGFloat) -> CGFloat {
        min(max(0, offset + steps * HarnessMetrics.approvalTextStep), max(0, room))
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
