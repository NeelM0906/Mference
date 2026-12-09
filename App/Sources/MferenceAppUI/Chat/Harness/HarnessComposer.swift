import Foundation
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The view-facing models composer v2 reads, one set per chat.
struct HarnessComposerModels {
    var seat: any ModelSeatModel
    var permission: any PermissionSeatModel
    var metrics: any ChatMetricsSource
    var approvals: any ToolApprovalModel
    var queue: any ChatQueueModel

    /// Every model from one object (the preview chat, or one adapter).
    init(_ all: some ModelSeatModel & PermissionSeatModel & ChatMetricsSource & ToolApprovalModel & ChatQueueModel) {
        seat = all
        permission = all
        metrics = all
        approvals = all
        queue = all
    }
}

/// Web or Files beside the permission seat (owner decision D4).
struct ComposerChipState {
    var title: String
    var systemImage: String
    var isOn: Bool
    /// Why it cannot be turned on ("Offline"), or nil.
    var blockedReason: String?
    var accessibilityLabel: String
    var toggle: () -> Void
}

/// Which seat menu hangs over the messages.
enum ComposerMenu: Equatable {
    case model(ModelSeatNavigation.Pane)
    case permission(confirming: Bool)
}

/// What the composer shows around its field.
enum ComposerLayout {
    /// Queued messages stay listed, and editable, while any are left, even
    /// after Stop.
    static func showsQueue(queuedCount: Int) -> Bool { queuedCount > 0 }

    /// The seat menus close while an answer runs: the busy row has no
    /// seats (board 5), switching models would unload the model mid-answer,
    /// and an open menu must not take keys meant for an approval.
    static func visibleMenu(_ menu: ComposerMenu?, isAnswering: Bool) -> ComposerMenu? {
        isAnswering ? nil : menu
    }

    enum QueueAction: Equatable { case edit, steerNow, remove }

    /// A queued message's buttons: Steer now only while an answer runs to
    /// steer; after Stop, Edit and Remove stay.
    static func queueActions(isAnswering: Bool) -> [QueueAction] {
        isAnswering ? [.edit, .steerNow, .remove] : [.edit, .remove]
    }

    /// The field takes focus back once no menu or question covers it, so
    /// Return and Esc Esc keep working without a click.
    static func focusesField(menu: ComposerMenu?, hasPendingApproval: Bool) -> Bool {
        menu == nil && !hasPendingApproval
    }
}

/// Composer v2 (boards 1, 4 and 5): the card with the text and the control row
/// (+, permission seat, Web and Files chips, model seat, send or stop), the
/// metrics row under it. While an answer runs, new messages queue above it;
/// when a tool asks, the question takes the card's place.
struct HarnessComposer: View {
    @Binding var draft: String
    let models: HarnessComposerModels
    var web: ComposerChipState?
    var files: ComposerChipState?
    var canSend: Bool
    var onSend: () -> Void
    var onAttach: () -> Void = {}
    var onManageModels: () -> Void = {}
    var onToolSettings: () -> Void = {}
    @Binding var menu: ComposerMenu?
    @AppStorage(MetricsRowStyle.storageKey) private var metricsStyle: MetricsRowStyle = MetricsRowStyle.defaultStyle
    @State private var keys = BusyComposerKeys()
    @FocusState private var focused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            // A zero-height anchor on the stack's top edge: the seat menus
            // hang from it upward, over the messages (as today's picker).
            Color.clear
                .frame(height: 0)
                .overlay(alignment: .bottomLeading) {
                    if case .permission(let confirming) = shownMenu {
                        PermissionSeatMenu(model: models.permission,
                                           confirming: confirming ? .allowChanges : nil,
                                           onToolSettings: onToolSettings) { menu = nil }
                            .padding(.bottom, MFSpacing.s)
                    }
                }
                .overlay(alignment: .bottomTrailing) {
                    if case .model(let pane) = shownMenu {
                        ModelSeatMenu(model: models.seat, pane: pane, onManageModels: onManageModels) { menu = nil }
                            .padding(.bottom, MFSpacing.s)
                    }
                }
                .padding(.bottom, -MFSpacing.s)
                .zIndex(1)
            if ComposerLayout.showsQueue(queuedCount: models.queue.queued.count) {
                ComposerQueueList(queue: models.queue) { draft = QueuedChatMessage.draftAfterEditing($0, current: draft) }
            }
            if let request = models.approvals.pendingApproval {
                ComposerApprovalCard(request: request, onTyped: { draft += $0 }) {
                    models.approvals.answer(request, with: $0)
                }
                    .id(request.id)
            } else {
                card
            }
            MetricsRow(source: models.metrics, style: metricsStyle)
        }
        .onAppear { focused = fieldTakesFocus }
        .onChange(of: fieldTakesFocus) { _, takes in
            if takes { focused = true }
        }
        .onChange(of: models.queue.isAnswering) { _, answering in
            menu = ComposerLayout.visibleMenu(menu, isAnswering: answering)
            // An Escape from the last answer never counts toward stopping this one.
            keys = BusyComposerKeys()
        }
    }

    private var shownMenu: ComposerMenu? {
        ComposerLayout.visibleMenu(menu, isAnswering: models.queue.isAnswering)
    }

    private var fieldTakesFocus: Bool {
        ComposerLayout.focusesField(menu: shownMenu, hasPendingApproval: models.approvals.pendingApproval != nil)
    }

    private var card: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            TextField(models.queue.isAnswering ? "Add to the queue" : "Message Mference",
                      text: $draft, axis: .vertical)
                .textFieldStyle(.plain)
                .font(MFFont.body)
                .foregroundStyle(MFColor.ink)
                .lineLimit(ChatMetrics.composerLines)
                .focused($focused)
                .onSubmit { submit(.returnKey) }
                .onKeyPress(.return, phases: .down) { press in
                    guard press.modifiers.contains(.command) else { return .ignored }
                    submit(.commandReturn)
                    return .handled
                }
                .onKeyPress(.escape) {
                    // Idle with no menu open, Escape is not the composer's.
                    guard models.queue.isAnswering || menu != nil else { return .ignored }
                    submit(.escape)
                    return .handled
                }
                .accessibilityLabel("Message")
                .accessibilityHint(models.queue.isAnswering ? BusyComposerKeys.hint : "")
            if models.queue.isAnswering {
                busyRow
            } else {
                controlRow
            }
        }
        .padding(.leading, MFSpacing.m)
        .padding(.trailing, MFSpacing.m)
        .padding(.top, MFSpacing.m)
        .padding(.bottom, MFSpacing.compact)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.xl))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.xl).strokeBorder(MFColor.hairlineStrong))
        .shadow(color: MFColor.ink.opacity(0.06), radius: MFSpacing.l, y: MFSpacing.snug)
    }

    private var controlRow: some View {
        HStack(spacing: MFSpacing.snug) {
            Button(action: onAttach) {
                Image(systemName: "plus")
                    .font(MFFont.calloutEmphasis)
                    .foregroundStyle(MFColor.secondary)
                    .frame(width: ChatMetrics.controlHeight, height: ChatMetrics.controlHeight)
                    .overlay(Circle().strokeBorder(MFColor.hairline))
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Attach files")
            PermissionSeatButton(model: models.permission, isOpen: isPermissionOpen) {
                menu = isPermissionOpen ? nil : .permission(confirming: false)
            }
            Rectangle()
                .fill(MFColor.hairline)
                .frame(width: ChatMetrics.hairlineWidth, height: HarnessMetrics.seatDividerHeight)
                .accessibilityHidden(true)
            if let web { chip(web) }
            if let files { chip(files) }
            Spacer(minLength: MFSpacing.s)
            ModelSeatButton(model: models.seat, isOpen: isModelOpen) {
                menu = isModelOpen ? nil : .model(.root)
            }
            Button {
                menu = nil
                onSend()
            } label: {
                Image(systemName: "arrow.up")
                    .font(MFFont.bodyEmphasis)
                    .foregroundStyle(MFColor.onInk)
                    .frame(width: ChatMetrics.sendSize, height: ChatMetrics.sendSize)
                    .background(MFColor.ink.opacity(canSend ? 1 : 0.35), in: Circle())
            }
            .buttonStyle(.plain)
            .disabled(!canSend)
            .accessibilityLabel("Send")
        }
    }

    private var busyRow: some View {
        HStack(spacing: MFSpacing.s) {
            Text(BusyComposerKeys.hint)
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
                .lineLimit(1)
                .accessibilityHidden(true)
            Spacer(minLength: MFSpacing.s)
            Button("Answer now") { models.queue.answerNow() }
                .buttonStyle(.mfSecondary)
                .accessibilityHint("Stops using tools and answers from what it has")
            Button {
                models.queue.stop()
            } label: {
                Image(systemName: "stop.fill")
                    .font(MFFont.calloutEmphasis)
                    .foregroundStyle(MFColor.onInk)
                    .frame(width: ChatMetrics.sendSize, height: ChatMetrics.sendSize)
                    .background(MFColor.ink, in: Circle())
            }
            .buttonStyle(.plain)
            .keyboardShortcut(".", modifiers: .command)
            .accessibilityLabel("Stop")
            .accessibilityHint("Escape twice, or Command period. Keeps what was already written")
        }
    }

    private func chip(_ state: ComposerChipState) -> some View {
        let isOn = state.isOn && state.blockedReason == nil
        return Button(action: state.toggle) {
            HStack(spacing: MFSpacing.snug) {
                Image(systemName: state.systemImage).imageScale(.small)
                Text(state.blockedReason ?? "\(state.title) \(isOn ? "on" : "off")")
            }
            .font(MFFont.chip)
            .foregroundStyle(isOn ? MFColor.accentStrong : state.blockedReason == nil ? MFColor.secondary : MFColor.tertiary)
            .padding(.horizontal, MFSpacing.compact)
            .frame(height: ChatMetrics.controlHeight)
            .background(isOn ? MFColor.accentFill : MFColor.surface, in: Capsule())
            .overlay(Capsule().strokeBorder(isOn ? .clear : MFColor.hairline))
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .disabled(state.blockedReason != nil)
        .accessibilityLabel(state.accessibilityLabel)
        .accessibilityValue(state.blockedReason ?? (isOn ? "On" : "Off"))
        .accessibilityAddTraits(.isToggle)
    }

    private var isModelOpen: Bool { if case .model = menu { true } else { false } }
    private var isPermissionOpen: Bool { if case .permission = menu { true } else { false } }

    private func submit(_ key: BusyComposerKeys.Key) {
        let hasText = !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        switch ComposerSubmit.route(key, isAnswering: models.queue.isAnswering, canSend: canSend, hasText: hasText,
                                    keys: &keys, at: ProcessInfo.processInfo.systemUptime) {
        case .none: break
        case .send:
            menu = nil
            onSend()
        case .closeMenu: menu = nil
        case .queue:
            models.queue.enqueue(draft)
            draft = ""
        case .steer:
            models.queue.steer(draft)
            draft = ""
        case .stop:
            models.queue.stop()
        }
    }
}
