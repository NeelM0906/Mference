import AppKit
import Foundation
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The view-facing models composer v2 reads, one set per chat.
struct HarnessComposerModels {
    var seat: any ModelSeatModel
    /// Nil until the tool pipeline reads it: no permission seat shows.
    var permission: (any PermissionSeatModel)?
    var metrics: any ChatMetricsSource
    /// Nil until the tool pipeline asks: no question card shows.
    var approvals: (any ToolApprovalModel)?
    var queue: any ChatQueueModel

    /// Every model from one object (the preview chat, or one adapter).
    init(_ all: some ModelSeatModel & PermissionSeatModel & ChatMetricsSource & ToolApprovalModel & ChatQueueModel) {
        seat = all
        permission = all
        metrics = all
        approvals = all
        queue = all
    }

    /// The live chat before the tool pipeline: the model seat, the metrics
    /// row and the queue, without the permission seat or approvals.
    init(chat: some ModelSeatModel & ChatMetricsSource & ChatQueueModel) {
        seat = chat
        permission = nil
        metrics = chat
        approvals = nil
        queue = chat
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
    var accessibilityHint: String = ""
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

    enum QueueAction: Equatable { case edit, steerNow, sendNow, remove }

    /// A queued message's buttons: Steer now while an answer runs to steer.
    /// Stop keeps the queue: then Send now while no chat answers, so a
    /// message with files (which Edit cannot take back) can still go.
    static func queueActions(isAnswering: Bool, canSendNow: Bool = false) -> [QueueAction] {
        if isAnswering { return [.edit, .steerNow, .remove] }
        return canSendNow ? [.edit, .sendNow, .remove] : [.edit, .remove]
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
    var placeholder = "Message Mference"
    /// Files waiting to be sent, above the text.
    var attachments: AnyView?
    /// Replaces the plain + button (the live chat's Add files / Add images menu).
    var attachControl: AnyView?
    /// ⌘V while the field has focus: true when it attached what the
    /// clipboard holds (a file, a picture); text still pastes.
    var pasteAttachment: (() -> Bool)?
    var onAttach: () -> Void = {}
    var onManageModels: () -> Void = {}
    var onToolSettings: (() -> Void)? = {}
    @Binding var menu: ComposerMenu?
    /// On Today the menu opens over the board. In a conversation it opens above the card.
    var homeHeight: CGFloat? = nil
    @AppStorage(MetricsRowStyle.storageKey) private var metricsStyle: MetricsRowStyle = MetricsRowStyle.defaultStyle
    @State private var keys = BusyComposerKeys()
    @State private var pasteMonitor: Any?
    @FocusState private var focused: Bool
    /// The space above the composer in the chat detail, for the menus that
    /// hang upward from it.
    @State private var spaceAbove: CGFloat?
    @State private var composerHeight: CGFloat = 126

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            if ComposerLayout.showsQueue(queuedCount: models.queue.queued.count) {
                ComposerQueueList(queue: models.queue) { draft = QueuedChatMessage.draftAfterEditing($0, current: draft) }
            }
            if let approvals = models.approvals, let request = approvals.pendingApproval {
                ComposerApprovalCard(request: request, onTyped: { draft += $0 }) {
                    approvals.answer(request, with: $0)
                }
                    .id(request.id)
            } else {
                card
            }
            MetricsRow(source: models.metrics, style: metricsStyle)
        }
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(SeatMenuRoom.space)) } action: { frame in
            spaceAbove = frame.minY
            composerHeight = frame.height
        }
        .overlay(alignment: isPermissionOpen ? .topLeading : .topTrailing) {
            let room = homeHeight.map { $0 - (spaceAbove ?? 0) - MFSpacing.s }
            Group {
                if case .permission(let confirming) = shownMenu, let permission = models.permission {
                    PermissionSeatMenu(model: permission, confirming: confirming ? .allowChanges : nil,
                                       onToolSettings: onToolSettings) { menu = nil }
                } else if case .model(let pane) = shownMenu {
                    ModelSeatMenu(model: models.seat, pane: pane, onManageModels: onManageModels,
                                  listMaxHeight: SeatMenuRoom.listMaxHeight(spaceAbove: room.map { $0 - composerHeight } ?? spaceAbove)) {
                        menu = nil
                    }
                }
            }
            .fixedSize(horizontal: false, vertical: true)
            .alignmentGuide(.top) { [composerHeight] dimensions in
                SeatMenuRoom.topGuide(homeRoom: room, composer: composerHeight, menu: dimensions.height)
            }
        }
        .onAppear {
            focused = fieldTakesFocus
            installPasteMonitor()
        }
        .onDisappear(perform: removePasteMonitor)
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
        ComposerLayout.focusesField(menu: shownMenu, hasPendingApproval: models.approvals?.pendingApproval != nil)
    }

    /// ⌘V with a file or a picture on the clipboard attaches it. A key
    /// monitor, because the field's own editor takes paste before a SwiftUI
    /// paste handler would see it.
    private func installPasteMonitor() {
        guard pasteMonitor == nil, pasteAttachment != nil else { return }
        pasteMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            let isPaste = event.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command
                && event.charactersIgnoringModifiers?.lowercased() == "v"
            guard isPaste else { return event }
            let attached = MainActor.assumeIsolated { () -> Bool in
                guard focused, let pasteAttachment else { return false }
                return pasteAttachment()
            }
            return attached ? nil : event
        }
    }

    private func removePasteMonitor() {
        if let pasteMonitor { NSEvent.removeMonitor(pasteMonitor) }
        pasteMonitor = nil
    }

    private var card: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            if let attachments { attachments }
            TextField(models.queue.isAnswering ? "Add to the queue" : placeholder,
                      text: $draft, axis: .vertical)
                .textFieldStyle(.plain)
                .font(MFFont.body)
                .foregroundStyle(MFColor.ink)
                .lineLimit(ChatMetrics.composerLines)
                .focused($focused)
                .onKeyPress(keys: ComposerReturnKey.keys, phases: [.down, .repeat]) { press in
                    let editor = NSApp.keyWindow?.firstResponder as? NSTextView
                    switch ComposerReturnKey.action(modifiers: press.modifiers,
                                                    composing: editor?.hasMarkedText() == true,
                                                    isRepeat: press.phase == .repeat) {
                    case .passThrough:
                        return .ignored
                    case .swallow:
                        return .handled
                    case .newline:
                        // At the caret, replacing any selection, with undo.
                        if let editor { editor.insertNewlineIgnoringFieldEditor(nil) }
                        else { draft = ComposerReturnKey.appendingNewline(to: draft) }
                        return .handled
                    case .submit(let key):
                        submit(key)
                        return .handled
                    }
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
        .shadow(color: MFColor.ink.opacity(0.055), radius: MFSpacing.m, y: MFSpacing.xs)
        .shadow(color: MFColor.ink.opacity(0.06), radius: MFSpacing.l, y: MFSpacing.snug)
    }

    private var controlRow: some View {
        HStack(spacing: MFSpacing.snug) {
            if let attachControl {
                attachControl
            } else {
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
            }
            if let permission = models.permission {
                PermissionSeatButton(model: permission, isOpen: isPermissionOpen) {
                    menu = isPermissionOpen ? nil : .permission(confirming: false)
                }
                Rectangle()
                    .fill(MFColor.hairline)
                    .frame(width: ChatMetrics.hairlineWidth, height: HarnessMetrics.seatDividerHeight)
                    .accessibilityHidden(true)
            }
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
                    .background(MFColor.accentStrong.opacity(canSend ? 1 : 0.35), in: Circle())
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
            // Web answers only: other answers show Stop alone.
            if models.queue.canAnswerNow {
                Button("Answer now") { models.queue.answerNow() }
                    .buttonStyle(.mfSecondary)
                    .accessibilityHint("Stops using tools and answers from what it has")
            }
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
        .accessibilityHint(state.accessibilityHint)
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
            // The text stays when it could not queue (a file still being read).
            if models.queue.enqueue(draft) { draft = "" }
        case .steer:
            if models.queue.steer(draft) { draft = "" }
        case .stop:
            models.queue.stop()
        }
    }
}
