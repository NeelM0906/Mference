import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The permission seat's trigger: "✋ Ask first ⌄" (board 3).
struct PermissionSeatButton: View {
    let model: any PermissionSeatModel
    let isOpen: Bool
    let action: () -> Void

    var body: some View {
        let mode = model.permissionMode
        Button(action: action) {
            HStack(spacing: MFSpacing.snug) {
                Image(systemName: mode.systemImage)
                    .imageScale(.small)
                Text(mode.title)
                    .font(MFFont.calloutEmphasis)
                Image(systemName: isOpen ? "chevron.up" : "chevron.down")
                    .imageScale(.small)
                    .foregroundStyle(MFColor.tertiary)
            }
            .lineLimit(1)
            .foregroundStyle(MFColor.ink)
            .padding(.horizontal, MFSpacing.s)
            .frame(height: ChatMetrics.controlHeight)
            .background(isOpen ? MFColor.fill : .clear, in: Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help("What this chat's tools may do without asking")
        .accessibilityLabel("Permission: \(mode.title)")
        .accessibilityHint(mode.summary)
    }
}

/// The permission seat's menu (board 3): the three modes, a one-time
/// confirmation for Allow changes, and a link to Settings › Tools.
struct PermissionSeatMenu: View {
    let model: any PermissionSeatModel
    /// Nil hides the link (Settings › Tools not shown yet).
    var onToolSettings: (() -> Void)?
    let onClose: () -> Void
    @State private var highlight: Int
    @State private var confirming: ComposerPermissionMode?
    @State private var resetting = false
    @FocusState private var focused: Bool

    init(model: any PermissionSeatModel, confirming: ComposerPermissionMode? = nil,
         onToolSettings: (() -> Void)? = {}, onClose: @escaping () -> Void) {
        self.model = model
        self.onToolSettings = onToolSettings
        self.onClose = onClose
        _confirming = State(initialValue: confirming)
        _highlight = State(initialValue: ComposerPermissionMode.allCases.firstIndex(of: model.permissionMode) ?? 0)
    }

    private let modes = ComposerPermissionMode.allCases

    var body: some View {
        Group {
            if let confirming {
                confirmation(confirming)
            } else {
                list
            }
        }
        .frame(width: HarnessMetrics.seatMenuWidth)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline))
        .shadow(color: MFColor.ink.opacity(0.10), radius: MFSpacing.xl, y: MFSpacing.l)
        .focusable()
        .focusEffectDisabled()
        .focused($focused)
        .onAppear { focused = true }
        .onChange(of: model.permissionConversation) { onClose() }
        .onKeyPress(.upArrow) {
            guard confirming == nil else { return .ignored }
            highlight = max(0, highlight - 1)
            return .handled
        }
        .onKeyPress(.downArrow) {
            guard confirming == nil else { return .ignored }
            highlight = min(modes.count - 1, highlight + 1)
            return .handled
        }
        .onKeyPress(.return) {
            if case .pick(let mode) = PermissionSeatKeys.returnKey(confirming: confirming, highlighted: modes[highlight]) {
                pick(mode)
            }
            return .handled
        }
        .onExitCommand {
            if confirming != nil { confirming = nil } else { onClose() }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Permission for this chat")
        .accessibilityAddTraits(.isModal)
    }

    private var list: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(modes.enumerated()), id: \.element) { index, mode in
                row(mode, index: index)
            }
            Rectangle()
                .fill(MFColor.hairlineFaint)
                .frame(height: ChatMetrics.hairlineWidth)
                .padding(.horizontal, MFSpacing.xs)
                .padding(.vertical, MFSpacing.snug)
            if let mode = model.resetMode {
                Button("Reset to default (\(mode.title))") {
                    resetting = true
                    if mode.needsConfirmation && mode != model.permissionMode {
                        confirming = mode
                    } else {
                        apply(mode)
                    }
                }
                .buttonStyle(.plain)
                .font(MFFont.caption.weight(.medium))
                .foregroundStyle(MFColor.accent)
                .padding(.horizontal, MFSpacing.compact)
                .padding(.bottom, MFSpacing.snug)
            }
            if let onToolSettings {
                Button("Tool settings…") {
                    onClose()
                    onToolSettings()
                }
                .buttonStyle(.plain)
                .font(MFFont.caption.weight(.medium))
                .foregroundStyle(MFColor.accent)
                .padding(.horizontal, MFSpacing.compact)
                .padding(.bottom, MFSpacing.snug)
                .accessibilityHint("Opens Settings › Tools")
            }
        }
        .padding(MFSpacing.snug)
    }

    private func row(_ mode: ComposerPermissionMode, index: Int) -> some View {
        let isCurrent = mode == model.permissionMode
        return Button {
            pick(mode)
        } label: {
            HStack(alignment: .top, spacing: MFSpacing.compact) {
                Image(systemName: mode.systemImage)
                    .foregroundStyle(isCurrent ? MFColor.ink : MFColor.secondary)
                    .frame(width: MFSpacing.l)
                    .padding(.top, MFSpacing.xxs / 2)
                VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                    Text(mode.title)
                        .font(isCurrent ? MFFont.calloutEmphasis : MFFont.callout)
                        .foregroundStyle(MFColor.ink)
                    Text(mode.summary)
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
                Image(systemName: "checkmark")
                    .font(MFFont.chip)
                    .foregroundStyle(MFColor.ink)
                    .opacity(isCurrent ? 1 : 0)
                    .padding(.top, MFSpacing.xxs)
            }
            .padding(.horizontal, MFSpacing.compact)
            .padding(.vertical, MFSpacing.s + 1)
            .background(isCurrent || highlight == index ? MFColor.fill : .clear,
                        in: RoundedRectangle(cornerRadius: MFRadius.m))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.m))
        }
        .buttonStyle(.plain)
        .onHover { if $0 { highlight = index } }
        .accessibilityLabel(mode.title)
        .accessibilityHint(mode.summary)
        .accessibilityAddTraits(isCurrent ? .isSelected : [])
    }

    private func confirmation(_ mode: ComposerPermissionMode) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(ComposerPermissionMode.confirmationTitle)
                .font(MFFont.bodySmallEmphasis)
                .foregroundStyle(MFColor.ink)
                .accessibilityAddTraits(.isHeader)
            Text(ComposerPermissionMode.confirmationMessage)
                .font(MFFont.preview)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, MFSpacing.snug)
                .padding(.bottom, MFSpacing.compact)
            HStack(spacing: MFSpacing.s) {
                Spacer(minLength: 0)
                Button("Cancel") { confirming = nil }
                    .buttonStyle(.mfSecondary)
                Button(mode.title) { apply(mode) }
                    .buttonStyle(.mfPrimary)
            }
        }
        .padding(MFSpacing.comfortable)
    }

    private func pick(_ mode: ComposerPermissionMode) {
        resetting = false
        switch PermissionSeatPick.resolve(mode, current: model.permissionMode,
                                          confirmedBefore: model.hasConfirmedAllowChanges) {
        case .nothing: onClose()
        case .confirm(let target): confirming = target
        case .apply(let target): apply(target)
        }
    }

    private func apply(_ mode: ComposerPermissionMode) {
        if resetting {
            if model.resetMode == mode { model.resetPermissionMode() }
        } else {
            model.setPermissionMode(mode)
        }
        confirming = nil
        onClose()
    }
}
