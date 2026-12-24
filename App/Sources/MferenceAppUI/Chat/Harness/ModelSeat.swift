import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Composer v2 sizes measured from the design canvas (`ModelSeat`,
/// `PermissionSeat`, `Metrics`, `Approval`, `LongChat` boards, CSS px =
/// points). Color, type, spacing and radius come from `MferenceDesign`.
enum HarnessMetrics {
    /// The seat menus (300 points; the board's 290 px plus the scroll inset) and their rows (`height: 36px`, 30 for models).
    static let seatMenuWidth: CGFloat = 300
    static let seatRootRowHeight: CGFloat = 36
    static let seatModelRowHeight: CGFloat = 30
    static let seatMenuMaxHeight: CGFloat = 470
    /// The "/" menu (`max-width: 360px`) and its icon tile (`34px`).
    static let slashMenuWidth: CGFloat = 360
    static let slashIconTile: CGFloat = 34
    /// The check in front of the current choice.
    static let checkWidth: CGFloat = 14
    /// A metrics pill (`height: 24px`) and its panel.
    static let metricHeight: CGFloat = 24
    static let metricIcon: CGFloat = 13
    static let metricPanelWidth: CGFloat = 300
    /// The context bar and its legend swatch.
    static let contextBarHeight: CGFloat = 8
    static let swatch: CGFloat = 8
    /// The ring's stroke.
    static let ringStroke: CGFloat = 2
    /// The coloured edge of an approval's preview (`width: 4px`).
    static let previewEdge: CGFloat = 4
    /// The tallest an approval's text gets before it scrolls: with nothing
    /// queued, the question and the buttons then fit in the smallest window.
    /// An arrow key moves the text by a step, about two lines.
    static let approvalTextMaxHeight: CGFloat = 220
    static let approvalTextStep: CGFloat = 36
    /// Queue row buttons and one-line tool rows (`height: 26px`).
    static let smallButtonHeight: CGFloat = 26
    static let toolRowHeight: CGFloat = 26
    /// Tool rows are indented under the group's chevron.
    static let toolRowIndent: CGFloat = 22
    /// The divider between the permission seat and the chips.
    static let seatDividerHeight: CGFloat = 16
    /// Rows that cannot be picked right now.
    static let disabledOpacity: Double = 0.5
}

/// The model trigger shows the active model and optional thinking level.
struct ModelSeatButton: View {
    let model: any ModelSeatModel
    let isOpen: Bool
    let action: () -> Void

    private var detail: String? {
        ModelSeatList.triggerDetail(thinking: model.thinking, choices: model.thinkingChoices)
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: MFSpacing.snug) {
                Text(model.currentModel.shortName)
                    .font(MFFont.calloutEmphasis)
                    .foregroundStyle(MFColor.ink)
                if let detail {
                    Text(detail)
                        .font(MFFont.callout)
                        .foregroundStyle(MFColor.tertiary)
                }
                Image(systemName: isOpen ? "chevron.up" : "chevron.down")
                    .imageScale(.small)
                    .foregroundStyle(MFColor.tertiary)
            }
            .lineLimit(1)
            .padding(.horizontal, MFSpacing.s)
            .frame(height: ChatMetrics.controlHeight)
            .background(isOpen ? MFColor.fill : .clear, in: Capsule())
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help(model.currentModel.name)
        .accessibilityLabel("Model: \(model.currentModel.shortName)\(detail.map { ", \($0.lowercased())" } ?? "")")
        .accessibilityHint("Choose the model and thinking for this chat")
        .accessibilityValue(isOpen ? "Open" : "")
    }
}

/// The model seat's menu (board 2): Model › and Thinking › rows, each
/// drilling into its own list. Arrows move, Return or Tab picks, Escape goes
/// back, then closes.
/// How tall the model list may grow in a menu hanging upward from the
/// composer: the space above it, less the pane's header and search field,
/// within the usual cap and never shorter than a few rows (review R1-1: a
/// centered composer has half the room).
enum SeatMenuRoom {
    static let paneChrome: CGFloat = 120
    static let minimumList: CGFloat = 4 * HarnessMetrics.seatModelRowHeight
    /// The chat detail's coordinate space, where the composer measures it.
    nonisolated static let space = "chat-detail"

    /// Align below Today’s composer, moving only the menu up if a tall draft leaves little room.
    nonisolated static func topGuide(homeRoom: CGFloat?, composer: CGFloat, menu: CGFloat) -> CGFloat {
        guard let homeRoom else { return menu + MFSpacing.s }
        return -min(composer, homeRoom - menu)
    }

    static func listMaxHeight(spaceAbove: CGFloat?) -> CGFloat {
        guard let spaceAbove else { return HarnessMetrics.seatMenuMaxHeight }
        return min(HarnessMetrics.seatMenuMaxHeight, max(minimumList, spaceAbove - paneChrome))
    }
}

struct ModelSeatMenu: View {
    let model: any ModelSeatModel
    var onManageModels: () -> Void = {}
    /// The model list's cap: `SeatMenuRoom.listMaxHeight`.
    var listMaxHeight: CGFloat = HarnessMetrics.seatMenuMaxHeight
    let onClose: () -> Void
    @State private var navigation: ModelSeatNavigation
    @State private var query = ""
    @State private var hovered: Int?
    @FocusState private var focus: Focus?
    @AppStorage(ModelPickerGrouping.storageKey) private var grouping: ModelPickerGrouping = .size

    private enum Focus: Hashable { case menu, search }

    init(model: any ModelSeatModel, pane: ModelSeatNavigation.Pane = .root,
         onManageModels: @escaping () -> Void = {},
         listMaxHeight: CGFloat = HarnessMetrics.seatMenuMaxHeight, onClose: @escaping () -> Void) {
        self.model = model
        self.onManageModels = onManageModels
        self.listMaxHeight = listMaxHeight
        self.onClose = onClose
        // A drilled pane opens on its current choice.
        let highlight: Int = switch pane {
        case .root: 0
        case .models:
            ModelSeatList.rows(ModelSeatList.sections(for: model.offeredModels, grouping: Self.storedGrouping, query: ""))
                .firstIndex(of: model.currentModel) ?? 0
        case .thinking: model.thinkingChoices.firstIndex(of: model.thinking) ?? 0
        }
        _navigation = State(initialValue: ModelSeatNavigation(pane: pane, highlight: highlight))
    }

    private static var storedGrouping: ModelPickerGrouping {
        UserDefaults.standard.string(forKey: ModelPickerGrouping.storageKey).flatMap(ModelPickerGrouping.init) ?? .size
    }

    static let switchingNote = "Switching unloads the current model first."

    private var showsThinking: Bool { !model.thinkingChoices.isEmpty }
    private var showsSearch: Bool { ModelSeatList.showsSearch(modelCount: model.offeredModels.count) }
    private var sections: [ModelPickerGrouping.Section] {
        ModelSeatList.sections(for: model.offeredModels, grouping: grouping, query: query)
    }
    private var modelRows: [AppModel] { ModelSeatList.rows(sections) }

    private var rowCount: Int {
        switch navigation.pane {
        case .root: ModelSeatNavigation.rootRows(showsThinking: showsThinking).count
        case .models: modelRows.count
        case .thinking: model.thinkingChoices.count
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            switch navigation.pane {
            case .root: rootPane
            case .models: modelsPane
            case .thinking: thinkingPane
            }
        }
        .padding(MFSpacing.snug)
        .frame(width: HarnessMetrics.seatMenuWidth)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline))
        .shadow(color: MFColor.ink.opacity(0.10), radius: MFSpacing.xl, y: MFSpacing.l)
        .focusable()
        .focusEffectDisabled()
        .focused($focus, equals: .menu)
        .onKeyPress(.upArrow) { handle(.up) }
        .onKeyPress(.downArrow) { handle(.down) }
        .onKeyPress(.return) { handle(.pick) }
        .onKeyPress(.tab) { handle(.pick) }
        .onExitCommand { _ = handle(.back) }
        .onAppear { focusCurrentPane() }
        .onChange(of: navigation.pane) { focusCurrentPane() }
        .onChange(of: query) { navigation.highlight = 0 }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Model and thinking")
        .accessibilityAddTraits(.isModal)
    }

    // MARK: Panes

    private var rootPane: some View {
        VStack(alignment: .leading, spacing: 0) {
            rootRow(index: 0, title: "Model", value: model.currentModel.shortName) { open(.models) }
            if showsThinking {
                rootRow(index: 1, title: "Thinking", value: model.thinking.title) { open(.thinking) }
            }
            divider
            Text(Self.switchingNote)
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
                .padding(.horizontal, MFSpacing.compact)
                .padding(.top, MFSpacing.snug)
                .padding(.bottom, MFSpacing.xs)
            Button("Manage models") {
                onClose()
                onManageModels()
            }
            .buttonStyle(.plain)
            .font(MFFont.caption.weight(.medium))
            .foregroundStyle(MFColor.accent)
            .padding(.horizontal, MFSpacing.compact)
            .padding(.bottom, MFSpacing.snug)
        }
    }

    private func rootRow(index: Int, title: String, value: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: MFSpacing.s) {
                Text(title).foregroundStyle(MFColor.ink)
                Spacer(minLength: MFSpacing.s)
                Text(value).foregroundStyle(MFColor.secondary)
                Image(systemName: "chevron.right").imageScale(.small).foregroundStyle(MFColor.secondary)
            }
            .font(MFFont.callout)
            .padding(.horizontal, MFSpacing.compact)
            .frame(height: HarnessMetrics.seatRootRowHeight)
            .background(isHighlighted(index) ? MFColor.fill : .clear, in: RoundedRectangle(cornerRadius: MFRadius.m))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.m))
        }
        .buttonStyle(.plain)
        .onHover { if $0 { navigation.highlight = index } }
        .accessibilityLabel(title)
        .accessibilityValue(value)
        .accessibilityHint("Opens the \(title.lowercased()) list")
    }

    private var modelsPane: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: MFSpacing.snug) {
                backButton
                if showsSearch {
                    TextField("Search models", text: $query)
                        .textFieldStyle(.plain)
                        .font(MFFont.preview)
                        .foregroundStyle(MFColor.ink)
                        .focused($focus, equals: .search)
                        .onSubmit { _ = handle(.pick) }
                        .onKeyPress(.upArrow) { handle(.up) }
                        .onKeyPress(.downArrow) { handle(.down) }
                        .onKeyPress(.tab) { handle(.pick) }
                        .accessibilityLabel("Search models")
                } else {
                    Text("Model").font(MFFont.preview).foregroundStyle(MFColor.secondary)
                }
            }
            .padding(.horizontal, MFSpacing.snug)
            .padding(.top, MFSpacing.xs)
            .padding(.bottom, MFSpacing.snug)
            ScrollViewReader { scroll in
                HarnessScroll {
                    VStack(alignment: .leading, spacing: 0) {
                        let rows = modelRows
                        ForEach(sections) { section in
                            Text(section.title.uppercased())
                                .font(MFFont.sectionHeader)
                                .tracking(MFFont.sectionHeaderTracking)
                                .foregroundStyle(MFColor.tertiary)
                                .padding(.horizontal, MFSpacing.compact)
                                .padding(.top, MFSpacing.s)
                                .padding(.bottom, MFSpacing.xxs)
                                .accessibilityAddTraits(.isHeader)
                            ForEach(section.models) { item in
                                modelRow(item, index: rows.firstIndex(of: item) ?? 0).id(item)
                            }
                        }
                        if rows.isEmpty {
                            Text("No model matches “\(query)”.")
                                .font(MFFont.caption)
                                .foregroundStyle(MFColor.tertiary)
                                .padding(MFSpacing.compact)
                        }
                    }
                }
                .onChange(of: navigation.highlight, initial: true) { _, index in
                    if modelRows.indices.contains(index) { scroll.scrollTo(modelRows[index]) }
                }
            }
            .frame(maxHeight: listMaxHeight)
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func modelRow(_ item: AppModel, index: Int) -> some View {
        let fact = model.fact(for: item)
        let isCurrent = item == model.currentModel
        return Button {
            pick(item)
        } label: {
            HStack(spacing: MFSpacing.s) {
                check(isCurrent)
                Text(item.shortName)
                    .font(isCurrent ? MFFont.calloutEmphasis : MFFont.callout)
                    .foregroundStyle(MFColor.ink)
                if item.isPreview {
                    MFBadge(.preview)
                }
                Spacer(minLength: MFSpacing.s)
                Text(fact.title)
                    .font(MFFont.chip)
                    .foregroundStyle(Self.factColor(fact))
            }
            .lineLimit(1)
            .padding(.horizontal, MFSpacing.compact)
            .frame(height: HarnessMetrics.seatModelRowHeight)
            .background(isHighlighted(index) || isCurrent ? MFColor.fill : .clear,
                        in: RoundedRectangle(cornerRadius: MFRadius.m))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.m))
            .opacity(fact.isPickable || fact.opensLibrary ? 1 : HarnessMetrics.disabledOpacity)
        }
        .buttonStyle(.plain)
        .disabled(!fact.isPickable && !fact.opensLibrary)
        .onHover { if $0 { navigation.highlight = index } }
        .help(fact.opensLibrary ? "Open Models to manage \(item.name)" : item.summary)
        .accessibilityLabel("\(item.shortName)\(item.isPreview ? ", preview" : "")")
        .accessibilityValue(fact.title)
        .accessibilityAddTraits(isCurrent ? .isSelected : [])
    }

    static func factColor(_ fact: ModelSeatFact) -> Color {
        switch fact {
        case .loaded: MFColor.success
        case .download, .manage: MFColor.accent
        case .unavailable: MFColor.danger
        case .onThisMac, .loading, .unloading: MFColor.tertiary
        }
    }

    private var thinkingPane: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: MFSpacing.snug) {
                backButton
                Text("Thinking").font(MFFont.preview).foregroundStyle(MFColor.secondary)
            }
            .padding(.horizontal, MFSpacing.snug)
            .padding(.top, MFSpacing.xs)
            .padding(.bottom, MFSpacing.snug)
            ForEach(Array(model.thinkingChoices.enumerated()), id: \.element) { index, level in
                let isCurrent = level == model.thinking
                Button {
                    model.setThinking(level)
                    onClose()
                } label: {
                    HStack(alignment: .top, spacing: MFSpacing.s) {
                        check(isCurrent).padding(.top, MFSpacing.xxs)
                        VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                            Text(level.title)
                                .font(isCurrent ? MFFont.calloutEmphasis : MFFont.callout)
                                .foregroundStyle(MFColor.ink)
                            Text(level.summary)
                                .font(MFFont.caption)
                                .foregroundStyle(MFColor.tertiary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, MFSpacing.compact)
                    .padding(.vertical, MFSpacing.s)
                    .background(isHighlighted(index) || isCurrent ? MFColor.fill : .clear,
                                in: RoundedRectangle(cornerRadius: MFRadius.m))
                    .contentShape(RoundedRectangle(cornerRadius: MFRadius.m))
                }
                .buttonStyle(.plain)
                .onHover { if $0 { navigation.highlight = index } }
                .accessibilityLabel("Thinking \(level.title.lowercased())")
                .accessibilityHint(level.summary)
                .accessibilityAddTraits(isCurrent ? .isSelected : [])
            }
            Text("Applies from your next message.")
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
                .padding(.horizontal, MFSpacing.compact)
                .padding(.vertical, MFSpacing.snug)
        }
    }

    // MARK: Pieces

    private var backButton: some View {
        Button {
            _ = handle(.back)
        } label: {
            Image(systemName: "chevron.left")
                .imageScale(.small)
                .foregroundStyle(MFColor.tertiary)
                .frame(width: HarnessMetrics.checkWidth, height: HarnessMetrics.checkWidth)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Back")
    }

    private func check(_ isOn: Bool) -> some View {
        Image(systemName: "checkmark")
            .font(MFFont.chip)
            .foregroundStyle(MFColor.ink)
            .opacity(isOn ? 1 : 0)
            .frame(width: HarnessMetrics.checkWidth)
            .accessibilityHidden(true)
    }

    private var divider: some View {
        Rectangle()
            .fill(MFColor.hairlineFaint)
            .frame(height: ChatMetrics.hairlineWidth)
            .padding(.horizontal, MFSpacing.xs)
            .padding(.vertical, MFSpacing.snug)
    }

    private func isHighlighted(_ index: Int) -> Bool { navigation.highlight == index }

    // MARK: Actions

    private func handle(_ key: ModelSeatNavigation.Key) -> KeyPress.Result {
        switch navigation.handle(key, rowCount: rowCount, showsThinking: showsThinking) {
        case .none: break
        case .open(let pane): open(pane)
        case .pickModel(let index):
            let rows = modelRows
            if rows.indices.contains(index) { pick(rows[index]) }
        case .pickThinking(let index):
            let choices = model.thinkingChoices
            if choices.indices.contains(index) {
                model.setThinking(choices[index])
                onClose()
            }
        case .close: onClose()
        }
        return .handled
    }

    private func open(_ pane: ModelSeatNavigation.Pane) {
        query = ""
        let index: Int = switch pane {
        case .root: navigation.highlight
        case .models: modelRows.firstIndex(of: model.currentModel) ?? 0
        case .thinking: model.thinkingChoices.firstIndex(of: model.thinking) ?? 0
        }
        navigation.open(pane, highlighting: index)
    }

    private func pick(_ item: AppModel) {
        let fact = model.fact(for: item)
        if fact.opensLibrary {
            onClose()
            onManageModels()
            return
        }
        guard fact.isPickable else { return }
        // The current model picked again changes nothing (no reload).
        if item != model.currentModel { model.selectModel(item) }
        onClose()
    }

    private func focusCurrentPane() {
        focus = navigation.pane == .models && showsSearch ? .search : .menu
    }
}
