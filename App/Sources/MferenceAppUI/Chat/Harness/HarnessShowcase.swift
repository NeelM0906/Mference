import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The chat window with composer v2 on preview data (boards 1, 5 and 6), for
/// previews and the owner's screenshots. No engine, no model: every figure
/// comes from `HarnessPreview`. Retired once `Adapters/` wires the real chat.
struct HarnessChatShowcase: View {
    enum Scene: String, CaseIterable {
        /// Board 1: an answer with its folded tool group.
        case chat
        /// Board 5, left: a tool asks in the composer's place.
        case approval
        /// Board 5, right: an answer runs, two messages queued.
        case busy
        /// Board 6: summary divider, open tool group, folded output.
        case longChat
    }

    let scene: Scene
    @State private var chat: HarnessPreviewChat
    @State private var draft: String
    @State private var menu: ComposerMenu?
    @State private var slash = SlashMenu()
    @State private var webOn = true
    @State private var filesOn = false

    init(scene: Scene, menu: ComposerMenu? = nil, draft: String = "", skills: [SkillChoice] = [],
         skill: SkillChoice.ID? = nil) {
        self.scene = scene
        _draft = State(initialValue: draft)
        _menu = State(initialValue: menu)
        _chat = State(initialValue: HarnessPreviewChat(
            isAnswering: scene == .busy,
            queued: scene == .busy ? HarnessPreview.queue : [],
            pendingApprovals: scene == .approval ? [HarnessPreview.eventApproval, HarnessPreview.reminderApproval] : [],
            skillChoices: skills, skill: skill))
    }

    var body: some View {
        VStack(spacing: 0) {
            HarnessScroll {
                messages
                    .frame(maxWidth: ChatMetrics.columnWidth)
                    .padding(.horizontal, MFSpacing.xl)
                    .padding(.top, MFSpacing.xl)
                    .frame(maxWidth: .infinity)
            }
            .overlay {
                if ComposerLayout.closesOnClick(menu: menu, slash: slash, skills: chat, isAnswering: chat.isAnswering,
                                                draft: draft) {
                    Color.clear
                        .contentShape(Rectangle())
                        .onTapGesture { ComposerLayout.clickBeside(menu: &menu, slash: &slash) }
                        .accessibilityHidden(true)
                }
            }
            HarnessComposer(draft: $draft, models: HarnessComposerModels(chat),
                            web: ComposerChipState(title: "Web", systemImage: "globe", isOn: webOn,
                                                   accessibilityLabel: "Web search") { webOn.toggle() },
                            files: ComposerChipState(title: "Files", systemImage: "folder", isOn: filesOn,
                                                     accessibilityLabel: "Answer from your files") { filesOn.toggle() },
                            canSend: !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                            onSend: { draft = "" }, menu: $menu, slash: $slash)
                .frame(maxWidth: ChatMetrics.columnWidth)
                .padding(.horizontal, MFSpacing.xl)
                .padding(.bottom, MFSpacing.l)
                .zIndex(1)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(MFColor.canvas)
    }

    @ViewBuilder
    private var messages: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l + MFSpacing.xxs) {
            switch scene {
            case .chat:
                bubble("Find two quiet hotels near Alfama under €180 a night, and check my calendar for the week of 14 March.")
                ToolStepGroupView(group: HarnessPreview.hotelGroup)
                answer(["Two quiet options in Alfama under €180, both on side streets away from the tram line:",
                        "**Memmo Alfama**, from €172, rooftop terrace, rooms face the river.",
                        "**Casa do Patio**, from €148, eight rooms around a courtyard.",
                        "You are free 14–18 March except a call on Tuesday 16 at 10:00."])
            case .approval:
                bubble("Put the Casa do Patio dates in my calendar and remind me to pay the deposit on Friday.")
                ToolStepGroupView(group: ToolStepGroup(rows: [
                    ToolStepRow(kind: .readCalendar, subject: "14–18 March", outcome: .done("Free")),
                    ToolStepRow(kind: .addEvent, subject: "Lisbon: Casa do Patio", outcome: .waitingForYou),
                ], isRunning: true), isExpanded: false)
            case .busy:
                bubble("Is Friday early enough for the deposit?")
                answer(["Both dates are free. Casa do Patio's deposit is 30% of the stay, due seven days before arrival, so Friday works"])
            case .longChat:
                SummaryDividerView(item: HarnessPreview.summary, showsSummary: true)
                bubble("Compare the flights you found and pick the cheapest morning one.")
                ToolStepGroupView(group: HarnessPreview.flightGroup, isExpanded: true)
                OutputFoldView(text: HarnessPreview.flightsOutput)
                answer(["The cheapest morning flight is **easyJet 5583**, 07:25 to 09:55, €96. With the hotel at €592 the trip comes to €688, under your €900."])
            }
        }
    }

    private func bubble(_ text: String) -> some View {
        Text(text)
            .font(MFFont.body)
            .foregroundStyle(MFColor.ink)
            .lineSpacing(MFLineSpacing.normal)
            .padding(.horizontal, MFSpacing.comfortable)
            .padding(.vertical, MFSpacing.compact)
            .background(MFColor.fill, in: RoundedRectangle(cornerRadius: MFRadius.l))
            .frame(maxWidth: ChatMetrics.bubbleWidth, alignment: .trailing)
            .frame(maxWidth: .infinity, alignment: .trailing)
    }

    private func answer(_ paragraphs: [String]) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.compact) {
            ForEach(paragraphs, id: \.self) { paragraph in
                Text(LocalizedStringKey(paragraph))
                    .font(MFFont.body)
                    .foregroundStyle(MFColor.ink)
                    .lineSpacing(MFLineSpacing.relaxed)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// The seat menus and metrics panels laid out flat, as on boards 2, 3 and 4,
/// for screenshots (menus and popovers do not render off screen).
struct HarnessPartsBoard: View {
    enum Board { case seats, metrics }
    let board: Board

    var body: some View {
        let chat = HarnessPreviewChat()
        Group {
            switch board {
            case .seats:
                HStack(alignment: .top, spacing: MFSpacing.xl) {
                    column("Model seat") {
                        ModelSeatMenu(model: chat, pane: .root) {}
                        HStack { Spacer(); ModelSeatButton(model: chat, isOpen: true) {} }
                    }
                    column("Model ›") { ModelSeatMenu(model: chat, pane: .models) {} }
                    column("Thinking ›") { ModelSeatMenu(model: chat, pane: .thinking) {} }
                    column("Permission seat") {
                        PermissionSeatMenu(model: chat) {}
                        PermissionSeatButton(model: chat, isOpen: true) {}
                        PermissionSeatMenu(model: chat, confirming: .allowChanges) {}
                    }
                }
            case .metrics:
                VStack(alignment: .leading, spacing: MFSpacing.xl) {
                    HStack(alignment: .top, spacing: MFSpacing.xl) {
                        column("Compact") { MetricsRow(source: chat, style: .compact) }
                        column("Detailed") { MetricsRow(source: chat, style: .detailed) }
                    }
                    HStack(alignment: .top, spacing: MFSpacing.xl) {
                        if let speed = HarnessPreview.metrics.speed { panel { SpeedPanel(speed: speed) } }
                        if let cache = HarnessPreview.metrics.cache { panel { CachePanel(cache: cache) } }
                        if let context = HarnessPreview.metrics.context {
                            panel { ContextPanel(context: context, canSummarize: true) {} }
                        }
                    }
                }
            }
        }
        .padding(MFSpacing.xxl)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(MFColor.canvas)
    }

    private func column<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.compact) {
            Text(title.uppercased())
                .font(MFFont.sectionHeader)
                .tracking(MFFont.sectionHeaderTracking)
                .foregroundStyle(MFColor.tertiary)
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func panel<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        content()
            .frame(width: HarnessMetrics.metricPanelWidth)
            .padding(.horizontal, MFSpacing.l)
            .padding(.vertical, MFSpacing.comfortable)
            .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.l))
            .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline))
            .shadow(color: MFColor.ink.opacity(0.10), radius: MFSpacing.xl, y: MFSpacing.l)
    }
}

#Preview("Chat, composer v2") { HarnessChatShowcase(scene: .chat).frame(width: 1000, height: 720) }
#Preview("Approval") { HarnessChatShowcase(scene: .approval).frame(width: 1000, height: 720) }
#Preview("Busy, queue") { HarnessChatShowcase(scene: .busy).frame(width: 1000, height: 720) }
#Preview("Long chat") { HarnessChatShowcase(scene: .longChat).frame(width: 1000, height: 820) }
#Preview("Seats") { HarnessPartsBoard(board: .seats).frame(width: 1300, height: 720) }
#Preview("Metrics") { HarnessPartsBoard(board: .metrics).frame(width: 1200, height: 720) }
