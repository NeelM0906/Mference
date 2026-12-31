import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Sizes from the board that are not shared tokens.
enum BrowserWindowMetrics {
    static let headerHeight: CGFloat = 56
    /// The window buttons, and the gap after them.
    static let windowButtonsWidth: CGFloat = 92
    static let backSide: CGFloat = 32
    static let addressHeight: CGFloat = 36
    static let sideWidth: CGFloat = 340
    /// Below this a path says nothing, and the site's name gets the room.
    static let shortestPath: CGFloat = 40
    static let stepIcon: CGFloat = 15
    static let shortestList: CGFloat = 120
    static let markPadding: CGFloat = 5
    /// A number sits on the corner of its control.
    static let markOverlap: CGFloat = 9
    static let hintSeconds = 4.0
    static let minimumSize = CGSize(width: 900, height: 600)
}

/// The browser agent's window: the page, whose turn it is, what was done so
/// far, and Mference's question when there is one. `approval` is that
/// question's card; it is shown only while the errand waits for an answer.
public struct BrowserWindowView<Approval: View>: View {
    let model: any BrowserWindowModel
    let approval: Approval
    /// Counts the presses on a page the person does not have.
    @State private var blockedPresses = 0
    @State private var showsHint = false

    public init(model: any BrowserWindowModel, @ViewBuilder approval: () -> Approval) {
        self.model = model
        self.approval = approval()
    }

    public var body: some View {
        VStack(spacing: 0) {
            header
            Rectangle().fill(MFColor.hairline).frame(height: MFLayout.hairline)
            HStack(spacing: 0) {
                page
                Rectangle().fill(MFColor.hairline).frame(width: MFLayout.hairline)
                side.frame(width: BrowserWindowMetrics.sideWidth)
            }
        }
        .background(MFColor.canvas)
        .ignoresSafeArea()
        .frame(minWidth: BrowserWindowMetrics.minimumSize.width, minHeight: BrowserWindowMetrics.minimumSize.height)
    }

    // MARK: Header

    private var header: some View {
        HStack(spacing: MFSpacing.m) {
            Button { model.goBack() } label: {
                Image(systemName: "chevron.left")
                    .font(MFFont.headline)
                    .foregroundStyle(MFColor.secondary)
                    .frame(width: BrowserWindowMetrics.backSide, height: BrowserWindowMetrics.backSide)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(!model.canGoBack || !model.phase.isPersonsPage)
            .accessibilityLabel("Back")
            .help(model.phase.isPersonsPage ? "Back" : "Take over to go back yourself")
            address
            MFChip(BrowserWindowText.turn(model.phase), systemImage: BrowserWindowText.turnImage(model.phase), tone: BrowserWindowText.turnTone(model.phase))
            ForEach(BrowserWindowAction.shown(in: model.phase)) { action in
                Button { perform(action) } label: {
                    Label(action.title, systemImage: action.systemImage).labelStyle(BrowserButtonLabel())
                }
                .buttonStyle(MFButtonStyle(action.isPrimary(in: model.phase) ? .primary : .secondary, size: .medium))
                .keyboardShortcut(action == .stop ? KeyboardShortcut(".", modifiers: .command) : nil)
                .disabled(action == .takeOver && model.pageView == nil)
                .help(action.help)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(.leading, BrowserWindowMetrics.windowButtonsWidth)
        .padding(.trailing, MFSpacing.l)
        .frame(height: BrowserWindowMetrics.headerHeight)
    }

    /// The end of a site's name says whose it is, so that part always shows.
    private var address: some View {
        HStack(spacing: MFSpacing.s) {
            if let site = model.site {
                Image(systemName: model.isSecure ? "lock" : "lock.open")
                    .font(MFFont.caption)
                    .foregroundStyle(model.isSecure ? MFColor.tertiary : MFColor.preview)
                if !model.isSecure { Text("Not secure").foregroundStyle(MFColor.preview).fixedSize() }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 0) { siteName(site); Text(model.path) }
                    HStack(spacing: 0) {
                        siteName(site).fixedSize()
                        Text(model.path).frame(idealWidth: BrowserWindowMetrics.shortestPath, maxWidth: .infinity, alignment: .leading)
                    }
                    siteName(site).truncationMode(.head)
                }
                .foregroundStyle(MFColor.tertiary)
                .lineLimit(1)
            } else {
                Text("No page is open yet").foregroundStyle(MFColor.tertiary)
            }
            Spacer(minLength: 0)
        }
        .font(MFFont.callout)
        .padding(.horizontal, MFSpacing.l)
        .frame(maxWidth: .infinity)
        .frame(height: BrowserWindowMetrics.addressHeight)
        .background(MFColor.fill, in: Capsule())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(model.site.map { "Address: \($0)\(model.path)\(model.isSecure ? "" : ", not secure")" } ?? "No page is open yet")
    }

    private func siteName(_ site: String) -> some View { Text(site).font(MFFont.calloutEmphasis).foregroundStyle(MFColor.ink) }

    private func perform(_ action: BrowserWindowAction) {
        switch action {
        case .takeOver: model.takeOver()
        case .handBack: model.handBack()
        case .stop: model.stop()
        }
    }

    // MARK: Page

    private var page: some View {
        ZStack(alignment: .topLeading) {
            MFColor.surface
            if let view = model.pageView {
                BrowserPageHost(page: view, isLocked: !model.phase.isPersonsPage) { blockedPresses += 1 }
            }
            if !model.phase.isPersonsPage {
                ForEach(model.marks) { mark in
                    BrowserMarkTag(mark: mark)
                        .offset(x: mark.corner.x - BrowserWindowMetrics.markOverlap, y: mark.corner.y - BrowserWindowMetrics.markOverlap)
                }
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .overlay(alignment: .top) {
            if showsHint, !model.phase.isPersonsPage {
                Text(BrowserWindowText.locked)
                    .font(MFFont.calloutEmphasis)
                    .foregroundStyle(MFColor.onInk)
                    .padding(.horizontal, MFSpacing.l)
                    .padding(.vertical, MFSpacing.s)
                    .background(MFColor.ink, in: Capsule())
                    .padding(MFSpacing.l)
                    .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.15), value: showsHint)
        .task(id: blockedPresses) {
            guard blockedPresses > 0 else { return }
            showsHint = true
            AccessibilityNotification.Announcement(BrowserWindowText.locked).post()
            try? await Task.sleep(for: .seconds(BrowserWindowMetrics.hintSeconds))
            if !Task.isCancelled { showsHint = false }
        }
    }

    // MARK: What Mference is doing

    /// As on the board while everything fits. Then the list scrolls, from its
    /// newest step, and the question stays where it can be read. A question
    /// taller than the window scrolls too, or its buttons would be out of reach.
    private var side: some View {
        ViewThatFits(in: .vertical) {
            errandAndQuestion
            VStack(alignment: .leading, spacing: 0) {
                ScrollViewReader { list in
                    ScrollView { errand.padding([.horizontal, .top], MFSpacing.roomy).padding(.bottom, MFSpacing.m) }
                        .defaultScrollAnchor(.bottom)
                        // A question makes the list shorter, and must not hide what it is about.
                        .onChange(of: model.phase, initial: true) { list.scrollTo(model.steps.last?.id, anchor: .bottom) }
                        .onChange(of: model.steps.last) { list.scrollTo(model.steps.last?.id, anchor: .bottom) }
                }
                    .frame(minHeight: BrowserWindowMetrics.shortestList, idealHeight: BrowserWindowMetrics.shortestList)
                Rectangle().fill(MFColor.hairline).frame(height: MFLayout.hairline)
                question.padding(MFSpacing.roomy)
            }
            ScrollView { errandAndQuestion }.defaultScrollAnchor(.bottom)
        }
        .frame(maxHeight: .infinity, alignment: .top)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("What Mference is doing")
    }

    private var errandAndQuestion: some View {
        VStack(alignment: .leading, spacing: MFSpacing.roomy) { errand; question }.padding(MFSpacing.roomy)
    }

    private var errand: some View {
        VStack(alignment: .leading, spacing: MFSpacing.roomy) {
            VStack(alignment: .leading, spacing: MFSpacing.xs) {
                Text(model.title).font(MFFont.headline).foregroundStyle(MFColor.ink).accessibilityAddTraits(.isHeader)
                if let detail = model.detail { Text(detail).font(MFFont.callout).foregroundStyle(MFColor.secondary) }
            }
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                ForEach(model.steps) { BrowserStepRow(step: $0) }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var question: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            if model.phase == .asking { approval }
            Text(BrowserWindowText.promise(model.phase))
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Words

/// What each phase says. One place, so the window and its tests agree.
enum BrowserWindowText {
    static let locked = "Mference has this page. Take over to use it yourself."

    static func turn(_ phase: BrowserPhase) -> String {
        switch phase {
        case .working, .asking: "Mference is browsing"
        case .personHasPage: "You have the page"
        case .finished: "Finished"
        case .stopped: "Stopped"
        }
    }

    static func turnImage(_ phase: BrowserPhase) -> String {
        switch phase {
        case .working, .asking: "globe"
        case .personHasPage: "person"
        case .finished: "checkmark"
        case .stopped: "stop"
        }
    }

    static func turnTone(_ phase: BrowserPhase) -> MFTone {
        switch phase {
        case .working, .asking: .accent
        case .personHasPage: .preview
        case .finished: .success
        case .stopped: .neutral
        }
    }

    static func promise(_ phase: BrowserPhase) -> String {
        switch phase {
        case .working, .asking: "Mference never types passwords or card numbers. Take over for those."
        case .personHasPage: "Mference sees nothing on this page until you hand it back."
        case .finished, .stopped: "Mference no longer uses this page. It is yours until you close the window."
        }
    }
}

/// The header's buttons, and when each is there.
enum BrowserWindowAction: String, Identifiable {
    case takeOver, handBack, stop

    var id: String { rawValue }

    static func shown(in phase: BrowserPhase) -> [BrowserWindowAction] {
        switch phase {
        case .working, .asking: [.takeOver, .stop]
        case .personHasPage: [.stop, .handBack]
        case .finished, .stopped: []
        }
    }

    var title: String {
        switch self {
        case .takeOver: "Take over"
        case .handBack: "Hand back"
        case .stop: "Stop"
        }
    }

    var systemImage: String {
        switch self {
        case .takeOver: "hand.raised"
        case .handBack: "arrow.uturn.backward"
        case .stop: "xmark"
        }
    }

    var help: String {
        switch self {
        case .takeOver: "Use the page yourself. Mference waits and sees nothing of it"
        case .handBack: "Let Mference go on from here"
        case .stop: "End this at once"
        }
    }

    func isPrimary(in phase: BrowserPhase) -> Bool { self == .handBack || (self == .stop && phase != .personHasPage) }
}

// MARK: - Parts

private struct BrowserButtonLabel: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: MFSpacing.snug) {
            configuration.icon
            configuration.title
        }
    }
}

private struct BrowserStepRow: View {
    let step: BrowserStep

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MFSpacing.s) {
            Image(systemName: image)
                .font(MFFont.calloutEmphasis)
                .foregroundStyle(step.state == .done ? MFColor.accent : step.state == .failed ? MFColor.danger : MFColor.tertiary)
                .frame(width: BrowserWindowMetrics.stepIcon)
                .accessibilityHidden(true)
            Text(step.text)
                .font(isCurrent ? MFFont.calloutEmphasis : MFFont.callout)
                .foregroundStyle(isCurrent ? MFColor.ink : MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(state)
    }

    private var isCurrent: Bool { step.state == .now || step.state == .waiting }

    private var image: String {
        switch step.state {
        case .done: "checkmark"
        case .now: "ellipsis"
        case .waiting: "hand.raised"
        case .failed: "xmark"
        }
    }

    private var state: String {
        switch step.state {
        case .done: "Done"
        case .now: "Now"
        case .waiting: "Waiting for you"
        case .failed: "Did not work"
        }
    }
}

private struct BrowserMarkTag: View {
    let mark: BrowserMark

    var body: some View {
        Text("\(mark.number)")
            .font(MFFont.micro)
            .foregroundStyle(mark.isCurrent ? MFColor.onInk : MFColor.accent)
            .padding(.horizontal, BrowserWindowMetrics.markPadding)
            .background(mark.isCurrent ? MFColor.accent : MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.xs))
            .overlay(RoundedRectangle(cornerRadius: MFRadius.xs).strokeBorder(MFColor.accent, lineWidth: MFLayout.hairline))
            .fixedSize()
    }
}
