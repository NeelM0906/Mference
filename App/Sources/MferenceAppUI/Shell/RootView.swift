import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The app window: chrome (brand, section pills, "On this Mac", search,
/// appearance, Settings) over the selected section's screen, on the frosted
/// window background.
///
/// Each section routes to one view (`SectionContent`): Chat → `ChatView`
/// (U3), Find → `FindView`, Mail / Calendar / Scan → `MailView` / `CalendarView` / `ScanView`
/// (U4), Settings → `SettingsView` (U1), Notes → `NotesRootView` (N1), Errands → `ComingLaterView`
/// (Phase C).
public struct RootView: View {
    /// Where the chrome is drawn.
    public enum ChromePlacement: Sendable {
        /// In the window's toolbar, next to the system window buttons (the app).
        case toolbar
        /// As a bar at the top of the content (snapshots and previews).
        case inline
    }

    @Bindable var model: ShellModel
    let chrome: ChromePlacement
    @Environment(ScreenModels.self) private var screenModels: ScreenModels?
    /// The visible screen's `shellToolbar` items, for the window toolbar.
    @State private var toolbarItems: [ShellToolbarItem] = []
    /// The window's width and the toolbar's width with every pill named,
    /// kept unobserved so a live resize redraws nothing until the pills
    /// actually change (`compactPills`).
    @State private var toolbarWidths = ToolbarWidths()
    @State private var compactPills = false
    /// Each screen's actions' width, measured while they show, by item ids.
    @State private var toolbarItemsWidths: [String: CGFloat] = [:]

    private var toolbarItemsKey: String { toolbarItems.map(\.id).joined(separator: ",") }

    /// Sets `compactPills` only when the answer changes.
    private func updateCompactPills() {
        let compact = ShellMetrics.usesCompactPills(windowWidth: toolbarWidths.window,
                                                    fullBarWidth: toolbarWidths.fullBar)
        if compact != compactPills { compactPills = compact }
    }

    public init(model: ShellModel, chrome: ChromePlacement = .toolbar) {
        self.model = model
        self.chrome = chrome
    }

    /// First run shows until it is completed, once a model library is wired.
    private var showsOnboarding: Bool {
        model.needsOnboarding(hasLibrary: screenModels?.library != nil)
    }

    public var body: some View {
        content.modifier(UpdateReadyNotice(updates: screenModels?.updates))
    }

    @ViewBuilder
    private var content: some View {
        if showsOnboarding, let library = screenModels?.library {
            // The first-run window keeps its close and minimise buttons; the
            // left panel runs under them, as in the mockup.
            OnboardingView(library: library, updates: screenModels?.updates) { model.completeOnboarding() }
                .ignoresSafeArea(edges: .top)
                .frame(minWidth: MFLayout.minimumWindow.width, minHeight: MFLayout.minimumWindow.height)
                .toolbar(removing: .title)
                .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
                .preferredColorScheme(model.appearance.colorScheme)
        } else {
            shell
        }
    }

    @ViewBuilder
    private var shell: some View {
        switch chrome {
        case .inline:
            // The chrome reads the screen's toolbar items in the same pass
            // (works in ImageRenderer snapshots).
            SectionContent(section: model.selection)
                .environment(model)
                .padding(.top, ShellMetrics.chromeHeight)
                .overlayPreferenceValue(ShellToolbarKey.self, alignment: .top) { items in
                    ShellChromeBar(model: model, items: items)
                }
            .mfWindowBackground()
            .preferredColorScheme(model.appearance.colorScheme)
        case .toolbar:
            SectionContent(section: model.selection)
                .environment(model)
                .onPreferenceChange(ShellToolbarKey.self) { items in
                    Task { @MainActor in toolbarItems = items }
                }
                // The mockup's border under the top bar; the shell draws it,
                // not each screen.
                .overlay(alignment: .top) {
                    Rectangle().fill(MFColor.chromeDivider).frame(height: MFLayout.hairline)
                }
                .frame(minWidth: MFLayout.minimumWindow.width, minHeight: MFLayout.minimumWindow.height)
                .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width in
                    toolbarWidths.window = width
                    updateCompactPills()
                }
                .background(alignment: .topLeading) {
                    ShellToolbarMeasure(model: model, items: toolbarItems,
                                        itemsWidth: toolbarItemsWidths[toolbarItemsKey]
                                            ?? ShellMetrics.unmeasuredScreenActionsWidth) { width in
                        toolbarWidths.fullBar = width
                        updateCompactPills()
                    }
                }
                .toolbar {
                    ToolbarItem(placement: .navigation) {
                        HStack(spacing: MFSpacing.m) {
                            ShellBrand()
                            ShellPillBar(model: model, compact: compactPills)
                        }
                    }
                    .sharedBackgroundVisibility(.hidden)
                    ToolbarSpacer(.flexible)
                    ToolbarItem(placement: .primaryAction) {
                        ShellTrailingControls(model: model, items: toolbarItems) { width in
                            let key = toolbarItemsKey
                            if width > 0, toolbarItemsWidths[key] != width { toolbarItemsWidths[key] = width }
                        }
                            .frame(maxWidth: .infinity, alignment: .trailing)
                            .padding(.trailing, MFSpacing.xs)
                    }
                    .sharedBackgroundVisibility(.hidden)
                }
                .toolbar(removing: .title)
                .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
                .containerBackground(for: .window) { MFWindowBackground() }
                .preferredColorScheme(model.appearance.colorScheme)
        }
    }
}

/// The screen for one section.
/// The two widths that decide `compactPills`, outside SwiftUI's
/// observation.
private final class ToolbarWidths {
    var window: CGFloat = 0
    var fullBar: CGFloat = 0
}

struct SectionContent: View {
    let section: AppSection
    @Environment(ScreenModels.self) private var screenModels: ScreenModels?
    @Environment(ShellModel.self) private var shell: ShellModel?
    /// The app's one chat model (U3), kept for the app's lifetime so switching
    /// pills does not drop a running answer. Absent in snapshots.
    @Environment(ChatViewModel.self) private var chat: ChatViewModel?
    /// Where "Open in Mail", "Open in Calendar" and "Open in To-dos" lead.
    @Environment(MailInboxModel.self) private var mail: MailInboxModel?
    @Environment(CalendarWeekModel.self) private var calendar: CalendarWeekModel?

    var body: some View {
        Group {
            switch section {
            case .chat:
                if let chat {
                    ChatView(model: chat, actions: chatActions)
                } else {
                    SectionPlaceholderView(section: .chat)
                }
            case .find: FindView(openChat: openChatAbout, askAcross: askAcross)
            case .mail: MailView()
            case .calendar: CalendarView(continueInChat: weekToChat)
            case .scan: ScanView()
            case .settings:
                SettingsSection(chat: chat, screenModels: screenModels, shell: shell)
            case .notes: NotesRootView()
            case .errands: ComingLaterView(section: section)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .id(section)
    }

    /// Find's "Ask about this": a new chat about the file, with Files on.
    private func openChatAbout(_ file: URL) {
        chat?.startChat(about: file)
        shell?.show(.chat)
    }

    /// Nil without a chat model (snapshots), which hides the button.
    private var weekToChat: ((WeekAskModel) -> Void)? {
        guard chat != nil else { return nil }
        return { ask in continueWeekInChat(ask) }
    }

    /// Calendar's "Continue in Chat": a Private chat holding the week's
    /// questions and answers.
    private func continueWeekInChat(_ ask: WeekAskModel) {
        guard chat?.continueChat(title: ask.chatTitle, context: ask.chatContext, turns: ask.chatTurns) == true else {
            ask.chatUnavailable()
            return
        }
        shell?.show(.chat)
    }

    /// Find's "Ask in Chat": a new chat with Files on, asking the search.
    private func askAcross(_ question: String) {
        chat?.startChat(question: question)
        shell?.show(.chat)
    }

    /// Where chat hands off: Settings (Memory, the model library) and other
    /// sections (suggestion chips such as "Scan a document").
    private var chatActions: ChatActions {
        ChatActions(openMemorySettings: { shell?.openSettings(.memory) },
                    openModelLibrary: { shell?.openSettings(.models, showingLibrary: true) },
                    openSection: { shell?.show($0) },
                    openToolSettings: { shell?.openSettings(.tools) },
                    openToolTarget: openToolTarget)
    }

    /// A change tool row's "Open in …": the section that holds what it made.
    private var openToolTarget: @MainActor @Sendable (ToolOpenTarget) -> Void {
        let router = ToolOpenRouter(show: { [shell] in shell?.show($0) }, mail: mail?.composer,
                                    calendar: calendar, notes: screenModels?.notes)
        return { target in Task { await router.open(target) } }
    }
}

/// Settings, with Settings › Tools over the chat's tool pipeline. The page
/// is kept for the visit (the section is rebuilt when it is shown again) and
/// exists before the first render, so a visit that opens at Tools starts
/// there.
private struct SettingsSection: View {
    let screenModels: ScreenModels?
    let shell: ShellModel?
    @State private var tools: LiveToolSettings?

    init(chat: ChatViewModel?, screenModels: ScreenModels?, shell: ShellModel?) {
        self.screenModels = screenModels
        self.shell = shell
        _tools = State(initialValue: chat.map(LiveToolSettings.init(chat:)))
    }

    var body: some View {
        SettingsView(library: screenModels?.library, memory: screenModels?.memory,
                     settings: screenModels?.settings, updates: screenModels?.updates, tools: tools,
                     pane: shell?.settingsPane ?? .models,
                     showsLibrary: shell?.settingsShowsLibrary ?? false)
    }
}

/// Menu commands: a Go menu with a shortcut per section (⌘1-⌘7), Settings
/// on ⌘, and search on ⌘K. They drive the same `ShellModel` as the pills.
public struct ShellCommands: Commands {
    let model: ShellModel
    let updates: (any UpdateServicing)?

    public init(model: ShellModel, updates: (any UpdateServicing)? = nil) {
        self.model = model
        self.updates = updates
    }

    public var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button("About Mference") { AboutPanel.show() }
            if let updates {
                Button("Check for Updates…") { Self.checkForUpdates(updates, shell: model) }
                    .disabled(updates.status == .checking)
            }
        }
        CommandGroup(replacing: .help) {
            Link("Mference Website", destination: MferenceLinks.website)
        }
        CommandGroup(replacing: .appSettings) {
            Button("Settings…") { model.show(.settings) }
                .keyboardShortcut(ShellModel.shortcut(for: .settings), modifiers: .command)
        }
        CommandMenu("Go") {
            ForEach(ShellModel.sections) { section in
                Button(section.title) { model.show(section) }
                    .keyboardShortcut(ShellModel.shortcut(for: section), modifiers: .command)
            }
            Divider()
            Button("Search…") { model.isSearchPresented = true }
                .keyboardShortcut("k", modifiers: .command)
        }
    }
}

extension ShellCommands {
    /// The app menu's "Check for Updates…": Sparkle's window shows the
    /// result. When a check cannot run (offline mode, a copy built from
    /// source), Settings › Updates opens and says why.
    static func checkForUpdates(_ updates: any UpdateServicing, shell: ShellModel) {
        if updates.checkBlockedReason != nil {
            shell.openSettings(.updates)
        } else {
            updates.checkNow()
        }
    }
}

/// "Update ready": shown when Sparkle's relaunch waits for an answer, a
/// recording or a model download (App/docs/UPDATES.md section 2). Install
/// Now quits through the normal quit steps and reopens; Later hides the
/// notice, and the relaunch still goes on when the work ends.
struct UpdateReadyNotice: ViewModifier {
    let updates: (any UpdateServicing)?

    static func shows(_ updates: (any UpdateServicing)?) -> Bool {
        guard let pending = updates?.pendingInstall else { return false }
        return !pending.installsAtQuit && !pending.noticeDismissed
    }

    func body(content: Content) -> some View {
        content.alert("Update ready",
                      isPresented: Binding(get: { Self.shows(updates) }, set: { _ in }),
                      presenting: updates?.pendingInstall) { pending in
            Button("Install Now") { updates?.installNow() }
            Button("Later", role: .cancel) { updates?.installLater() }
        } message: { pending in
            Text(pending.message + " Install Now quits and reopens Mference.")
        }
    }
}
