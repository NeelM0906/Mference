import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The workspace keeps navigation and chat history available across sections.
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
    @Environment(ChatViewModel.self) private var chat: ChatViewModel?
    @State private var sidebarHidden = false
    @State private var concealed = false

    public init(model: ShellModel, chrome: ChromePlacement = .toolbar) {
        self.model = model
        self.chrome = chrome
    }

    /// First run shows until it is completed, once a model library is wired.
    private var showsOnboarding: Bool {
        model.needsOnboarding(hasLibrary: screenModels?.library != nil)
    }

    public var body: some View {
        // Keep the same view hierarchy across a clock boundary so an active
        // conversation, editor focus and sheets survive the appearance change.
        TimelineView(.everyMinute) { clock in
            content.modifier(UpdateReadyNotice(updates: screenModels?.updates))
                .preferredColorScheme(model.appearance.colorScheme(at: clock.date))
        }
    }

    @ViewBuilder
    private var content: some View {
        if showsOnboarding, let library = screenModels?.library {
            OnboardingView(library: library, updates: screenModels?.updates,
                           downloadsAllowed: screenModels?.settings?.offlineMode != true,
                           onModels: { model.openSettings(.models) }) { model.completeOnboarding() }
                .ignoresSafeArea(edges: .top)
                .frame(minWidth: MFLayout.minimumWindow.width, minHeight: MFLayout.minimumWindow.height)
                .toolbar(removing: .title)
                .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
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
        case .toolbar:
            HStack(spacing: 0) {
                if let chat {
                    ChatSidebar(model: chat, actions: ChatActions(openMemorySettings: { model.openSettings(.memory) }))
                        .frame(width: MFLayout.workspaceRail)
                        .frame(width: sidebarHidden ? 0 : MFLayout.workspaceRail)
                        .clipped()
                        .allowsHitTesting(!sidebarHidden)
                        .accessibilityHidden(sidebarHidden)
                    if !sidebarHidden {
                        Rectangle().fill(MFColor.hairline).frame(width: MFLayout.hairline)
                    }
                }
                SectionContent(section: model.selection)
                    .frame(minWidth: 0)
            }
            .environment(model)
            .background(MFColor.canvas)
            .tint(MFColor.accent)
            .onPreferenceChange(ShellToolbarKey.self) { items in
                Task { @MainActor in toolbarItems = items }
            }
            .onChange(of: model.isSearchPresented) { _, requested in
                if concealed && requested { model.isSearchPresented = false }
            }
            .disabled(concealed)
            .accessibilityHidden(concealed)
            .overlay {
                if concealed {
                    MFColor.canvas.overlay {
                        Button("Show workspace", systemImage: "eye") { concealed = false }
                            .buttonStyle(.mfPrimary)
                    }
                }
            }
            .frame(minWidth: MFLayout.minimumWindow.width, minHeight: MFLayout.minimumWindow.height)
            .onGeometryChange(for: Bool.self) { $0.size.width < 1120 } action: { narrow in
                sidebarHidden = narrow
            }
            .toolbar {
                ToolbarItem(placement: .navigation) {
                    HStack(spacing: MFSpacing.m) {
                        if !concealed {
                            Button("Toggle sidebar", systemImage: "sidebar.left") { sidebarHidden.toggle() }
                                .labelStyle(.iconOnly)
                                .keyboardShortcut("s", modifiers: [.command, .control])
                            ShellBrand()
                        }
                    }
                }
                .sharedBackgroundVisibility(.hidden)
                ToolbarSpacer(.flexible)
                ToolbarItem(placement: .primaryAction) {
                    HStack(spacing: MFSpacing.s) {
                        Button(concealed ? "Show workspace" : "Hide workspace",
                               systemImage: concealed ? "eye" : "eye.slash") {
                            model.isSearchPresented = false
                            concealed.toggle()
                        }
                        .labelStyle(.iconOnly)
                        .keyboardShortcut(".", modifiers: [.shift, .command])
                        if !concealed {
                            ShellTrailingControls(model: model, items: toolbarItems)
                        }
                    }
                }
                .sharedBackgroundVisibility(.hidden)
            }
            .toolbar(removing: .title)
            .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
            .containerBackground(for: .window) { MFColor.canvas }
        }
    }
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
                    ChatView(model: chat, actions: chatActions, skills: screenModels?.skillLibrary)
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
            case .meetings: MeetingsHome()
            case .errands:
                if let calendar {
                    ErrandsHome(model: calendar)
                } else {
                    SectionPlaceholderView(section: section)
                }
            case .skills:
                if let skills = screenModels?.skills {
                    SkillsScreen(page: skills)
                } else {
                    SectionPlaceholderView(section: section)
                }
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
            if chat?.keepUnsentReview() == true { shell?.show(.chat) }
            else { ask.chatUnavailable() }
            return
        }
        shell?.show(.chat)
    }

    /// Find's "Ask in Chat": a new chat with Files on, asking the search.
    private func askAcross(_ question: String) {
        chat?.startChat(question: question)
        shell?.show(.chat)
    }

    /// Where chat hands off: Settings (Memory, the model library, tools) and
    /// what a change tool made.
    private var chatActions: ChatActions {
        ChatActions(openMemorySettings: { shell?.openSettings(.memory) },
                    openModelLibrary: { shell?.openSettings(.models, showingLibrary: true) },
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
            .id(shell?.settingsRoute)
    }
}

/// Menu commands: a Go menu with a shortcut per section (⌘1-⌘7), Settings
/// on ⌘, and search on ⌘K. They drive the same `ShellModel` as the pills.
public struct ShellCommands: Commands {
    let model: ShellModel
    let updates: (any UpdateServicing)?
    let lock: AppLock?

    public init(model: ShellModel, updates: (any UpdateServicing)? = nil, lock: AppLock? = nil) {
        self.model = model
        self.updates = updates
        self.lock = lock
    }

    public var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button("About Mference") { AboutPanel.show() }
            if let updates {
                LockedMenuItem(lock: lock) {
                    Button("Check for Updates…") { Self.checkForUpdates(updates, shell: model) }
                        .disabled(updates.status == .checking)
                }
            }
        }
        CommandGroup(replacing: .help) {
            Link("Mference Website", destination: MferenceLinks.website)
        }
        CommandGroup(replacing: .appSettings) {
            LockedMenuItem(lock: lock) {
                Button("Settings…") { model.show(.settings) }
                    .keyboardShortcut(ShellModel.shortcut(for: .settings), modifiers: .command)
            }
            if let lock { LockNowItem(lock: lock) }
        }
        CommandMenu("Go") { GoMenuItems(model: model, lock: lock) }
    }
}

/// Menu items that rest while Mference is locked. A view, so that it follows
/// the lock as any view does.
public struct LockedMenuItem<Content: View>: View {
    private let lock: AppLock?
    private let content: Content

    public init(lock: AppLock?, @ViewBuilder content: () -> Content) {
        self.lock = lock
        self.content = content()
    }

    public var body: some View { content.disabled(lock?.isLocked == true) }
}

/// The Go menu's items. While Mference is locked they rest: they show nothing,
/// but they would change where the person lands after the unlock.
struct GoMenuItems: View {
    let model: ShellModel
    let lock: AppLock?

    var body: some View {
        LockedMenuItem(lock: lock) {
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

/// "Lock Now", only while App Lock is on.
struct LockNowItem: View {
    let lock: AppLock

    var body: some View {
        if lock.isOn {
            Button("Lock Now") { lock.lock() }
                .disabled(lock.isLocked)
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
