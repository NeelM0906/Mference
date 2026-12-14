import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Settings (`08-settings.png`): Models, Memory, Privacy, Connections on one
/// scrolling page with a section sidebar that follows the scroll; the model
/// library (`08b`) opens from Models. Later rows (errands,
/// payments, other mail providers, iPhone) are shown as "Later".
public struct SettingsView: View {
    public enum Pane: String, CaseIterable, Identifiable, Hashable, Comparable, Sendable {
        case models, chat, tools, usage, find, memory, privacy, connections, speech, shortcuts, updates, iPhone

        public var id: String { rawValue }

        /// Page order, top to bottom.
        public static func < (lhs: Pane, rhs: Pane) -> Bool {
            allCases.firstIndex(of: lhs)! < allCases.firstIndex(of: rhs)!
        }

        public var title: String {
            switch self {
            case .models: "Models"
            case .chat: "Chat"
            case .tools: "Tools"
            case .usage: UsageSettingsSection.title
            case .find: "Find"
            case .memory: "Memory"
            case .privacy: "Privacy"
            case .connections: "Connections"
            case .speech: "Speech"
            case .shortcuts: "Shortcuts"
            case .updates: "Updates"
            case .iPhone: "iPhone"
            }
        }
    }

    let library: (any ModelLibraryModel)?
    let memory: (any MemoryListModel)?
    let settings: (any AppSettingsModel)?
    /// Settings › Updates; nil shows the pane's "not available" state.
    let updates: (any UpdateServicing)?
    /// Settings › Tools; passing it marks composer v2 as wired, which shows
    /// Settings › Chat and Settings › Tools.
    let tools: (any ToolSettingsPage)?

    @State var showsLibrary: Bool
    @State private var position: ScrollPosition
    @State private var detailsID: String?
    @State private var pendingDownload: ModelEntry?
    @State private var editing: MemoryEditTarget?
    @State private var pendingDelete: MemoryEntry?
    @State private var showsAllMemories = false
    @Environment(\.mfRendersStatically) private var rendersStatically
    /// Settings › Speech's model (team N3); nil shows the pane's "not available" state.
    @Environment(VoiceModels.self) private var voice: VoiceModels?
    /// The pane Settings opened at: a static render (snapshot) starts there.
    let initialPane: Pane
    @Environment(FindService.self) private var find: FindService?
    /// Settings › Usage's counts; nil shows its empty state.
    @Environment(UsageLog.self) private var usage: UsageLog?

    /// A nil input shows that section's honest "not available yet" state.
    public init(library: (any ModelLibraryModel)? = nil, memory: (any MemoryListModel)? = nil,
                settings: (any AppSettingsModel)? = nil, updates: (any UpdateServicing)? = nil,
                tools: (any ToolSettingsPage)? = nil,
                pane: Pane = .models, showsLibrary: Bool = false) {
        self.library = library
        self.memory = memory
        self.settings = settings
        self.updates = updates
        self.tools = tools
        // A pane that is not shown opens Settings at the top instead.
        let start: Pane = Self.hiddenPanes(toolsWired: tools != nil).contains(pane) ? .models : pane
        _position = State(initialValue: ScrollPosition(id: start, anchor: .top))
        initialPane = start
        _showsLibrary = State(initialValue: showsLibrary)
    }

    /// The section at the top of the page (the sidebar's selection).
    /// The section the person clicked; it stays selected until they scroll
    /// (a short last section such as iPhone may never reach the top).
    @State private var clickedPane: Pane?

    /// The sidebar's selection: the clicked section, else the one at the top.
    private var currentPane: Pane { clickedPane ?? position.viewID(type: Pane.self) ?? .models }

    private var offline: Bool { !Self.downloadsAllowed(settings) }

    public var body: some View {
        HStack(spacing: 0) {
            sidebar
            Rectangle().fill(MFColor.hairline).frame(width: MFLayout.hairline)
            if showsLibrary, let library {
                VStack(alignment: .leading, spacing: 0) {
                    Button {
                        showsLibrary = false
                    } label: {
                        Label("Settings", systemImage: "chevron.left")
                    }
                    .buttonStyle(MFPillButtonStyle())
                    .accessibilityLabel("Back to Settings")
                    .padding(.horizontal, SettingsMetrics.backButtonInset)
                    .padding(.top, MFSpacing.m)
                    ModelLibraryView(library: library, downloadsAllowed: !offline)
                }
            } else {
                page
            }
        }
        .sheet(item: Binding(get: { detailsID.map(DetailsTarget.init) }, set: { detailsID = $0?.id })) { target in
            if let library { ModelDetailsSheet(library: library, id: target.id) }
        }
        .sheet(item: $editing) { target in
            MemoryEditor(target: target) { text in
                if let memory { Self.save(target, text: text, in: memory) }
            }
        }
        .confirmationDialog(
            pendingDownload.map { "Download \($0.title)?" } ?? "",
            isPresented: Binding(get: { pendingDownload != nil }, set: { if !$0 { pendingDownload = nil } }),
            presenting: pendingDownload
        ) { entry in
            Button("Download") { if let library { ModelLibraryView.approveDownload(entry, in: library) } }
            Button("Not now", role: .cancel) {}
        } message: { entry in
            Text(ModelLibraryView.approvalMessage(for: entry))
        }
        .confirmationDialog(
            pendingDelete.map { "Delete “\($0.text)”?" } ?? "",
            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            presenting: pendingDelete
        ) { entry in
            Button("Delete", role: .destructive) { if let memory { Self.confirmDelete(entry, in: memory) } }
            Button("Keep", role: .cancel) {}
        } message: { _ in
            Text("This removes the saved memory and clears affected chat summaries. Existing messages stay in your chats. This can't be undone.")
        }
    }

    /// The confirmation dialog's "Delete": the only path that deletes a memory.
    static func confirmDelete(_ entry: MemoryEntry, in memory: any MemoryListModel) {
        memory.delete(entry.id)
    }

    /// The Models row's speech badge.
    static func speechBadge(_ state: SpeechModelState) -> MFBadge.Kind {
        switch state {
        case .ready: .installed
        case .downloading(let progress): .custom("Downloading \(MFProgress.percent(progress) ?? 0)%", .accent)
        case .paused: .custom("Paused", .neutral)
        case .preparing: .custom("Preparing…", .neutral)
        case .failed: .custom("Needs attention", .preview)
        case .notInstalled: .custom("Not installed", .neutral)
        }
    }

    /// Offline mode turns web search off (shown off and disabled) and model
    /// downloads off, whatever the stored switch says.
    static func webSearchShown(_ settings: (any AppSettingsModel)?) -> Bool {
        guard let settings else { return false }
        return settings.webSearchEnabled && !settings.offlineMode
    }

    static func downloadsAllowed(_ settings: (any AppSettingsModel)?) -> Bool {
        !(settings?.offlineMode ?? false)
    }

    /// Saves the memory editor's text: a new item or an edit.
    static func save(_ target: MemoryEditTarget, text: String, in memory: any MemoryListModel) {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        switch target {
        case .new: memory.add(text)
        case .existing(let entry): memory.update(entry.id, text: text)
        }
    }

    /// Panes added before their screens are wired (harness adoption,
    /// App/CONTRACTS.md) stay out of the sidebar and the page, so nothing
    /// shows that does not work yet. Chat shows since composer v2 is wired;
    /// Tools waits for the tool pipeline, which passes `tools`.
    static func hiddenPanes(toolsWired: Bool) -> Set<Pane> {
        toolsWired ? [] : [.tools]
    }

    /// The sidebar's sections, top to bottom.
    var visiblePanes: [Pane] {
        let hidden = Self.hiddenPanes(toolsWired: tools != nil)
        return Pane.allCases.filter { !hidden.contains($0) }
    }

    // MARK: Sidebar

    @Environment(ShellModel.self) private var shell: ShellModel?
    @AppStorage("workspace.hideArtwork") private var hideArtwork = false

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: MFSpacing.xxs) {
            ForEach(visiblePanes) { item in
                Button {
                    showsLibrary = false
                    clickedPane = item
                    withAnimation { position.scrollTo(id: item, anchor: .top) }
                } label: {
                    Text(item.title)
                        .font(item == currentPane ? MFFont.bodySmallEmphasis : MFFont.bodySmall)
                        .foregroundStyle(MFColor.ink)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, MFSpacing.compact)
                        .padding(.vertical, SettingsMetrics.sidebarRowPadding)
                        .background(RoundedRectangle(cornerRadius: MFRadius.s)
                            .fill(item == currentPane ? MFColor.sidebarSelected : .clear))
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(item == currentPane ? .isSelected : [])
            }
            Spacer()
            if let shell {
                Picker("Appearance", selection: Binding(get: { shell.appearance }, set: shell.setAppearance)) {
                    ForEach(ShellModel.Appearance.allCases, id: \.self) { Text($0.title) }
                }
                .labelsHidden()
                .accessibilityLabel("Appearance")
                Toggle("Hide artwork", isOn: $hideArtwork)
                    .font(MFFont.callout)
                    .padding(.top, MFSpacing.s)
            }
        }
        .padding(.horizontal, MFSpacing.compact)
        .padding(.vertical, MFSpacing.comfortable)
        .frame(width: SettingsMetrics.sidebarWidth)
        .frame(maxHeight: .infinity)
        .background(MFColor.sidebar)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Settings sections")
    }

    // MARK: Page

    private var sections: some View {
        VStack(alignment: .leading, spacing: SettingsMetrics.sectionSpacing) {
            // A static render cannot scroll, so it starts at the pane Settings
            // opened at, as the scroll view would show it.
            let first = rendersStatically ? initialPane : .models
            if first <= .models { modelsSection.id(Pane.models) }
            if first <= .chat {
                section("Chat", ChatSettingsSection.subtitle) { ChatSettingsSection() }.id(Pane.chat)
            }
            if tools != nil, first <= .tools {
                section("Tools", ToolsSettingsSection.subtitle) { ToolsSettingsSection(tools: tools) }.id(Pane.tools)
            }
            if first <= .usage { UsageSettingsSection(usage: usage).id(Pane.usage) }
            if first <= .find { FindSettingsSection(find: find).id(Pane.find) }
            if first <= .memory { memorySection.id(Pane.memory) }
            if first <= .privacy { privacySection.id(Pane.privacy) }
            if first <= .connections { connectionsSection.id(Pane.connections) }
            if first <= .speech { speechSection.id(Pane.speech) }
            if first <= .shortcuts { shortcutsSection.id(Pane.shortcuts) }
            if first <= .updates { updatesSection.id(Pane.updates) }
            iPhoneSection.id(Pane.iPhone)
        }
        .scrollTargetLayout()
        .padding(.horizontal, SettingsMetrics.pagePadding.width)
        .padding(.vertical, SettingsMetrics.pagePadding.height)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private var page: some View {
        if rendersStatically {
            MFScroll { sections }
        } else {
            ScrollView { sections }
                .scrollPosition($position)
                .onScrollPhaseChange { _, phase in
                    // The person scrolls: follow the scroll again.
                    if phase == .interacting { clickedPane = nil }
                }
        }
    }

    func section<Content: View>(_ title: String, _ subtitle: String,
                                        @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            VStack(alignment: .leading, spacing: MFSpacing.xs) {
                Text(title)
                    .font(MFFont.sectionTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Text(subtitle)
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            content()
        }
    }

    // MARK: Models

    private var modelsSection: some View {
        section("Models", modelsSubtitle) {
            MFCard {
                if let library {
                    ForEach(library.entries.filter {
                        $0.id == AppModel.quick.modelID || ($0.id == AppModel.deep.modelID && ($0.state.isInstalled || $0.isOffered(on: library.machine)))
                    }) { entry in
                        modelRow(entry, isDefault: entry.id == library.defaultModelID)
                    }
                    MFListRow("All models", subtitle: "\(library.entries.filter(\.state.isInstalled).count) on this Mac. Default model, unload when idle (\(ModelLibraryView.idleText(library.idleUnloadMinutes))), details.") {
                        Button("Open model library") { showsLibrary = true }
                            .buttonStyle(.mfSecondary)
                    }
                } else {
                    MFListRow("Models", subtitle: "Not available in this build yet.")
                }
                MFListRow("Choose the model for me",
                          subtitle: "Coming later. For now you choose the model for each chat yourself.") {
                    MFBadge(.later)
                    // The normal off look: the Later chip carries the state, and a
                    // constant binding keeps it off (L3).
                    Toggle("Choose the model for me", isOn: .constant(false))
                        .toggleStyle(.mf)
                        .allowsHitTesting(false)
                        .accessibilityValue("Off, coming later")
                }
                MFListRow("Speech · Fluid Speech Pro",
                          subtitle: "Dictation, meetings and audio files, transcribed on this Mac. Set up in Speech.") {
                    if let voice {
                        MFBadge(Self.speechBadge(voice.setup.modelState))
                    } else {
                        MFBadge(.later)
                    }
                }
                MFListRow("Text recognition · Apple Vision",
                          subtitle: "Built into macOS. Reads receipts, documents and tables for Scan. Nothing to download.") {
                    MFBadge(.custom("Built in", .neutral))
                }
                MFListRow("Apple Intelligence model", subtitle: Self.appleModelSubtitle) {
                    MFBadge(.custom("Chats and small jobs", .success))
                    settingToggle("Apple Intelligence model", .useAppleModel)
                }
            }
        }
    }

    /// Names the model this Mac runs once the chat has asked macOS for it.
    static var appleModelSubtitle: String {
        let labels = AppleModelLabels.current
        let onThisMac = labels == .fallback ? ""
            : ", \(labels.variantName) on this Mac (\(labels.contextLabel) context)"
        return "Apple's on-device model\(onThisMac). When on, you can pick it for chats, and it sorts mail, writes titles and short summaries, and fills scan fields. Quick does those jobs when it is off."
    }

    private var modelsSubtitle: String {
        guard let library else { return "Everything runs on this computer." }
        return ModelFormat.machineLine(library.machine) + " Everything runs on this computer."
    }

    private func modelRow(_ entry: ModelEntry, isDefault: Bool) -> some View {
        MFListRow(entry.title, subtitle: Self.modelRowSubtitle(entry)) {
            switch entry.state {
            case .downloading(let progress):
                MFProgressBadge("Downloading", fraction: progress.fraction)
                Button("Pause") { library?.pause(entry.id) }
                    .buttonStyle(.mfSecondary)
                    .accessibilityLabel("Pause downloading \(entry.title)")
            case .paused(let progress):
                MFProgressBadge("Paused", fraction: progress.fraction)
                Button("Resume") { library?.resume(entry.id) }
                    .buttonStyle(.mfSecondary)
                    .disabled(offline)
                    .accessibilityLabel("Resume downloading \(entry.title)")
            case .downloadFailed:
                ModelStatusBadge(state: entry.state)
                // Quick retries directly; Deep asks again (L4: one approval
                // dialog for every Deep download).
                Button("Retry") {
                    if entry.installsWithoutApproval {
                        if let library { ModelLibraryView.retryDownload(entry, in: library) }
                    } else {
                        pendingDownload = entry
                    }
                }
                    .buttonStyle(.mfSecondary)
                    .disabled(offline || !(library?.machine.hasRoom(for: entry.sizeBytes) ?? false))
                    .help(offline ? "Offline mode is on." : "Download \(entry.title) again")
                    .accessibilityLabel("Retry downloading \(entry.title)")
            case .notInstalled:
                ModelStatusBadge(state: entry.state)
                Button("Download…") { pendingDownload = entry }
                    .buttonStyle(.mfSecondary)
                    .disabled(offline)
                    .help(offline ? "Offline mode is on." : "Download \(entry.title)")
                    .accessibilityLabel("Download \(entry.title)")
            case .loaded, .ready, .loading, .loadFailed:
                if case .loadFailed = entry.state {
                    ModelStatusBadge(state: entry.state)
                } else {
                    MFBadge(.custom(isDefault ? "Installed · default" : "Installed", .success))
                }
                Button("Details") { detailsID = entry.id }
                    .buttonStyle(.mfSecondary)
                    .accessibilityLabel("Details for \(entry.title)")
            }
        }
    }

    /// One line; sizes never break inside ("12.1 GB" stays together).
    static func modelRowSubtitle(_ entry: ModelEntry) -> String {
        var parts = [entry.summary.hasSuffix(".") ? String(entry.summary.dropLast()) : entry.summary]
        if let size = entry.sizeBytes {
            let bytes = ModelFormat.bytes(size).replacingOccurrences(of: " ", with: "\u{00A0}")
            parts.append("\(bytes) \(entry.state.isInstalled ? "on disk" : "download")")
        }
        if let licence = entry.licence { parts.append(licence) }
        var subtitle = parts.joined(separator: " · ")
        // Why a load or download failed (the badge stays short).
        if let reason = ModelTableRow.failureLine(entry.state) {
            subtitle += "\n" + reason
        }
        return subtitle
    }

    // MARK: Memory

    private var memorySection: some View {
        section("Memory", "Only enabled memories are added to chat prompts. Editing, disabling or deleting one stops the current answer and clears affected summaries. Chat messages stay in place.") {
            MFCard {
                if let memory {
                    let all = memory.memories
                    let shown = showsAllMemories ? all : Array(all.prefix(SettingsMetrics.memoryPreview))
                    if all.isEmpty {
                        MFListRow("Nothing remembered yet",
                                  subtitle: "When Mference learns something useful about you, it shows here with where it learned it.")
                    }
                    if let error = memory.lastError {
                        MFListRow("Memory unavailable", subtitle: error)
                    }
                    ForEach(shown) { entry in
                        MFListRow(entry.text, subtitle: entry.source) {
                            Toggle("Use “\(entry.text)” in chats", isOn: Binding(
                                get: { entry.isEnabled }, set: { memory.setEnabled(entry.id, $0) }))
                                .toggleStyle(.mf)
                            Button("Edit") { editing = .existing(entry) }
                                .buttonStyle(.mfSecondary)
                                .accessibilityLabel("Edit “\(entry.text)”")
                            Button("Delete") { pendingDelete = entry }
                                .buttonStyle(.mfSecondary)
                                .accessibilityLabel("Delete “\(entry.text)”")
                        }
                    }
                    HStack(spacing: MFSpacing.m) {
                        Text(all.count > shown.count ? "\(all.count - shown.count) more" : "\(all.count) remembered")
                            .font(MFFont.preview)
                            .foregroundStyle(MFColor.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        if all.count > SettingsMetrics.memoryPreview {
                            Button(showsAllMemories ? "Show fewer" : "Show all") { showsAllMemories.toggle() }
                                .buttonStyle(.mfSecondary)
                        }
                        Button("Add") { editing = .new }
                            .buttonStyle(.mfSecondary)
                            .accessibilityLabel("Add a memory")
                    }
                    .padding(.horizontal, MFSpacing.l)
                    .padding(.vertical, MFSpacing.m)
                } else {
                    MFListRow("Memory", subtitle: "Not available in this build yet.")
                }
            }
        }
    }

    // MARK: Privacy

    private var privacySection: some View {
        section("Privacy", "No account and no usage reporting. Runs on this Mac. Nothing leaves it except web searches and update checks you turn on, and model downloads.") {
            MFCard {
                MFListRow("Web search through SearXNG",
                          subtitle: offline
                            ? "Off while offline mode is on."
                            : "Off until you turn it on. Only your search queries leave this Mac. Runs as a bundled SearXNG on this Mac.") {
                    settingToggle("Web search through SearXNG", .webSearchEnabled)
                }
                MFListRow("Offline mode",
                          subtitle: "Turns off web search, update checks and every model download. Chat, scanning and Find keep working with what's on this Mac. Apple Mail and Calendar keep syncing on their own.") {
                    settingToggle("Offline mode", .offlineMode)
                }
                MFListRow("Block remote images and trackers in mail",
                          subtitle: "Removed before a message is shown.") {
                    settingToggle("Block remote images and trackers in mail", .blockRemoteMailContent)
                }
                MFListRow("Ask before any purchase, booking, send or delete",
                          subtitle: "Always on. Errands arrive in a later version and will stop at an approval card.") {
                    MFBadge(.custom("Always", .neutral))
                }
                MFListRow("Payments",
                          subtitle: "You pay at checkout yourself. Arrives with Errands in a later version.") {
                    MFBadge(.later)
                }
            }
        }
    }

    // MARK: Connections

    private var connectionsSection: some View {
        section("Connections", "Mail and calendar come from the Apple apps on this Mac. Nothing is synced to a server.") {
            MFCard {
                connectionRow(.appleMail, title: "Apple Mail · every account in Mail on this Mac",
                              subtitle: "Read from Mail's local store (asks for Full Disk Access the first time); replies send through Mail when you click Send.")
                connectionRow(.appleCalendar, title: "Apple Calendar",
                              subtitle: "Shows your events and adds the ones you approve (asks for Calendar access the first time).")
                MFListRow("Sync to-dos with Reminders",
                          subtitle: "Two-way: reminders show as to-dos and to-dos added here go to Reminders. Off until you turn it on; asks for Reminders access the first time.") {
                    settingToggle("Sync to-dos with Reminders", .remindersSyncEnabled)
                }
                if settings?.remindersSyncEnabled == true {
                    RemindersListsSettings()
                }
                MFListRow("Microsoft 365 and Google",
                          subtitle: "Mail and calendar from these providers arrive in a later version.") {
                    MFBadge(.later)
                }
            }
        }
    }

    static let relaunchHint =
        "If Mference is already on in Full Disk Access, quit and reopen Mference so macOS applies it."

    /// What a connection row shows on the right.
    enum ConnectionDisplay: Equatable {
        case connected, connectButton, openSystemSettings, quitAndReopen, notConnected
        /// Nothing the person can switch on fixes it; the reason is shown.
        case unsupported(String)
    }

    /// Without a wired settings model the row says "Not connected" (honest:
    /// nothing is connected), never "Later": Mail and Calendar are Phase B.
    static func connectionDisplay(_ state: ConnectionState?) -> ConnectionDisplay {
        switch state {
        case .connected: .connected
        case .notConnected: .connectButton
        case .needsSystemSettings: .openSystemSettings
        case .needsRelaunch: .quitAndReopen
        case .unsupported(let detail): .unsupported(detail)
        case nil: .notConnected
        }
    }

    private func connectionRow(_ kind: ConnectionKind, title: String, subtitle: String) -> some View {
        let display = Self.connectionDisplay(settings?.connectionState(kind))
        return MFListRow(title, subtitle: Self.connectionSubtitle(subtitle, display)) {
            switch display {
            case .connected:
                MFBadge(.custom("Connected", .success))
            case .connectButton:
                Button("Connect") { settings?.connect(kind) }
                    .buttonStyle(.mfPrimary)
                    .accessibilityLabel("Connect \(title)")
            case .openSystemSettings:
                Button("Open System Settings") { settings?.connect(kind) }
                    .buttonStyle(.mfSecondary)
                    .accessibilityLabel("Open System Settings for \(title)")
            case .quitAndReopen:
                HStack(spacing: MFSpacing.s) {
                    Button("Open System Settings") { settings?.connect(kind) }
                        .buttonStyle(.mfSecondary)
                        .accessibilityLabel("Open System Settings for \(title)")
                    Button("Quit and Reopen") { AppRelaunch.quitAndReopen() }
                        .buttonStyle(.mfPrimary)
                        .accessibilityLabel("Quit and reopen Mference to apply access for \(title)")
                }
            case .notConnected:
                MFBadge(.custom("Not connected", .neutral))
            case .unsupported:
                MFBadge(.custom("Not supported", .preview))
                    .accessibilityLabel("\(title) is not supported on this Mac")
            }
        }
    }

    /// The row's description, plus the reason when the source is unsupported.
    static func connectionSubtitle(_ subtitle: String, _ display: ConnectionDisplay) -> String {
        if case .unsupported(let detail) = display { return subtitle + "\n" + detail }
        if display == .quitAndReopen { return subtitle + "\n" + relaunchHint }
        return subtitle
    }

    // MARK: Later sections

    /// Settings › Speech (Notes spec 4.8): N3's `SpeechSettingsView`.
    private var speechSection: some View {
        section("Speech", "Dictation, meeting transcripts and audio files, all transcribed on this Mac.") {
            if let voice {
                SpeechSettingsView(model: voice.settings)
            } else {
                MFCard {
                    MFListRow("Fluid Speech Pro", subtitle: "Not available in this build yet.")
                }
            }
        }
    }

    private var shortcutsSection: some View {
        section("Shortcuts", "Keyboard shortcuts in the Mference window.") {
            MFCard {
                ForEach(ShellModel.sections + [.settings]) { section in
                    MFListRow(section == .settings ? "Open Settings" : "Go to \(section.title)") {
                        MFKeycap("⌘\(String(ShellModel.shortcut(for: section).character))")
                    }
                }
                MFListRow("Search") { MFKeycap("⌘K") }
            }
        }
    }

    // MARK: Updates

    /// Settings › Updates (App/docs/UPDATES.md section 2): the person's
    /// choices, Check Now, the last check, a waiting update, and what a check
    /// sends.
    private var updatesSection: some View {
        section("Updates", "Signed releases of Mference update themselves. You choose when it checks.") {
            MFCard {
                if let updates {
                    if case .unavailable(let reason) = updates.status {
                        MFListRow("Updates", subtitle: reason) {
                            MFBadge(.custom("Not available", .neutral))
                        }
                    } else {
                        updateRows(updates)
                    }
                    MFListRow("What a check sends", subtitle: UpdatePrivacy.note)
                } else {
                    MFListRow("Updates", subtitle: "Not available in this build yet.")
                }
            }
        }
    }

    @ViewBuilder
    private func updateRows(_ updates: any UpdateServicing) -> some View {
        MFListRow("Check for updates automatically",
                  subtitle: "Once a day, never while offline mode is on.") {
            Toggle("Check for updates automatically", isOn: Binding(
                get: { updates.automaticallyChecks }, set: { updates.automaticallyChecks = $0 }))
                .toggleStyle(.mf)
        }
        MFListRow("Download updates automatically",
                  subtitle: "A new version downloads in the background and installs when you quit Mference. When off, Mference asks first.") {
            Toggle("Download updates automatically", isOn: Binding(
                get: { updates.automaticallyChecks && updates.automaticallyDownloads },
                set: { updates.automaticallyDownloads = $0 }))
                .toggleStyle(.mf)
                .disabled(!updates.automaticallyChecks)
        }
        MFListRow("Beta versions",
                  subtitle: "Also offer versions before their release. They may have rough edges.") {
            Toggle("Beta versions", isOn: Binding(
                get: { updates.includesBetaUpdates }, set: { updates.includesBetaUpdates = $0 }))
                .toggleStyle(.mf)
        }
        if let pending = updates.pendingInstall {
            MFListRow("Update ready", subtitle: pending.message) {
                if !pending.installsAtQuit && !pending.noticeDismissed {
                    Button("Later") { updates.installLater() }
                        .buttonStyle(.mfSecondary)
                }
                Button("Install Now") { updates.installNow() }
                    .buttonStyle(.mfPrimary)
                    .accessibilityLabel("Install Mference \(pending.version) now")
            }
        }
        MFListRow("Check now", subtitle: Self.updateStatusLine(updates)) {
            Button("Check Now") { updates.checkNow() }
                .buttonStyle(.mfSecondary)
                .disabled(updates.checkBlockedReason != nil || updates.status == .checking)
                .help(updates.checkBlockedReason ?? "Check for a new version of Mference")
        }
    }

    /// The Check Now row's line: why it cannot run, else the last result.
    static func updateStatusLine(_ updates: any UpdateServicing) -> String {
        if let reason = updates.checkBlockedReason { return reason }
        let last = updates.lastCheck.map { "Last checked \($0.formatted(.relative(presentation: .named)))." }
            ?? "Not checked yet."
        switch updates.status {
        case .checking: return "Checking…"
        case .upToDate: return "You have the newest version. " + last
        case .available(let version): return "Mference \(version) is available."
        case .failed(let message): return message
        case .idle, .unavailable: return last
        }
    }

    private var iPhoneSection: some View {
        section("iPhone", "Mference on iPhone runs Quick itself and hands off to this Mac on the same Wi-Fi.") {
            MFCard {
                MFListRow("Pair an iPhone", subtitle: "Arrives with the iPhone app in a later version.") {
                    MFBadge(.later)
                }
            }
        }
    }

    // MARK: Helpers

    private func settingToggle(_ label: String, _ setting: SettingSwitch) -> some View {
        let blocked = setting == .webSearchEnabled && offline
        return Toggle(label, isOn: Binding(
            get: { setting == .webSearchEnabled ? Self.webSearchShown(settings) : settings.map(setting.get) ?? false },
            set: { value in if let settings { setting.set(settings, value) } }))
            .toggleStyle(.mf)
            .disabled(settings == nil || blocked)
    }
}

/// The on/off settings, so one toggle helper can bind any of them.
enum SettingSwitch {
    case webSearchEnabled, offlineMode, blockRemoteMailContent, remindersSyncEnabled, useAppleModel

    func get(_ settings: any AppSettingsModel) -> Bool {
        switch self {
        case .webSearchEnabled: settings.webSearchEnabled
        case .offlineMode: settings.offlineMode
        case .blockRemoteMailContent: settings.blockRemoteMailContent
        case .remindersSyncEnabled: settings.remindersSyncEnabled
        case .useAppleModel: settings.useAppleModel
        }
    }

    func set(_ settings: any AppSettingsModel, _ value: Bool) {
        switch self {
        case .webSearchEnabled: settings.webSearchEnabled = value
        case .offlineMode: settings.offlineMode = value
        case .blockRemoteMailContent: settings.blockRemoteMailContent = value
        case .remindersSyncEnabled: settings.remindersSyncEnabled = value
        case .useAppleModel: settings.useAppleModel = value
        }
    }
}

enum SettingsMetrics {
    static let sidebarWidth: CGFloat = 200
    static let sidebarRowPadding: CGFloat = 7
    static let pagePadding = CGSize(width: 30, height: 22)
    static let backButtonInset: CGFloat = 18
    static let sectionSpacing: CGFloat = 26
    static let memoryPreview = 3
    static let editorSize = CGSize(width: 440, height: 120)
}

enum MemoryEditTarget: Identifiable, Hashable {
    case new
    case existing(MemoryEntry)

    var id: String {
        switch self {
        case .new: "new"
        case .existing(let entry): entry.id.uuidString
        }
    }
}

/// Add or edit one remembered thing.
struct MemoryEditor: View {
    let target: MemoryEditTarget
    let onSave: (String) -> Void
    @State private var text: String
    @Environment(\.dismiss) private var dismiss

    init(target: MemoryEditTarget, onSave: @escaping (String) -> Void) {
        self.target = target
        self.onSave = onSave
        if case .existing(let entry) = target {
            _text = State(initialValue: entry.text)
        } else {
            _text = State(initialValue: "")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text(target == .new ? "Remember something" : "Edit memory")
                .font(MFFont.sectionTitle)
                .foregroundStyle(MFColor.ink)
            if case .existing(let entry) = target {
                Text(entry.source)
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.secondary)
            }
            TextEditor(text: $text)
                .font(MFFont.body)
                .frame(width: SettingsMetrics.editorSize.width, height: SettingsMetrics.editorSize.height)
                .padding(MFSpacing.xs)
                .background(RoundedRectangle(cornerRadius: MFRadius.m).fill(MFColor.surface))
                .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.hairlineStrong, lineWidth: MFLayout.hairline))
                .accessibilityLabel("Memory text")
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                    .buttonStyle(.mfSecondary)
                    .keyboardShortcut(.cancelAction)
                Button("Save") {
                    onSave(text)
                    dismiss()
                }
                .buttonStyle(.mfPrimary)
                .keyboardShortcut(.defaultAction)
                .disabled(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(MFSpacing.xl)
    }
}
