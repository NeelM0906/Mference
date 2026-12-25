import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Workspace destinations and recent conversations share the sidebar.
struct ChatSidebar: View {
    @Bindable var model: ChatViewModel
    let actions: ChatActions
    /// The chat whose Delete was chosen, waiting for the person to confirm.
    @State private var pendingDelete: ConversationGroups.Row?

    @Environment(ShellModel.self) private var shell: ShellModel?
    @Environment(MailInboxModel.self) private var inbox: MailInboxModel?
    enum Destination {
        case new(isPrivate: Bool)
        case conversation(UUID)

        @MainActor func open(_ model: ChatViewModel) {
            switch self {
            case .new(let isPrivate): model.newChat(isPrivate: isPrivate)
            case .conversation(let id): model.select(id)
            }
        }
    }

    @MainActor struct PendingDestination {
        private let destination: Destination
        private weak var source: ChatViewModel?
        private let owner: UUID?
        private let product: AppModel
        private let isPrivate: Bool
        private let revision: UInt64
        private let files: [UUID]

        init(_ destination: Destination, from model: ChatViewModel) {
            self.destination = destination
            source = model
            owner = model.selectedID
            product = model.model
            isPrivate = model.isPrivate
            revision = model.draftRevision
            files = model.pendingAttachments.map(\.id)
        }

        func confirm(_ model: ChatViewModel) -> Bool {
            guard source === model, owner == model.selectedID, product == model.model,
                  isPrivate == model.isPrivate, revision == model.draftRevision,
                  files == model.pendingAttachments.map(\.id) else { return false }
            if case .conversation(let id) = destination {
                guard owner != id, (try? model.store.conversation(id: id)) != nil else { return false }
            }
            // Navigation parks text in saved chats. Discard the confirmed question
            // before it can be parked and later sent without its files.
            model.draft = ""
            destination.open(model)
            return true
        }
    }

    @State private var pendingDestination: PendingDestination?
    @State private var hovered: String?

    /// The workspace's sections, in the sidebar's order.
    static let sections = AppSection.offered([.mail, .meetings, .calendar, .notes, .errands, .find, .scan, .skills])

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            HStack(spacing: MFSpacing.s) {
                newChatButton
                newPrivateChatButton
            }
            if let shell {
                destination("Search", "magnifyingglass", key: "⌘K") { shell.isSearchPresented = true }
            }
            ScrollView {
                VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                    if let shell {
                        heading("Workspace")
                        destination("Today", "house", selected: shell.selection == .chat && model.selectedID == nil) {
                            if model.selectedID != nil { start(false) } else { shell.show(.chat) }
                        }
                        ForEach(Self.sections) { section in
                            destination(section == .mail ? "Inbox" : section.title, section.systemImage,
                                        key: section == .mail ? unread : "", selected: shell.selection == section) {
                                shell.show(section)
                            }
                        }
                        destination("Memory", "brain", selected: shell.selection == .settings && shell.settingsPane == .memory) {
                            actions.openMemorySettings()
                        }
                    }
                    ForEach(model.groups.groups) { group in
                        section(group).padding(.top, MFSpacing.l)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .scrollIndicators(.automatic)
            if let shell {
                Divider()
                destination("Models", "cpu", key: model.model.shortName,
                            selected: shell.selection == .settings && shell.settingsShowsLibrary) {
                    shell.openSettings(.models, showingLibrary: true)
                }
                HStack {
                    destination("Settings", "gearshape", selected: shell.selection == .settings
                                && !shell.settingsShowsLibrary && shell.settingsPane != .memory) {
                        if shell.selection == .settings && (shell.settingsShowsLibrary || shell.settingsPane == .memory) {
                            shell.openSettings(.models)
                        } else { shell.toggleSettings() }
                    }
                    Menu {
                        ForEach(ShellModel.Appearance.allCases, id: \.self) { choice in
                            Button {
                                shell.setAppearance(choice)
                            } label: {
                                Label(choice.title, systemImage: shell.appearance == choice ? "checkmark" : choice.systemImage)
                            }
                        }
                    } label: {
                        Image(systemName: shell.appearance.systemImage)
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                    .help("Appearance")
                    .accessibilityLabel("Appearance")
                }
            }
        }
        .padding(.horizontal, MFSpacing.m)
        .padding(.vertical, MFSpacing.m)
        .background(MFColor.sidebar)
        .confirmationDialog("Discard the unsent draft?", isPresented: Binding(
            get: { pendingDestination != nil }, set: { if !$0 { pendingDestination = nil } }),
            titleVisibility: .visible, presenting: pendingDestination) { value in
                Button("Discard draft", role: .destructive) {
                    if value.confirm(model) { shell?.show(.chat) }
                }
                Button("Cancel", role: .cancel) {}
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Chats")
        .alert("Couldn’t delete the chat", isPresented: $model.deletionFailed) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("Check the chat list before trying again. Mference couldn’t confirm that the chat was deleted.")
        }
        .confirmationDialog(confirmation?.title ?? "",
                            isPresented: Binding(get: { pendingDelete != nil },
                                                 set: { if !$0 { pendingDelete = nil } }),
                            titleVisibility: .visible) {
            Button(confirmation?.button ?? "Delete", role: .destructive) {
                guard let row = pendingDelete else { return }
                pendingDelete = nil
                Task { await model.delete(row.id) }
            }
            Button("Cancel", role: .cancel) { pendingDelete = nil }
        } message: {
            Text(confirmation?.message ?? "")
        }
    }

    private var confirmation: DeleteConfirmation? {
        pendingDelete.map { DeleteConfirmation.chat(titled: $0.title) }
    }

    private var newChatButton: some View {
        Button {
            start(false)
        } label: {
            HStack(spacing: MFSpacing.s) {
                Image(systemName: "square.and.pencil")
                Text("New chat")
                    .font(MFFont.calloutEmphasis)
                if shell?.selection == .chat {
                    Text("⌘N")
                        .font(MFFont.keycap)
                        .frame(minWidth: ChatMetrics.keycap, minHeight: ChatMetrics.keycap)
                        .padding(.horizontal, MFSpacing.xs)
                        .background(MFColor.onInk.opacity(0.12), in: RoundedRectangle(cornerRadius: MFRadius.xs))
                        .accessibilityHidden(true)
                }
            }
            .foregroundStyle(MFColor.onInk)
            .frame(maxWidth: .infinity)
            .padding(.vertical, MFSpacing.s + MFSpacing.xxs)
            .background(MFColor.accentStrong, in: RoundedRectangle(cornerRadius: MFRadius.s))
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .keyboardShortcut(shell?.selection == .chat ? KeyboardShortcut("n", modifiers: .command) : nil)
        .accessibilityLabel("New chat")
        .accessibilityHint(shell?.selection == .chat ? "Command N" : "")
    }

    /// A private chat: never used for memory, listed under Private.
    private var newPrivateChatButton: some View {
        Button {
            start(true)
        } label: {
            Image(systemName: "lock")
                .font(MFFont.calloutEmphasis)
                .foregroundStyle(MFColor.ink)
                .frame(width: ChatMetrics.sidebarButton, height: ChatMetrics.sidebarButton)
                .background(MFColor.fill, in: Circle())
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .keyboardShortcut("n", modifiers: [.command, .shift])
        .help("New private chat (⇧⌘N)")
        .accessibilityLabel("New private chat")
        .accessibilityHint("Shift Command N. Private chats are never used for memory")
    }

    private func section(_ group: ConversationGroups.Group) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.xxs) {
            Text(group.title.uppercased())
                .font(MFFont.sectionHeader)
                .tracking(MFFont.sectionHeaderTracking)
                .foregroundStyle(MFColor.tertiary)
                .padding(.horizontal, MFSpacing.s)
                .padding(.bottom, MFSpacing.xs)
                .accessibilityAddTraits(.isHeader)
            ForEach(group.rows) { row in
                ConversationRow(row: row, isSelected: (shell?.selection ?? .chat) == .chat && row.id == model.selectedID) {
                    if model.selectedID == row.id { shell?.show(.chat) }
                    else { request(.conversation(row.id)) }
                } onDelete: {
                    pendingDelete = row
                }
            }
        }
    }

    private var unread: String {
        guard let inbox, inbox.folder == .favorite(.inbox), inbox.unreadInFolder > 0 else { return "" }
        return inbox.unreadInFolder.formatted()
    }

    private func start(_ privateChat: Bool) {
        request(.new(isPrivate: privateChat))
    }

    private func request(_ destination: Destination) {
        if (model.selectedID == nil && !model.draft.isEmpty) || !model.pendingAttachments.isEmpty {
            pendingDestination = PendingDestination(destination, from: model)
        } else {
            destination.open(model)
            shell?.show(.chat)
        }
    }

    private func heading(_ text: String) -> some View {
        Text(text.uppercased())
            .font(MFFont.sectionHeader)
            .tracking(MFFont.sectionHeaderTracking)
            .foregroundStyle(MFColor.tertiary)
            .padding(.top, MFSpacing.m)
            .padding(.horizontal, MFSpacing.s)
            .padding(.bottom, MFSpacing.xs)
    }

    private func destination(_ label: String, _ symbol: String, key: String = "", selected: Bool = false,
                             action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: MFSpacing.compact) {
                Image(systemName: symbol).frame(width: MFSpacing.l)
                Text(label).lineLimit(1)
                Spacer(minLength: 0)
                if !key.isEmpty { Text(key).font(MFFont.caption).foregroundStyle(MFColor.tertiary).lineLimit(1) }
            }
            .font(selected ? MFFont.rowTitle : MFFont.bodySmallEmphasis)
            .foregroundStyle(selected ? MFColor.accent : MFColor.secondary)
            .padding(.horizontal, MFSpacing.compact)
            .frame(height: ChatMetrics.sidebarButton)
            .background(selected ? MFColor.sidebarSelected : hovered == label ? MFColor.fill : .clear,
                        in: RoundedRectangle(cornerRadius: MFRadius.s))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { inside in hovered = inside ? label : nil }
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct ConversationRow: View {
    let row: ConversationGroups.Row
    let isSelected: Bool
    let onSelect: () -> Void
    let onDelete: () -> Void
    @State private var isHovered = false

    var body: some View {
        Button(action: onSelect) {
            HStack(spacing: MFSpacing.s) {
                if row.isPrivate {
                    Image(systemName: "lock")
                        .imageScale(.small)
                        .accessibilityHidden(true)
                }
                Text(row.title)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 0)
            }
            .font(isSelected ? MFFont.calloutEmphasis : MFFont.callout)
            .foregroundStyle(MFColor.ink)
            .padding(.horizontal, MFSpacing.s + MFSpacing.xxs)
            .padding(.vertical, MFSpacing.s)
            .background(isSelected ? MFColor.fill : (isHovered ? MFColor.fillSubtle : .clear),
                        in: RoundedRectangle(cornerRadius: MFRadius.s))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.s))
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .contextMenu {
            Button("Delete Chat\u{2026}", role: .destructive, action: onDelete)
        }
        .accessibilityLabel(row.isPrivate ? "\(row.title), private" : row.title)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}
