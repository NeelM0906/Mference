import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Where the chat screen hands off to the rest of the app. The shell wires
/// these; the defaults do nothing (previews, snapshots).
public struct ChatActions {
    /// "Review" on the Memory card: Settings > Memory.
    public var openMemorySettings: @MainActor () -> Void
    /// "Manage models" in the picker: the model library.
    public var openModelLibrary: @MainActor () -> Void
    /// "Tool settings…" in the permission seat: Settings › Tools; nil hides
    /// the link while that pane is not shown.
    public var openToolSettings: (@MainActor () -> Void)?
    /// "Open in Mail" on a change tool's row: what the change made, in its
    /// own section. Nil hides the buttons (previews, snapshots).
    public var openToolTarget: (@MainActor @Sendable (ToolOpenTarget) -> Void)?

    public init(openMemorySettings: @escaping @MainActor () -> Void = {},
                openModelLibrary: @escaping @MainActor () -> Void = {},
                openToolSettings: (@MainActor () -> Void)? = nil,
                openToolTarget: (@MainActor @Sendable (ToolOpenTarget) -> Void)? = nil) {
        self.openToolSettings = openToolSettings
        self.openToolTarget = openToolTarget
        self.openMemorySettings = openMemorySettings
        self.openModelLibrary = openModelLibrary
    }
}

/// Initial UI state, for snapshots of the mockup's states (02b picker open,
/// 02c steps expanded).
public struct ChatPresentation: Sendable, Hashable {
    public var pickerOpen: Bool
    public var stepsExpanded: Bool

    public init(pickerOpen: Bool = false, stepsExpanded: Bool = false) {
        self.pickerOpen = pickerOpen
        self.stepsExpanded = stepsExpanded
    }
}

/// The Chat section (mockup 02, 02b, 02c): conversation sidebar, title bar,
/// messages, composer with the model picker.
public struct ChatView: View {
    @Bindable var model: ChatViewModel
    let actions: ChatActions
    let presentation: ChatPresentation
    let skills: SkillLibrary?

    public init(model: ChatViewModel, actions: ChatActions = ChatActions(),
                presentation: ChatPresentation = ChatPresentation(), skills: SkillLibrary? = nil) {
        self.model = model
        self.skills = skills
        self.actions = actions
        self.presentation = presentation
    }

    public var body: some View {
        ChatDetail(model: model, actions: actions, presentation: presentation, skills: skills)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(MFColor.surface)
            .task { model.start() }
    }
}

/// Title bar, messages and composer.
struct ChatDetail: View {
    @Bindable var model: ChatViewModel
    let actions: ChatActions
    /// The seat menu hanging over the messages, if one is open.
    @State private var menu: ComposerMenu?
    /// The "/" menu, open while the message is a command.
    @State private var slash = SlashMenu()
    @State private var harness: LiveChatHarness
    @Environment(MailToolsAccess.self) private var mailAccess: MailToolsAccess?

    init(model: ChatViewModel, actions: ChatActions, presentation: ChatPresentation, skills: SkillLibrary?) {
        self.model = model
        self.actions = actions
        self.presentation = presentation
        _menu = State(initialValue: presentation.pickerOpen ? .model(.models) : nil)
        _harness = State(initialValue: LiveChatHarness(chat: model, skills: skills))
    }

    let presentation: ChatPresentation

    @State private var detailHeight = MFLayout.defaultWindow.height

    var body: some View {
        let home = ChatEmptyLayout.isCentered(model)
        VStack(spacing: 0) {
            if home {
                HStack(alignment: .top) {
                    ChatGreetingView(model: model, openModelLibrary: actions.openModelLibrary)
                    Spacer()
                    privateToggle
                        .padding(MFSpacing.xs)
                        .background(MFColor.surface.opacity(0.94), in: Capsule())
                }
                .frame(maxWidth: MFLayout.contentMaxWidth)
                .padding(.horizontal, MFSpacing.xxl)
                .padding(.top, MFSpacing.xxl)
                .padding(.bottom, MFSpacing.xl)
            } else {
                titleBar
                Divider()
                MessageList(model: model, stepsExpanded: presentation.stepsExpanded, harness: harness,
                            mailAccess: mailAccess)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .environment(\.openToolTarget, actions.openToolTarget.map(OpenToolTargetAction.init(handler:)))
            }
            VStack(alignment: .leading, spacing: MFSpacing.m) {
                if model.historyTrimmed { LongChatNotice(model: model) }
                if let notice = model.contextUsage?.partialFileNotice {
                    Label(notice, systemImage: "exclamationmark.triangle")
                        .font(MFFont.callout)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let note = model.modelNote, !model.needsFirstModel {
                    ModelNoteNotice(note: note, openModelLibrary: actions.openModelLibrary)
                }
                if let load = model.visibleLoad { ModelLoadCard(model: model, load: load) }
                Composer(model: model, harness: harness, menu: $menu, slash: $slash, actions: actions,
                         homeHeight: home ? detailHeight : nil)
            }
            .frame(maxWidth: home ? MFLayout.contentMaxWidth : ChatMetrics.columnWidth)
            .padding(.horizontal, home ? MFSpacing.xxl : MFSpacing.xl)
            .padding(.bottom, MFSpacing.l)
            .zIndex(2)
            if home {
                if let error = model.errorMessage {
                    HStack {
                        ErrorLine(message: error, retry: ErrorLine.retryAction(for: model, error: error, home: true))
                        Spacer()
                        Button("Dismiss", systemImage: "xmark") { model.errorMessage = nil }
                            .labelStyle(.iconOnly).buttonStyle(.plain)
                    }
                    .frame(maxWidth: MFLayout.contentMaxWidth)
                    .padding(.horizontal, MFSpacing.xxl)
                }
                TodayBoard()
            }
            Color.clear.frame(height: 0)
                .overlay(alignment: .bottom) {
                    if ComposerLayout.closesOnClick(menu: menu, slash: slash, skills: harness,
                                                    isAnswering: harness.isAnswering, draft: model.draft) {
                        Color.clear.frame(height: detailHeight)
                            .contentShape(Rectangle())
                            .onTapGesture { ComposerLayout.clickBeside(menu: &menu, slash: &slash) }
                            .accessibilityHidden(true)
                    }
                }
                .zIndex(1)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        // Escape in one chat closes nothing in the next.
        .onChange(of: model.selectedID) { slash = SlashMenu() }
        .background(alignment: .top) {
            // Keep the horizon in place and soften the art where messages scroll.
            Landscape()
                .frame(height: 336)
                .mask(LinearGradient(stops: [
                    .init(color: .black, location: 0),
                    .init(color: .black.opacity(home ? 1 : 0.38), location: 0.16)
                ], startPoint: .top, endPoint: .bottom))
        }
        .coordinateSpace(.named(SeatMenuRoom.space))
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { detailHeight = $0 }
    }

    private var titleBar: some View {
        HStack(spacing: MFSpacing.s) {
            Text(model.title)
                .font(MFFont.headline)
                .foregroundStyle(MFColor.ink)
                .lineLimit(1)
                .accessibilityAddTraits(.isHeader)
            privateToggle
            Spacer(minLength: 0)
        }
        .padding(.horizontal, MFSpacing.xl)
        .padding(.vertical, MFSpacing.m)
    }

    static func privacyHelp(isPrivate: Bool) -> String {
        let action = isPrivate ? "Switch to regular chat." : "Make this chat private and remove memories saved from it."
        return action + " In private chats, ordinary replies can use enabled memories. Private chats never add memories. “Ask about sources” never uses Memory."
    }

    private var privateToggle: some View {
        Button {
            model.setPrivate(!model.isPrivate)
        } label: {
            ChatChip(systemImage: model.isPrivate ? "lock" : "lock.open",
                     title: model.isPrivate ? "Private chat" : "Regular chat",
                     foreground: model.isPrivate ? MFColor.secondary : MFColor.tertiary)
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help(Self.privacyHelp(isPrivate: model.isPrivate))
        .alert("Couldn’t change this chat’s privacy", isPresented: $model.privacyChangeFailed) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("The privacy setting is unchanged. Check the chat before trying again.")
        }
        .accessibilityLabel("Private chat")
        .accessibilityValue(model.isPrivate ? "On" : "Off")
        .accessibilityAddTraits(.isToggle)
    }
}

/// Shown above the composer when Apple's model left out the oldest messages
/// of a long chat to fit its context.
struct LongChatNotice: View {
    @Bindable var model: ChatViewModel

    var body: some View {
        HStack(spacing: MFSpacing.compact) {
            Text("This chat is longer than Apple’s model can read at once, so it sees your latest messages only.")
                .font(MFFont.preview)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: MFSpacing.s)
            if let target = model.longChatModel {
                Button("Switch to \(target.name)") { model.selectModel(target) }
                    .buttonStyle(.plain)
                    .font(MFFont.preview.weight(.medium))
                    .foregroundStyle(MFColor.accent)
            }
        }
        .padding(.horizontal, MFSpacing.comfortable)
        .padding(.vertical, MFSpacing.compact)
        .background(MFColor.approvalFill, in: RoundedRectangle(cornerRadius: MFRadius.m))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.approvalBorder))
        .accessibilityElement(children: .contain)
    }
}

/// A small static capsule ("Private", "Sample conversation").
struct ChatChip: View {
    var systemImage: String?
    var title: String
    var foreground: Color = MFColor.secondary
    var background: Color = MFColor.fill

    var body: some View {
        HStack(spacing: MFSpacing.xs) {
            if let systemImage {
                Image(systemName: systemImage).imageScale(.small)
            }
            Text(title)
        }
        .font(MFFont.chip)
        .foregroundStyle(foreground)
        .padding(.horizontal, MFSpacing.s)
        .padding(.vertical, MFSpacing.xs)
        .background(background, in: Capsule())
    }
}
