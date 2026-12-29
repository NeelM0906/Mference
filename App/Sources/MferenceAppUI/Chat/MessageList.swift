import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The scrolling conversation: user bubbles, answers, the answer being
/// written, and the error line.
struct MessageList: View {
    @Bindable var model: ChatViewModel
    let stepsExpanded: Bool
    /// The long-chat rows' source; nil keeps today's steps disclosure.
    var harness: LiveChatHarness?
    /// Offers "Reopen Mference" on a mail step (`LongChatLayout`).
    var mailAccess: MailToolsAccess?
    /// Tool steps under answers and the summary divider (long chats).
    @State private var layout = LongChatLayout()

    private static let bottomID = "chat-bottom"
    /// Whether the list follows a growing answer (only at its end).
    @State private var follow = ChatScrollFollow()

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 0) {
                    VStack(alignment: .leading, spacing: MFSpacing.l + MFSpacing.xxs) {
                        if model.messages.isEmpty, model.visibleStreaming == nil {
                            EmptyChat(model: model)
                        }
                        ForEach(model.messages) { message in
                            let isLast = message.id == lastAnswerID && !model.isGenerating
                            let retry = retryAction(for: message)
                            MessageView(message: message,
                                        isLastAnswer: isLast,
                                        stepsExpanded: stepsExpanded,
                                        toolGroup: layout.groups[message.id],
                                        onRegenerate: retry,
                                        onAnswerFromGathered: isLast && model.canAnswerFromGathered
                                            ? { model.answerFromGathered() } : nil,
                                        onAnswerNow: model.canAnswerNow && message.id == model.messages.last?.id
                                            ? { model.answerNow() } : nil,
                                        retryModel: model.model,
                                        memoryChat: model)
                            if message.role == .user, let retry {
                                Button("Try again", action: retry)
                                    .buttonStyle(.mfSecondary)
                                    .frame(maxWidth: .infinity, alignment: .trailing)
                            }
                            if message.role == .assistant, model.isPrivate,
                               message.id == model.messages.dropFirst().first?.id {
                                ReviewExcerptsButton(chat: model, answer: message)
                            }
                            if message.id == layout.dividerAfter, let divider = layout.divider {
                                SummaryDividerView(item: divider)
                            }
                        }
                        if let streaming = model.visibleStreaming {
                            if let progress = model.visibleAnswerProgress, !progress.isWriting {
                                // Board 2: the steps while tools may run, until
                                // the answer's text starts.
                                AnswerProgressCard(progress: progress, steps: streaming.steps,
                                                   onAnswerNow: { model.stopToolsAndAnswer() },
                                                   onStop: { model.stop() })
                            } else {
                                MessageView(message: streaming, isLastAnswer: false, stepsExpanded: false,
                                            onRegenerate: nil)
                            }
                        }
                        if let error = model.errorMessage {
                            ErrorLine(message: error, retry: ErrorLine.retryAction(for: model, error: error))
                        }
                    }
                    .frame(maxWidth: ChatMetrics.columnWidth, alignment: .leading)
                    .padding(.horizontal, MFSpacing.xl)
                    .padding(.vertical, MFSpacing.xl)
                    .frame(maxWidth: .infinity)
                    // Below the padding: `scrollTo(.bottom)` rests at the
                    // content's true end, where a scroll down also stops, so the
                    // list's own scroll never reads as a scroll up.
                    Color.clear.frame(height: ChatMetrics.hairlineWidth).id(Self.bottomID)
                }
            }
            .onScrollGeometryChange(for: ChatScrollFollow.Geometry.self) { geometry in
                ChatScrollFollow.Geometry(offsetY: geometry.visibleRect.minY,
                                          visibleHeight: geometry.visibleRect.height,
                                          contentHeight: geometry.contentSize.height)
            } action: { _, geometry in
                follow.observe(geometry)
            }
            .onScrollPhaseChange { _, phase in
                follow.interacting(phase == .interacting || phase == .tracking)
            }
            .overlay(alignment: .bottom) {
                if follow.showsJumpToLatest {
                    JumpToLatestButton {
                        follow.jumpToLatest()
                        proxy.scrollTo(Self.bottomID, anchor: .bottom)
                    }
                    .padding(.bottom, MFSpacing.s)
                }
            }
            // The load card and notices above the composer shrink the list:
            // a list that showed its end keeps showing it, so the last
            // answer's actions row stays above them (model check
            // 2026-12-08). A list scrolled up to read stays where it is.
            .onChange(of: Self.aboveComposer(model)) {
                guard follow.autoScrolls else { return }
                Task { @MainActor in proxy.scrollTo(Self.bottomID, anchor: .bottom) }
            }
            // Sending a message or opening a chat goes to the end and follows.
            .onChange(of: ChatScrollFollow.jumpKey(model)) { old, new in
                if old.chat != new.chat { follow.reset() } else { follow.jumpToLatest() }
                proxy.scrollTo(Self.bottomID, anchor: .bottom)
            }
            .onChange(of: LayoutKey(model, offersReopen: mailAccess?.needsReopen == true), initial: true) {
                harness?.mailAccess = mailAccess
                if let harness { layout = harness.longChatLayout() }
            }
            // The answer's text, reasoning and tool rows grow it; the list
            // follows only while the person is at its end.
            .onChange(of: ChatScrollFollow.growth(model)) {
                // After this update's scroll callbacks: a wheel tick that
                // came with the token stops following first (review R1-3).
                Task { @MainActor in
                    guard follow.autoScrolls else { return }
                    proxy.scrollTo(Self.bottomID, anchor: .bottom)
                }
            }
            .onChange(of: model.messages.count) {
                guard follow.autoScrolls else { return }
                proxy.scrollTo(Self.bottomID, anchor: .bottom)
            }
            // A gesture that ended at the end catches up with what arrived.
            .onChange(of: follow.autoScrolls) { _, autoScrolls in
                if autoScrolls { proxy.scrollTo(Self.bottomID, anchor: .bottom) }
            }
        }
    }

    /// The end of the content is in view: within the list's bottom padding
    /// (where `scrollTo(.bottom)` rests) plus about one row, for an error
    /// line or a rewrap added since.
    static func isAtBottom(offsetY: Double, visibleHeight: Double, contentHeight: Double) -> Bool {
        ChatScrollFollow.isAtEnd(.init(offsetY: offsetY, visibleHeight: visibleHeight, contentHeight: contentHeight))
    }

    /// What sits above the composer and changes the list's height: the load
    /// card (and its detail line) and the chat's notices.
    struct AboveComposer: Equatable {
        var load: AppModel?
        var waiting: Bool
        var behind: AppModel?
        var note: String?
        var trimmed: Bool
    }

    static func aboveComposer(_ model: ChatViewModel) -> AboveComposer {
        AboveComposer(load: model.visibleLoad?.model, waiting: model.isWaitingForLoad,
                      behind: model.modelWaitingBehindLoad, note: model.modelNote, trimmed: model.historyTrimmed)
    }

    func retryAction(for message: ChatMessageItem) -> (() -> Void)? {
        let target = message.id
        guard model.canRequestReply, let chat = model.selectedID, model.messages.last?.id == target else { return nil }
        // A failure before any text may leave just the question on return.
        // Never retry a hidden tool turn or duplicate the error line.
        let isQuestion = message.role == .user
        if isQuestion {
            guard model.errorMessage == nil, model.selectedConversation?.orderedMessages.last?.id == target else { return nil }
        }
        let selection = model.modelSelectionID
        return {
            guard model.selectedID == chat, model.messages.last?.id == target,
                  model.modelSelectionID == selection,
                  !isQuestion || model.errorMessage == nil,
                  model.selectedConversation?.orderedMessages.last?.id == target else { return }
            model.regenerate()
        }
    }

    private var lastAnswerID: UUID? {
        guard let last = model.messages.last, last.role == .assistant else { return nil }
        return last.id
    }
}

/// Shown while the list does not follow the answer: back to its end.
struct JumpToLatestButton: View {
    static let title = "Jump to latest"
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Label(Self.title, systemImage: "arrow.down")
                .labelStyle(.titleAndIcon)
                .font(MFFont.chip)
                .foregroundStyle(MFColor.secondary)
                .padding(.horizontal, MFSpacing.s + MFSpacing.xxs)
                .frame(height: ChatMetrics.controlHeight)
                .background(MFColor.surface, in: Capsule())
                .overlay(Capsule().strokeBorder(MFColor.hairline))
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityHint("Scrolls to the end of the conversation and follows the answer")
    }
}

struct EmptyChat: View {
    let model: ChatViewModel

    static func subtitle(_ model: ChatViewModel) -> String {
        model.webEnabled
            ? "\(model.model.shortName) answers on this Mac. Web search is on for this chat."
            : "\(model.model.shortName) answers on this Mac. Web search is off."
    }

    var body: some View {
        VStack(spacing: MFSpacing.s) {
            Text("What can I help with?")
                .font(MFFont.title)
                .foregroundStyle(MFColor.ink)
            Text(Self.subtitle(model))
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, MFSpacing.xxl * 3)
    }
}

struct ErrorLine: View {
    let message: String
    /// "Try again", only when the error came from writing an answer.
    let retry: (() -> Void)?

    static func retryAction(for model: ChatViewModel, error: String, home: Bool = false) -> (() -> Void)? {
        guard model.canRetryAfterError, home || model.canRequestReply,
              let chat = model.selectedID, let conversation = model.selectedConversation,
              conversation.model == model.model, let tail = conversation.orderedMessages.last?.id else { return nil }
        let target = model.model
        let visible = model.messages.last?.id
        let selection = model.modelSelectionID
        return {
            guard model.selectedID == chat, model.errorMessage == error,
                  model.modelSelectionID == selection,
                  model.canRetryAfterError, model.canRequestReply,
                  model.messages.last?.id == visible,
                  model.model == target, let current = model.selectedConversation,
                  current.model == target, current.orderedMessages.last?.id == tail else { return }
            model.regenerate()
        }
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MFSpacing.s) {
            Image(systemName: "exclamationmark.circle")
                .accessibilityHidden(true)
            Text(message)
                .fixedSize(horizontal: false, vertical: true)
            if let retry {
                Button("Try again", action: retry)
                    .buttonStyle(.plain)
                    .font(MFFont.calloutEmphasis)
                    .foregroundStyle(MFColor.accent)
            }
        }
        .font(MFFont.callout)
        .foregroundStyle(MFColor.danger)
        .accessibilityElement(children: .combine)
    }
}

/// One user bubble or one answer.
/// What the long-chat layout is read again for.
struct LayoutKey: Equatable {
    var chat: UUID?
    var messages: [UUID]
    var summarizing: Bool
    var lateResults: Int
    var offersReopen: Bool

    init(_ model: ChatViewModel, offersReopen: Bool = false) {
        self.offersReopen = offersReopen
        chat = model.selectedID
        messages = model.messages.map(\.id)
        summarizing = model.isSummarizing
        lateResults = model.lateResultCount
    }
}

/// Parsing a large export belongs to the sent message, never a streaming
/// answer. Skip it on redraw if the question and attachment are unchanged.
private struct TableLookupNotice: View, Equatable {
    let file: ChatAttachment
    let question: String

    var body: some View {
        let checks = file.identifierChecks(in: question)
        ForEach(checks, id: \.code) { check in
            Label {
                Text(verbatim: check.summary)
            } icon: {
                Image(systemName: "tablecells")
            }
            .font(MFFont.caption)
            .foregroundStyle(MFColor.secondary)
            .multilineTextAlignment(.trailing)
            .frame(maxWidth: ChatMetrics.bubbleWidth, alignment: .trailing)
            .accessibilityElement(children: .combine)
            .help("Mference compared the full first-column codes in this file on your Mac.")
        }

        if checks.isEmpty {
            let rows = file.identifierRows(in: question)
            if !rows.isEmpty {
                DisclosureGroup {
                    TableMatchValues(rows: rows)
                } label: {
                    Label(rows.count == 1 ? "1 matching row in this file" : "\(rows.count) matching rows in this file",
                          systemImage: "tablecells")
                        .font(MFFont.calloutEmphasis)
                        .foregroundStyle(MFColor.accent)
                }
                .frame(maxWidth: ChatMetrics.bubbleWidth, alignment: .trailing)
                .help("Read the exact cells from the attached file. The header counts as row 1.")
            }
        }
    }
}

/// Show original fields separately from generated text. Values from a file
/// are always literal, including text that resembles a link or a command.
struct TableMatchValues: View {
    let rows: [ChatAttachment.IdentifierRow]

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            ForEach(rows, id: \.sheetRow) { row in
                VStack(alignment: .leading, spacing: MFSpacing.xs) {
                    HStack(alignment: .firstTextBaseline) {
                        Text(verbatim: row.code)
                            .font(MFFont.calloutEmphasis)
                        Spacer(minLength: MFSpacing.s)
                        Text("Row \(row.sheetRow)")
                            .font(MFFont.caption)
                            .foregroundStyle(MFColor.secondary)
                    }
                    Grid(alignment: .topLeading, horizontalSpacing: MFSpacing.m, verticalSpacing: MFSpacing.xs) {
                        ForEach(row.headers.indices, id: \.self) { index in
                            if index != row.keyColumn {
                                GridRow(alignment: .top) {
                                    Text(verbatim: row.headers[index])
                                        .foregroundStyle(MFColor.secondary)
                                    if row.cells[index].isEmpty {
                                        Text("Blank cell")
                                            .italic()
                                            .foregroundStyle(MFColor.secondary)
                                    } else {
                                        Text(verbatim: row.cells[index])
                                    }
                                }
                                .accessibilityElement(children: .combine)
                            }
                        }
                    }
                    .font(MFFont.callout)
                }
                .fixedSize(horizontal: false, vertical: true)
                .padding(MFSpacing.m)
                .background(MFColor.fill, in: RoundedRectangle(cornerRadius: MFRadius.s))
            }
        }
        .foregroundStyle(MFColor.ink)
        .textSelection(.enabled)
        .padding(.top, MFSpacing.s)
    }
}

struct MessageView: View {
    let message: ChatMessageItem
    let isLastAnswer: Bool
    let stepsExpanded: Bool
    /// The answer's tool steps with their output (long-chat rows); nil
    /// lists the steps in the disclosure as before.
    var toolGroup: ToolStepGroup? = nil
    let onRegenerate: (() -> Void)?
    /// "Answer from what it read", on a last answer stopped before any text.
    var onAnswerFromGathered: (() -> Void)? = nil
    /// Set only on a cut-off answer that the cutoff retry action can replace.
    var onAnswerNow: (() -> Void)? = nil
    /// The chat's active model, which will perform the cutoff retry.
    var retryModel: AppModel? = nil
    var memoryChat: ChatViewModel? = nil
    @State private var hovering = false

    var body: some View {
        switch message.role {
        case .user: userBubble
        case .assistant: answer
        }
    }

    private var userBubble: some View {
        VStack(alignment: .trailing, spacing: MFSpacing.xs + MFSpacing.xxs) {
            if !message.attachments.isEmpty {
                HStack(spacing: MFSpacing.xs + MFSpacing.xxs) {
                    Spacer(minLength: MFSpacing.xxl)
                    ForEach(message.attachments) { SentAttachmentChip(attachment: $0) }
                }
            }
            if !message.content.isEmpty { userText }
            if message.attachments.count == 1 {
                TableLookupNotice(file: message.attachments[0], question: message.content).equatable()
            }
        }
    }

    private var userText: some View {
        HStack {
            Spacer(minLength: MFSpacing.xxl)
            Text(message.content)
                .font(MFFont.body)
                .lineSpacing(MFLineSpacing.relaxed)
                .foregroundStyle(MFColor.ink)
                .textSelection(.enabled)
                .padding(.horizontal, MFSpacing.m + MFSpacing.xxs)
                .padding(.vertical, MFSpacing.s + MFSpacing.xxs)
                .background(MFColor.fill, in: UnevenRoundedRectangle(
                    topLeadingRadius: MFRadius.l + MFSpacing.xxs, bottomLeadingRadius: MFRadius.l + MFSpacing.xxs,
                    bottomTrailingRadius: MFRadius.xs - 1, topTrailingRadius: MFRadius.l + MFSpacing.xxs))
                .frame(maxWidth: ChatMetrics.bubbleWidth, alignment: .trailing)
                .accessibilityLabel("You: \(message.content)")
            if let memoryChat, let id = memoryChat.selectedID,
               RememberMessageButton.canOffer(message, isPrivate: memoryChat.isPrivate) {
                RememberMessageButton(chat: memoryChat, chatID: id, message: message)
            }
        }
    }

    @ViewBuilder
    private var answer: some View {
        if message.isStoppedBeforeAnswering {
            VStack(alignment: .leading, spacing: MFSpacing.m) {
                if let toolGroup, toolGroup.holdsSend { ToolStepGroupView(group: toolGroup, isExpanded: true) }
                StoppedBeforeAnsweringCard(steps: message.steps, onAnswer: onAnswerFromGathered,
                                           onRetry: isLastAnswer ? onRegenerate : nil)
            }
        } else {
            writtenAnswer
        }
    }

    private var writtenAnswer: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            if let toolGroup {
                ToolStepGroupView(group: toolGroup, isExpanded: stepsExpanded ? true : nil)
                // The reasoning keeps its own disclosure.
                if let reasoning = message.reasoning, !reasoning.isEmpty,
                   let title = ChatStepsSummary.title(steps: [], hasReasoning: true) {
                    StepsDisclosure(title: title, steps: [], reasoning: reasoning, isExpanded: stepsExpanded)
                }
            } else if let title = message.disclosureTitle {
                StepsDisclosure(title: title, steps: message.steps, reasoning: message.reasoning,
                                isExpanded: stepsExpanded)
            }
            if let notice = message.webNotice {
                WebNoticeLine(text: notice)
            }
            if !message.content.isEmpty {
                MarkdownView(text: message.content, citations: message.citations)
            }
            if message.endedWithoutAnswer {
                ThinkingCutoffNotice(
                    reachedLimit: message.finish == .length,
                    thought: !(message.reasoning ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    model: retryModel ?? memoryChat?.model ?? message.model,
                    answerNow: onAnswerNow)
            }
            if !message.citations.isEmpty, !message.isStreaming {
                SourcesSection(citations: message.citations, steps: message.steps)
            }
            footer
        }
        .onHover { hovering = $0 }
        .accessibilityElement(children: .contain)
        // Copy for VoiceOver on every answer, hovered or not.
        .accessibilityAction(named: "Copy") { copyAnswer() }
    }

    private func copyAnswer() {
        guard !message.content.isEmpty else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(message.content, forType: .string)
    }

    @ViewBuilder
    private var footer: some View {
        HStack(spacing: MFSpacing.s) {
            if message.isStreaming {
                ProgressView().controlSize(.small)
                    .accessibilityLabel("Writing")
            } else {
                if let note = finishNote {
                    Text(note)
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.preview)
                }
                HStack(spacing: MFSpacing.xxs) {
                    if !message.content.isEmpty {
                        AnswerActionButton(title: "Copy", systemImage: "doc.on.doc", confirms: true,
                                           action: copyAnswer)
                    }
                    if isLastAnswer, let onRegenerate {
                        AnswerActionButton(title: "Regenerate", systemImage: "arrow.clockwise", action: onRegenerate)
                            .keyboardShortcut("r", modifiers: .command)
                    }
                }
                .opacity(showsActions ? 1 : 0)
                // Hidden icons are no tab stops; the answer's Copy action
                // still reaches VoiceOver.
                .accessibilityHidden(!showsActions)
            }
            if let model = message.model {
                Text("\(model.shortName) · on this Mac")
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .padding(.leading, MFSpacing.xxs)
            }
        }
    }

    private var showsActions: Bool {
        AnswerActionsRow.showsActions(isLastAnswer: isLastAnswer, hovering: hovering)
    }

    private var finishNote: String? {
        switch message.finish {
        case .cancelled: "Stopped"
        case .length: message.endedWithoutAnswer ? nil : "Cut off at the length limit"
        case .failed: "Did not finish"
        default: nil
        }
    }
}

/// In place of an answer that ended with no text (the model reached the
/// length limit while thinking, or ended its turn after thinking): what
/// happened, and a retry action on the last answer ("Answer now" is the web
/// answer's, owner decision). Muse always reasons and retries with low
/// reasoning, so its action promises less thinking rather than none.
struct ThinkingCutoffNotice: View {
    static let actionTitle = "Answer without thinking"
    static let actionHint = "Writes the answer from the thinking so far, without thinking further"
    static let museActionTitle = "Answer with less thinking"
    static let museActionHint = "Writes the answer from the thinking so far, with less thinking"

    let reachedLimit: Bool
    /// The model wrote reasoning before it stopped.
    let thought: Bool
    /// The active model that will perform the retry; nil uses the default copy.
    var model: AppModel? = nil
    let answerNow: (() -> Void)?

    static func title(for model: AppModel?) -> String {
        model == .museGlimmer30B ? museActionTitle : actionTitle
    }

    static func hint(for model: AppModel?) -> String {
        model == .museGlimmer30B ? museActionHint : actionHint
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MFSpacing.s) {
            Image(systemName: "text.badge.xmark")
                .foregroundStyle(MFColor.preview)
                .accessibilityHidden(true)
            Text(Self.text(reachedLimit: reachedLimit, thought: thought))
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let answerNow {
                let title = Self.title(for: model)
                let hint = Self.hint(for: model)
                Button(title, action: answerNow)
                    .buttonStyle(.plain)
                    .font(MFFont.calloutEmphasis)
                    .foregroundStyle(MFColor.accent)
                    .help(hint)
                    .accessibilityHint(hint)
            }
        }
        .accessibilityElement(children: .contain)
    }

    static func text(reachedLimit: Bool, thought: Bool) -> String {
        switch (reachedLimit, thought) {
        case (true, true): "Ran out of room while thinking, before writing an answer."
        case (true, false): "Reached the length limit before writing an answer."
        case (false, true): "Finished thinking without writing an answer."
        case (false, false): "Ended without writing an answer."
        }
    }
}

/// The app's own line in an answer whose searches were all refused: shown
/// whatever the model wrote.
struct WebNoticeLine: View {
    let text: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MFSpacing.s) {
            Image(systemName: "exclamationmark.triangle")
                .font(MFFont.caption.weight(.semibold))
                .foregroundStyle(MFColor.preview)
                .accessibilityHidden(true)
            Text(text)
                .font(MFFont.caption)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
    }
}
