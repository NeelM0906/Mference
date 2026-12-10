import Foundation
import Observation

/// One message as the chat shows it. Tool messages and the assistant turns
/// that only called tools are history for the model, not rows on screen;
/// their steps and sources appear on the answer that follows them.
public struct ChatMessageItem: Sendable, Hashable, Identifiable {
    public enum Role: Sendable, Hashable { case user, assistant }

    public var id: UUID
    public var role: Role
    public var content: String
    public var reasoning: String?
    public var steps: [ChatStep]
    public var citations: [ChatCitation]
    public var model: AppModel?
    public var finish: ChatFinish?
    public var isStreaming: Bool
    /// Files sent with a user message.
    public var attachments: [ChatAttachment]

    public init(id: UUID = UUID(), role: Role, content: String, reasoning: String? = nil,
                steps: [ChatStep] = [], citations: [ChatCitation] = [], model: AppModel? = nil,
                finish: ChatFinish? = nil, isStreaming: Bool = false, attachments: [ChatAttachment] = []) {
        self.id = id
        self.attachments = attachments
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.steps = steps
        self.citations = citations
        self.model = model
        self.finish = finish
        self.isStreaming = isStreaming
    }

    /// The header of the steps disclosure, if there is anything to disclose.
    public var stepsTitle: String? {
        // Whitespace alone (an empty think block) is no reasoning to show.
        ChatStepsSummary.title(steps: steps,
                               hasReasoning: !(reasoning ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    /// Every search was refused and nothing was found: the answer says the
    /// web was not checked, whatever the model wrote.
    public var webNotice: String? {
        role == .assistant ? ChatStepsSummary.webUnavailableNotice(steps: steps) : nil
    }

    /// The chip over an answer: "Thinking…" while reasoning streams ahead of
    /// the answer, then `stepsTitle`. Nil when there is nothing to disclose,
    /// so a model that answers without reasoning (Maple) shows no
    /// chip while it reads the prompt, only the progress indicator.
    public var disclosureTitle: String? {
        guard let title = stepsTitle else { return nil }
        return isStreaming && content.isEmpty && steps.isEmpty ? "Thinking…" : title
    }

    /// The person stopped the answer after it started searching or reading,
    /// before any text: the chat says so and offers to answer from what it
    /// gathered (board 2) instead of showing a bare list of sources. Any
    /// step counts: an answer stopped during its first tool call, before
    /// that call reported a step, keeps only its time.
    public var isStoppedBeforeAnswering: Bool {
        role == .assistant && finish == .cancelled
            && content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !steps.isEmpty
    }

    /// The answer ended with no text: the model reached the length cap
    /// while thinking (`length`) or ended its turn after thinking (`stop`).
    /// The chat says so and offers "Answer now" instead of showing an
    /// empty answer.
    public var endedWithoutAnswer: Bool {
        role == .assistant && !isStreaming && (finish == .length || finish == .stop)
            && content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Display rows for stored messages, in order.
    public static func items(from messages: [StoredMessage]) -> [ChatMessageItem] {
        messages.compactMap { message in
            switch message.role {
            case .user:
                return ChatMessageItem(id: message.id, role: .user, content: message.content,
                                       attachments: message.attachments)
            case .assistant where message.toolCalls.isEmpty || message.finish == .cancelled
                || message.finish == .failed:
                return ChatMessageItem(id: message.id, role: .assistant, content: message.content,
                                       reasoning: message.reasoning, steps: message.steps,
                                       citations: message.citations, model: message.model,
                                       finish: message.finish)
            default:
                return nil
            }
        }
    }
}

/// A file in the composer, before it is sent: being read, ready, or not
/// readable (its chip says why).
public struct PendingAttachment: Sendable, Hashable, Identifiable {
    public enum State: Sendable, Hashable {
        case reading
        case ready(ChatAttachment)
        case failed(String)
    }

    public var id: UUID
    public var filename: String
    public var kind: ChatAttachment.Kind
    public var state: State

    public init(id: UUID = UUID(), filename: String, kind: ChatAttachment.Kind, state: State = .reading) {
        self.id = id
        self.filename = filename
        self.kind = kind
        self.state = state
    }

    public var attachment: ChatAttachment? {
        if case .ready(let attachment) = state { return attachment }
        return nil
    }

    public var isReading: Bool { state == .reading }
}

/// The chat screen's state and actions (spec 4.3). Streams through
/// `EngineServicing`, batching token updates so SwiftUI re-renders about
/// every `flushInterval` rather than per token (spec 4.3.2).
@MainActor
@Observable
public final class ChatViewModel {
    // MARK: Dependencies

    @ObservationIgnored public let service: any EngineServicing
    @ObservationIgnored public let store: ConversationStore
    @ObservationIgnored private let tools: (any ChatToolboxProvider)?
    /// Find's Files tool (per chat, like Web); nil when Find is not wired.
    @ObservationIgnored private let files: (any ChatFilesProviding)?
    /// The model a new chat starts with (Settings' default model), read each
    /// time a chat is started so a change applies to the next one.
    @ObservationIgnored private let defaultModel: @MainActor () -> AppModel
    /// The model picked last and the Files setting, which new chats start
    /// with (issue #6); nil keeps every new chat on `defaultModel`, Files off.
    @ObservationIgnored private let newChatDefaults: (any NewChatDefaults)?
    /// Load times measured on this Mac, for the loading card's estimate.
    @ObservationIgnored let loadTimes: (any ModelLoadTimes)?
    /// Reads attached files into text on this Mac.
    @ObservationIgnored private let attachmentReader: ChatAttachmentReader
    /// Where pictures pasted as data are kept until they are read.
    @ObservationIgnored private var pastedDirectory: URL?
    /// Files this model wrote for pasted pictures, deleted once read.
    @ObservationIgnored private var pastedFiles: Set<URL> = []
    /// Offers Quick's or Deep's image understanding on the first picture;
    /// nil where it cannot be downloaded (tests, previews).
    @ObservationIgnored private let imageUnderstanding: (any ImageUnderstandingOffering)?
    /// How often streamed text reaches the view.
    @ObservationIgnored public var flushInterval: Duration = .milliseconds(30)
    /// A backstop far above any real task, not a limit on how much the model
    /// may look up: tool use ends when the model answers, on Answer now or
    /// Stop, or when the session stops making progress (`ToolRoundGuard`).
    /// Past it the model answers from what it gathered.
    @ObservationIgnored public var maxToolRounds = 40
    /// Times a round that failed because the model called a tool the request
    /// did not list (the engine cannot read such a call) is asked again with
    /// every tool listed, so the call can be answered "Not run".
    static let maxUndeclaredCallRetries = 2

    /// The engine's failure for a call to a tool the request did not list
    /// (`ToolCallParserError.unknownTool`, as `EngineService` passes it on).
    static func isUndeclaredToolCall(_ message: String) -> Bool {
        message.hasPrefix("unknownTool(")
    }
    /// Told to the model, at the end of the request's last turn (never stored,
    /// and not in the system turn, which stays the same every round so the
    /// engine reuses its prompt prefix), once its tools are withdrawn
    /// (Answer now, a runaway session, a full context, the backstop).
    public static let toolsWithdrawnNote = "Tools are no longer available for this answer. Write the answer now "
        + "from what the tool results above say; where they do not cover something, say so."
    /// Told to the model instead when a tool's own result withdrew the last
    /// tools (web search unavailable): that result says how to answer.
    /// It repeats that result, since later calls in the same round end with
    /// "Not run" results of their own.
    public static func toolsEndedNote(after result: String) -> String {
        "Tools are no longer available for this answer. Write the answer now as this tool result said: \u{201C}"
            + result + "\u{201D}"
    }
    /// Told to the model instead when no tool ran before they were withdrawn
    /// (Answer now while it was still deciding what to look up).
    public static let noToolResultsNote = "Tools are no longer available for this answer, and none was used. "
        + "Answer from what you know, and say what you could not check."
    /// Added after the note above when the person pressed Answer now (or
    /// Answer from what it read): they want the answer quickly, so it is
    /// short, and thinking is turned off where the model allows it (Quick's
    /// template already answers without it; Inkling still thinks a little).
    public static let shortAnswerNote = "The person asked for the answer now, so keep it short: the answer in "
        + "one sentence, then only the key points; keep every item of a list the question asks for that the "
        + "tool results give."
    /// Told to the model at the end of every request that follows tool
    /// results (never stored, like the notes above). A model that answers
    /// without a thinking channel (Quick's template default) otherwise writes
    /// its working notes into the answer after a long tool run: checks it
    /// means to make, self-corrections, more searches it plans.
    public static let answerOnlyNote = "Anything you write outside a tool call is the final answer the person "
        + "reads: write only the answer, with no working notes, self-corrections or plans to check or look up "
        + "more. Where the results leave something unconfirmed, say so briefly in the answer."
    /// The tool result for a call that was not run because the person asked
    /// for the answer now, or tool use had ended.
    public static let notRunNote = "Not run: the answer is being written now from the results above."
    /// Told to the model, once per answer, when it cited source numbers with
    /// web search offered and nothing searched (it answered from memory as
    /// if from pages); that answer is dropped and it writes again.
    public static let searchBeforeCitingNote = "You wrote source numbers, but nothing has been searched for this "
        + "answer, so they point to nothing. If the question needs current or specific facts, call web_search "
        + "first; otherwise answer without source numbers."
    /// The tool result for a call to a tool withdrawn earlier in the answer.
    public static let toolNoLongerAvailableNote = "Not run: this tool is no longer available for this answer; "
        + "do not call it again."
    @ObservationIgnored public var now: @MainActor () -> Date = { .now }

    // MARK: State

    public private(set) var groups = ConversationGroups(rows: [])
    public private(set) var selectedID: UUID?
    public private(set) var messages: [ChatMessageItem] = []
    /// The answer being written (in whichever chat started it).
    public private(set) var streaming: ChatMessageItem?
    /// The chat the answer is being written in.
    public private(set) var generatingConversationID: UUID?
    /// The answer being written, if it belongs to the chat on screen.
    public var visibleStreaming: ChatMessageItem? {
        guard let selectedID, selectedID == generatingConversationID else { return nil }
        return streaming
    }
    /// The step list, elapsed time and Answer now of an answer that may use
    /// tools (Web or Files on); nil otherwise and when idle.
    public private(set) var answerProgress: AnswerProgress?
    /// `answerProgress`, if that answer belongs to the chat on screen.
    public var visibleAnswerProgress: AnswerProgress? {
        visibleStreaming == nil ? nil : answerProgress
    }
    public var draft = ""
    /// Files in the composer, waiting to be sent with the next message.
    public private(set) var pendingAttachments: [PendingAttachment] = []
    public private(set) var isGenerating = false
    public var errorMessage: String? {
        didSet { if errorMessage == nil { canRetryAfterError = false } }
    }
    /// The error came from writing an answer, so "Try again" regenerates it.
    public private(set) var canRetryAfterError = false
    public private(set) var modelOptions: [ModelOption] = AppModel.engineModels.map {
        ModelOption(model: $0, availability: .notInstalled(reason: "Looking for models…"))
    }
    public private(set) var engineStatus = EngineServiceStatus.empty
    /// The last answer in this chat left out its oldest messages to fit the
    /// model's context (Apple's model); the chat shows a notice.
    public private(set) var historyTrimmed = false
    public private(set) var rememberedCount = 0
    /// The model for the selected chat (or the next new one).
    public private(set) var model: AppModel = .quick
    public private(set) var webEnabled = false
    /// The chat answers from the person's files with Find (`search_files`).
    public private(set) var filesEnabled = false
    public private(set) var isPrivate = false
    /// Why this new chat is not on the model picked last (it is no longer
    /// installed); shown above the composer until a model is picked.
    public private(set) var modelNote: String?
    /// The model the engine is loading, whichever chat asked (issue #9);
    /// `visibleLoad` is the one this chat shows.
    public internal(set) var loadProgress: ModelLoadProgress?
    public private(set) var title = Conversation.defaultTitle
    /// The person turned web on for the first time: ask before enabling (L7).
    public private(set) var webConsentRequested = false
    /// A picture was attached on a model that could see it with its image
    /// understanding, which is not installed: offer the download (once).
    public private(set) var imageUnderstandingOffer: ImageUnderstandingOffer?
    /// How many times streamed text was pushed to the view (tests check the
    /// batching with it).
    @ObservationIgnored public private(set) var flushCount = 0

    // MARK: Private

    @ObservationIgnored private var generationTask: Task<Void, Never>?
    @ObservationIgnored private var statusTask: Task<Void, Never>?
    @ObservationIgnored private var flushTask: Task<Void, Never>?
    @ObservationIgnored private var pendingContent = ""
    @ObservationIgnored private var pendingReasoning = ""
    /// What the current round streamed (kept if the answer is stopped).
    @ObservationIgnored private var roundContent = ""
    @ObservationIgnored private var roundReasoning = ""
    /// "Answer now" was pressed (or the answer started without tools).
    @ObservationIgnored private var answerNowRequested = false
    /// Tools withdrawn in this answer (`ToolOutcome.withdrawnTools`), and
    /// whether that left none.
    @ObservationIgnored private var withdrawnToolNames: Set<String> = []
    @ObservationIgnored private var toolUseEnded = false
    /// The result of the call that withdrew the last tools.
    @ObservationIgnored private var toolUseEndedBy = ""
    /// The session stopped making progress (`ToolRoundGuard`), or the
    /// model's context is full of results: the model answers now.
    @ObservationIgnored private var toolSessionEnded = false
    /// Chats whose last answer was saved after its tool use ended: Answer
    /// now on it keeps the tools withdrawn.
    @ObservationIgnored private var toolsEndedForLastAnswer: Set<UUID> = []
    /// The answer was sent back once to search before citing.
    @ObservationIgnored private var askedToSearch = false
    /// Cuts short the tool call in progress (it returns what it has).
    @ObservationIgnored private var cancelToolWork: (() -> Void)?
    /// Cuts short a round in which the model may still call tools.
    @ObservationIgnored private var cancelToolRound: (() -> Void)?

    public init(service: any EngineServicing, store: ConversationStore,
                tools: (any ChatToolboxProvider)? = nil,
                files: (any ChatFilesProviding)? = nil,
                defaultModel: @escaping @MainActor () -> AppModel = { .quick },
                newChatDefaults: (any NewChatDefaults)? = nil,
                loadTimes: (any ModelLoadTimes)? = nil,
                attachmentReader: ChatAttachmentReader = ChatAttachmentReader(),
                imageUnderstanding: (any ImageUnderstandingOffering)? = nil) {
        self.service = service
        self.attachmentReader = attachmentReader
        self.imageUnderstanding = imageUnderstanding
        self.store = store
        self.tools = tools
        self.files = files
        self.defaultModel = defaultModel
        self.newChatDefaults = newChatDefaults
        self.loadTimes = loadTimes
        // The list of models is not read yet: start on the model picked last
        // and check it once the list arrives (`applyOptions`).
        model = newChatDefaults?.lastChatModel ?? defaultModel()
        filesEnabled = newChatFilesEnabled
    }

    /// Loads the sidebar and follows engine status. Call once when the
    /// screen appears.
    public func start() {
        reloadConversations()
        rememberedCount = store.rememberedCount()
        guard statusTask == nil else { return }
        if !hasLoadedOptions { isReadingFirstModelList = true }
        let updates = service.statusUpdates()
        statusTask = Task { [weak self] in
            for await status in updates {
                guard let self else { return }
                self.engineStatus = status
                self.applyOptions(await self.service.models())
                self.observeLoad(status)
            }
        }
        Task { [weak self] in
            guard let self else { return }
            self.applyOptions(await self.service.models())
        }
        // Find may have opened since this model was built; later changes
        // are followed from here on.
        if selectedID == nil { filesEnabled = newChatFilesEnabled }
        followFilesAvailability()
    }

    /// Stops following status; the generation, if any, is stopped too.
    public func stopObserving() {
        statusTask?.cancel()
        statusTask = nil
        stop()
    }

    // MARK: Conversations

    public var selectedConversation: Conversation? {
        selectedID.flatMap { try? store.conversation(id: $0) }
    }

    public func reloadConversations() {
        let rows = ((try? store.conversations()) ?? []).map {
            ConversationGroups.Row(id: $0.id, title: $0.title, updatedAt: $0.updatedAt, isPrivate: $0.isPrivate)
        }
        groups = ConversationGroups(rows: rows, now: now())
    }

    /// Starts an empty chat; it is stored when its first message is sent.
    /// It keeps the model picked last and the Files setting (issue #6); a
    /// model no longer installed falls back to the default, with a note. Web
    /// search starts off: each chat opts in on its own (L7), so one chat's
    /// opt-in never carries into another, private or not.
    public func newChat(isPrivate: Bool = false) {
        selectedID = nil
        messages = []
        errorMessage = nil
        historyTrimmed = false
        modelNote = nil
        let preferred = newChatDefaults?.lastChatModel ?? defaultModel()
        if !hasLoadedOptions || isUsable(preferred) {
            model = preferred
        } else {
            fallBackForNewChat(from: preferred)
        }
        webEnabled = false
        filesEnabled = newChatFilesEnabled
        self.isPrivate = isPrivate
        title = Conversation.defaultTitle
        pendingAttachments = []
    }

    public func select(_ id: UUID) {
        guard let conversation = try? store.conversation(id: id) else { return }
        let previous = selectedID
        selectedID = id
        errorMessage = nil
        historyTrimmed = false
        modelNote = nil
        model = conversation.model
        fallBackIfModelHidden()
        webEnabled = conversation.webEnabled
        filesEnabled = files?.filesEnabled(for: id) ?? false
        isPrivate = conversation.isPrivate
        title = conversation.title
        if selectedID != previous { pendingAttachments = [] }
        messages = ChatMessageItem.items(from: conversation.orderedMessages)
        warmUp(model)
    }

    /// Deletes a chat. If its answer is being written, that answer is stopped
    /// and finishes saving first, so nothing writes to a deleted chat.
    public func delete(_ id: UUID) async {
        if generatingConversationID == id {
            stop()
            await waitUntilIdle()
        }
        guard let conversation = try? store.conversation(id: id) else { return }
        try? store.delete(conversation)
        if selectedID == id { newChat() }
        reloadConversations()
    }

    // MARK: Model and web

    public func option(for model: AppModel) -> ModelOption? {
        modelOptions.first { $0.model == model }
    }

    /// The chosen model sees pictures: Quick or Deep with image understanding.
    public var seesImages: Bool { option(for: model)?.seesImages ?? false }

    /// What the "+" menu says about pictures for the chosen model.
    public var imageCaption: String {
        seesImages ? "\(model.shortName) can see images" : "Images are read as text on this Mac"
    }

    /// The person chose Download in the offer: that is their approval.
    public func acceptImageUnderstandingOffer() {
        guard let offer = imageUnderstandingOffer else { return }
        imageUnderstandingOffer = nil
        imageUnderstanding?.download(offer.model)
    }

    public func declineImageUnderstandingOffer() {
        imageUnderstandingOffer = nil
    }

    /// Offers image understanding when a picture is attached on Quick or
    /// Deep without it, once ever; the Model Library offers it after that.
    private func offerImageUnderstandingIfNeeded() {
        guard let offering = imageUnderstanding, !offering.hasOffered, imageUnderstandingOffer == nil,
              model.supportsImageUnderstanding, !seesImages,
              let option = option(for: model) else { return }
        if case .notInstalled = option.availability { return }
        guard let size = offering.downloadBytes(for: model) else { return }
        offering.hasOffered = true
        imageUnderstandingOffer = ImageUnderstandingOffer(model: model, sizeBytes: size)
    }

    /// Moves the chat to `model` while its answer is being stopped ("Use
    /// Quick instead"): saved at once, so the answer that follows uses it.
    func selectModelWhileStopping(_ model: AppModel) {
        historyTrimmed = false
        self.model = model
        modelNote = nil
        newChatDefaults?.lastChatModel = model
        if let conversation = selectedConversation {
            try? store.update(conversation) { $0.model = model }
        }
    }

    public func selectModel(_ model: AppModel) {
        if case .notInstalled = option(for: model)?.availability { return }
        guard option(for: model) != nil || model.isEngineModel else { return }
        historyTrimmed = false
        self.model = model
        modelNote = nil
        newChatDefaults?.lastChatModel = model
        if let conversation = selectedConversation {
            try? store.update(conversation) { $0.model = model }
        }
        warmUp(model)
    }

    /// Why the Web toggle cannot turn on now (offline mode, or Apple's model,
    /// which answers without tools), if it cannot.
    public var webBlockedReason: String? {
        if model == .apple, tools != nil { return Self.appleWebReason }
        return tools?.webUnavailableReason
    }

    /// The Web chip's text while Apple's model is chosen.
    public static let appleWebReason = "Web needs Quick or Deep"

    /// Web is off because of the chosen model, not offline mode.
    public var webBlockedByModel: Bool { model == .apple && tools != nil }

    /// The model the trimmed-chat notice offers: Deep where it can run, else
    /// Quick; nil when neither can.
    public var longChatModel: AppModel? {
        [AppModel.deep, .quick].first { candidate in
            guard let availability = option(for: candidate)?.availability else { return false }
            if case .notInstalled = availability { return false }
            return true
        }
    }

    /// Re-reads the model list (the picker opening): Apple Intelligence may
    /// have been turned on since.
    public func refreshModels() {
        Task { [weak self] in
            guard let self else { return }
            self.applyOptions(await self.service.models())
        }
    }

    /// Takes the model list from the service. A chat on Apple's model whose
    /// row is now hidden (the Settings switch went off) moves to the default
    /// model.
    private func applyOptions(_ options: [ModelOption]) {
        modelOptions = options
        hasLoadedOptions = true
        if isReadingFirstModelList { isReadingFirstModelList = false }
        fallBackIfModelHidden()
        // A new chat started on the model picked last before the list was
        // read: if that model is gone, move to the default now, with a note.
        if selectedID == nil, !isGenerating, !isUsable(model) { fallBackForNewChat(from: model) }
    }

    /// Installed and listed (Apple's row only while it is offered).
    private func isUsable(_ model: AppModel) -> Bool {
        guard let availability = option(for: model)?.availability else { return false }
        if case .notInstalled = availability { return false }
        return true
    }

    /// Find opens after this screen is built (and may be turned off later):
    /// a new chat takes the saved Files choice again whenever Files becomes
    /// available or not. Stops with `stopObserving()`.
    private func followFilesAvailability() {
        guard let files else { return }
        withObservationTracking { _ = files.filesUnavailableReason } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.statusTask != nil else { return }
                if self.selectedID == nil { self.filesEnabled = self.newChatFilesEnabled }
                self.followFilesAvailability()
            }
        }
    }

    /// Files for a new chat: as last switched, while Find can serve it on
    /// the chat's model.
    private var newChatFilesEnabled: Bool {
        guard files != nil, newChatDefaults?.filesInNewChats == true else { return false }
        return filesBlockedReason == nil
    }

    /// Puts a new chat on the default model because `missing` is not
    /// installed; when the default is gone too, on Deep, then Quick, then
    /// any installed model (Quick when none is); says so when `missing` was
    /// the model picked last.
    private func fallBackForNewChat(from missing: AppModel) {
        let candidates = [defaultModel(), .deep, .quick] + AppModel.engineModels
        let fallback = candidates.first { $0 != missing && isUsable($0) } ?? .quick
        model = fallback
        filesEnabled = newChatFilesEnabled
        if missing != fallback, missing == newChatDefaults?.lastChatModel {
            var reason: String?
            if case .notInstalled(let why)? = option(for: missing)?.availability { reason = why }
            modelNote = Self.modelGoneNote(missing, fallback: fallback, reason: reason)
        }
    }

    @ObservationIgnored private var hasLoadedOptions = false
    /// `start()` asked for the model list and it has not arrived yet;
    /// observed, so Send turns on when it does.
    private var isReadingFirstModelList = false
    /// "Use Quick instead" waiting for the cancelled answer to end; Stop and
    /// `stopObserving()` drop it.
    @ObservationIgnored var quickRetryTask: Task<Void, Never>?

    private func fallBackIfModelHidden() {
        guard hasLoadedOptions, !model.isEngineModel, option(for: model) == nil else { return }
        historyTrimmed = false
        let preferred = defaultModel()
        model = preferred.isEngineModel ? preferred : .quick
        // Saved at once, even mid-answer: the running answer keeps the model
        // it started with, and the next send must not reach Apple's model.
        if let conversation = selectedConversation {
            let fallback = model
            try? store.update(conversation) { $0.model = fallback }
        }
    }

    public func setWebEnabled(_ enabled: Bool) {
        if enabled, webBlockedReason != nil { return }
        if enabled, tools?.needsWebConsent == true {
            webConsentRequested = true
            return
        }
        webEnabled = enabled
        if let conversation = selectedConversation {
            try? store.update(conversation) { $0.webEnabled = enabled }
        }
        tools?.webUsageChanged(enabled: enabled)
    }

    /// Whether the Files chip is shown at all (Find is wired).
    public var offersFiles: Bool { files != nil }

    /// Why the Files toggle cannot turn on now (Find off, or Apple's model).
    public var filesBlockedReason: String? {
        guard let files else { return nil }
        if model == .apple { return "Files needs Quick or Deep" }
        return files.filesUnavailableReason
    }

    public func setFilesEnabled(_ enabled: Bool) {
        if enabled, filesBlockedReason != nil { return }
        filesEnabled = enabled
        newChatDefaults?.filesInNewChats = enabled
        if let selectedID { files?.setFilesEnabled(enabled, for: selectedID) }
    }

    /// Starts a new chat about one file (Find's "Ask about this").
    public func startChat(about file: URL) {
        newChat()
        if filesBlockedReason == nil { filesEnabled = true }
        draft = "About “\(file.lastPathComponent)”: "
    }

    /// Starts a new chat with Files on and `question` ready to send (Find's
    /// "Ask in Chat").
    public func startChat(question: String) {
        newChat()
        if filesBlockedReason == nil { filesEnabled = true }
        draft = question
    }

    /// Continues questions answered elsewhere (Calendar's Ask about your
    /// week) as a new Private chat: `context` is stored first as hidden
    /// context (a system message the model reads and the chat does not
    /// show), then each question and answer, titled `title`, then opened
    /// with the box empty. Stored now because the person asked for it;
    /// Private keeps it out of Memory.
    /// Returns false, changing nothing, while a chat answer is running.
    @discardableResult
    public func continueChat(title: String, context: String, turns: [(question: String, answer: String)]) -> Bool {
        guard !isGenerating, !turns.isEmpty else { return false }
        newChat(isPrivate: true)
        do {
            let conversation = try store.createConversation(model: model, isPrivate: true, now: now())
            try store.append(to: conversation, role: .system, content: context, now: now())
            for turn in turns {
                try store.append(to: conversation, role: .user, content: turn.question, now: now())
                try store.append(to: conversation, role: .assistant, content: turn.answer, now: now())
            }
            try store.update(conversation) { $0.title = title }
            reloadConversations()
            select(conversation.id)
        } catch {
            errorMessage = "Mference could not start this chat. \(error.localizedDescription)"
        }
        return true
    }

    /// "Turn on" in the web consent prompt.
    public func confirmWebConsent() {
        webConsentRequested = false
        tools?.grantWebConsent()
        setWebEnabled(true)
    }

    /// "Not now" in the web consent prompt.
    public func declineWebConsent() {
        webConsentRequested = false
    }

    public func setPrivate(_ value: Bool) {
        isPrivate = value
        if let conversation = selectedConversation {
            try? store.update(conversation) { $0.isPrivate = value }
            reloadConversations()
        }
    }

    /// Makes the model resident when a chat opens with it (spec 4.3.1).
    private func warmUp(_ model: AppModel) {
        guard !isGenerating, option(for: model)?.availability == .ready else { return }
        let service = self.service
        Task { [weak self] in
            do { try await service.load(model) } catch {
                self?.errorMessage = Self.message(for: error)
            }
        }
    }

    // MARK: Sending

    /// Off from `start()` until the first model list is read: the model
    /// picked last may be gone, and a chat stored on it could not be answered.
    public var canSend: Bool {
        guard !isReadingFirstModelList, !isGenerating,
              !pendingAttachments.contains(where: \.isReading) else { return false }
        return !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || pendingAttachments.contains { $0.attachment != nil }
    }

    // MARK: Attachments

    /// Whether another file can be added to this message.
    public var canAttach: Bool { pendingAttachments.count < ChatAttachmentReader.maxAttachments }

    /// Adds files to the next message and reads them into text on this Mac.
    /// Files that cannot be attached show why on their chip.
    public func attach(_ urls: [URL]) {
        for url in urls {
            guard canAttach else { break }
            guard let kind = ChatAttachmentReader.kind(of: url) else {
                pendingAttachments.append(PendingAttachment(
                    filename: url.lastPathComponent, kind: .document,
                    state: .failed(ChatAttachmentReader.isAppleFormat(url) ? "Export it as PDF to attach it"
                                                                           : "This kind of file can’t be read")))
                continue
            }
            let pending = PendingAttachment(filename: url.lastPathComponent, kind: kind)
            pendingAttachments.append(pending)
            if kind == .image { offerImageUnderstandingIfNeeded() }
            let reader = attachmentReader
            // A picture pasted as data is only needed until it is read (the
            // attachment keeps its text and a scaled copy): delete it then,
            // read or not, removed or not. Other files are never touched.
            let pasted = pastedFiles.remove(url.standardizedFileURL) != nil
            Task { [weak self] in
                let result = await reader.read(url)
                if pasted { try? FileManager.default.removeItem(at: url) }
                guard let self, let index = self.pendingAttachments.firstIndex(where: { $0.id == pending.id })
                else { return }
                switch result {
                case .success(let attachment): self.pendingAttachments[index].state = .ready(attachment)
                case .failure(let error): self.pendingAttachments[index].state = .failed(error.message)
                }
            }
        }
    }

    /// ⌘V in the composer: files copied in Finder attach like dropped ones;
    /// a picture copied as data is kept in a private temporary folder first.
    public func paste(_ content: ChatPasteContent) {
        switch content {
        case .files(let urls):
            attach(urls)
        case .image(let data, let fileExtension):
            guard canAttach else { return }
            do {
                attach([try keepPasted(data, fileExtension: fileExtension)])
            } catch {
                errorMessage = "Mference could not keep the pasted picture. \(error.localizedDescription)"
            }
        }
    }

    private func keepPasted(_ data: Data, fileExtension: String) throws -> URL {
        let directory = pastedDirectory ?? URL.temporaryDirectory.appending(path: "mference-pasted-\(UUID().uuidString)",
                                                                            directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        pastedDirectory = directory
        let url = directory.appending(path: "Pasted image \(UUID().uuidString.prefix(8)).\(fileExtension)")
        try data.write(to: url, options: .atomic)
        pastedFiles.insert(url.standardizedFileURL)
        return url
    }

    public func removeAttachment(_ id: UUID) {
        pendingAttachments.removeAll { $0.id == id }
    }

    /// Waits until every pending file has been read (tests).
    public func waitForAttachments() async {
        while pendingAttachments.contains(where: \.isReading) {
            try? await Task.sleep(for: .milliseconds(5))
        }
    }

    public func send() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachments = pendingAttachments.compactMap(\.attachment)
        guard canSend, !text.isEmpty || !attachments.isEmpty else { return }
        errorMessage = nil
        do {
            let conversation = try selectedConversation
                ?? store.createConversation(model: model, webEnabled: webEnabled, isPrivate: isPrivate, now: now())
            if selectedID != conversation.id {
                selectedID = conversation.id
            }
            if filesEnabled { files?.setFilesEnabled(true, for: conversation.id) }
            // The model a message is sent with is the one picked last.
            newChatDefaults?.lastChatModel = conversation.model
            let message = try store.append(to: conversation, role: .user, content: text, now: now()) {
                $0.attachments = attachments
            }
            draft = ""
            pendingAttachments = []
            title = conversation.title
            messages.append(ChatMessageItem(id: message.id, role: .user, content: text, attachments: attachments))
            reloadConversations()
            answer(in: conversation)
        } catch {
            errorMessage = "Mference could not save this message. \(error.localizedDescription)"
        }
    }

    /// Writes the last answer again.
    public func regenerate() {
        guard !isGenerating, let conversation = selectedConversation else { return }
        let ordered = conversation.orderedMessages
        guard let lastUser = ordered.last(where: { $0.role == .user }) else { return }
        errorMessage = nil
        do {
            try store.deleteMessages(in: conversation, from: lastUser.index + 1)
        } catch {
            errorMessage = "Mference could not change this chat. \(error.localizedDescription)"
            return
        }
        messages = ChatMessageItem.items(from: conversation.orderedMessages)
        answer(in: conversation)
    }

    /// The last answer ended without text ("Answer now").
    public var canAnswerNow: Bool {
        !isGenerating && messages.last?.endedWithoutAnswer == true
    }

    /// Answers the last question again with thinking off, from the thinking
    /// the cut-off answer got through; that answer is replaced.
    public func answerNow() {
        guard canAnswerNow, let conversation = selectedConversation,
              let cut = conversation.orderedMessages.last, cut.role == .assistant,
              let finish = cut.finish, finish == .length || finish == .stop
        else { return }
        // Tool rounds this answer already used (assistant turns that called
        // tools since the question), so the round limit still holds.
        let question = conversation.orderedMessages.last(where: { $0.role == .user })?.index ?? -1
        let rounds = conversation.orderedMessages.filter {
            $0.index > question && $0.role == .assistant && !$0.toolCalls.isEmpty
        }.count
        let carried = CarriedThinking(thinking: cut.reasoning ?? "", finish: finish, round: rounds,
                                      steps: cut.steps, citations: cut.citations,
                                      toolsEnded: toolsEndedForLastAnswer.contains(conversation.id))
        errorMessage = nil
        do {
            try store.deleteMessages(in: conversation, from: cut.index)
        } catch {
            errorMessage = "Mference could not change this chat. \(error.localizedDescription)"
            return
        }
        messages = ChatMessageItem.items(from: conversation.orderedMessages)
        answer(in: conversation, carrying: carried)
    }

    /// Stops the answer being written; what was written so far is kept.
    public func stop() {
        generationTask?.cancel()
        quickRetryTask?.cancel()
        quickRetryTask = nil
    }

    /// "Answer now" while it works: stops searching and reading and has the
    /// model write the answer from what the tools returned so far. Only
    /// while tools are still offered and the answer text has not started.
    public func stopToolsAndAnswer() {
        guard isGenerating, answerProgress?.canAnswerNow == true else { return }
        answerNowRequested = true
        answerProgress?.canAnswerNow = false
        cancelToolWork?()
        cancelToolRound?()
    }

    /// The last answer was stopped after searching and before any text:
    /// "Answer from what it read" can write it from the results. Not when
    /// it was stopped before its first search or read reported anything
    /// (only its time is kept): there is nothing to answer from, so the
    /// card offers Retry alone.
    public var canAnswerFromGathered: Bool {
        guard !isGenerating, let last = messages.last, last.isStoppedBeforeAnswering else { return false }
        return last.steps.contains { $0.kind != .elapsed }
    }

    /// "Answer from what it read": replaces the stopped answer with one
    /// written, without tools, from the searches and pages it had gathered.
    public func answerFromGathered() {
        guard canAnswerFromGathered, let conversation = selectedConversation,
              let stopped = conversation.orderedMessages.last, stopped.role == .assistant,
              stopped.finish == .cancelled else { return }
        // Its time so far is kept: the new answer's time adds to it.
        let steps = stopped.steps
        let citations = stopped.citations
        errorMessage = nil
        do {
            try store.deleteMessages(in: conversation, from: stopped.index)
        } catch {
            errorMessage = "Mference could not change this chat. \(error.localizedDescription)"
            return
        }
        messages = ChatMessageItem.items(from: conversation.orderedMessages)
        answer(in: conversation, withoutTools: true, steps: steps, citations: citations)
    }

    /// Waits for the running answer, if any (tests, quit).
    public func waitUntilIdle() async {
        await generationTask?.value
    }

    // MARK: Generation

    /// What an "Answer now" request starts from: the cut-off answer's
    /// thinking, how it ended, the tool rounds used, and the steps and
    /// sources it showed.
    private struct CarriedThinking {
        var thinking: String
        var finish: ChatFinish
        var round: Int
        var steps: [ChatStep]
        var citations: [ChatCitation]
        /// Tool use had ended for this answer: Answer now writes without
        /// tools, as the answer would have.
        var toolsEnded = false
    }

    /// `withoutTools` writes the answer from the tool results already in the
    /// chat (Answer from what it read), carrying their `steps` and `citations`;
    /// `carried` starts from a cut-off answer's thinking ("Answer now").
    private func answer(in conversation: Conversation, withoutTools: Bool = false,
                        steps: [ChatStep] = [], citations: [ChatCitation] = [],
                        carrying carried: CarriedThinking? = nil) {
        let steps = carried?.steps ?? steps
        let citations = carried?.citations ?? citations
        let model = conversation.model
        // Apple's model answers without tools (web needs Quick or Deep).
        let toolbox = model.isEngineModel ? makeToolbox(for: conversation) : nil
        historyTrimmed = false
        isGenerating = true
        generatingConversationID = conversation.id
        streaming = ChatMessageItem(role: .assistant, content: "", reasoning: carried?.thinking,
                                    steps: steps, citations: citations, model: model, isStreaming: true)
        pendingContent = ""
        pendingReasoning = ""
        answerNowRequested = withoutTools
        toolUseEnded = false
        toolUseEndedBy = ""
        toolSessionEnded = carried?.toolsEnded ?? false
        askedToSearch = false
        withdrawnToolNames = []
        answerProgress = toolbox == nil ? nil : AnswerProgress(startedAt: now(), canAnswerNow: !withoutTools)
        generationTask = Task { [weak self] in
            await self?.runAnswer(conversation: conversation, model: model, toolbox: toolbox,
                                  steps: steps, citations: citations, carrying: carried)
        }
    }

    /// Web and Files tools for one answer, combined when both are on.
    private func makeToolbox(for conversation: Conversation) -> (any ChatToolbox)? {
        let web = tools?.makeToolbox(webEnabled: conversation.webEnabled)
        let filesOn = files != nil && (files?.filesEnabled(for: conversation.id) ?? false)
        let fileTools = filesOn && filesBlockedReason == nil ? files?.makeFilesToolbox() : nil
        switch (web, fileTools) {
        case (let web?, let fileTools?): return CombinedToolbox([web, fileTools])
        case (let web?, nil): return web
        case (nil, let fileTools?): return fileTools
        case (nil, nil): return nil
        }
    }

    private func runAnswer(conversation: Conversation, model: AppModel, toolbox: (any ChatToolbox)?,
                           steps carriedSteps: [ChatStep], citations carriedCitations: [ChatCitation],
                           carrying carried: CarriedThinking? = nil) async {
        var carried = carried
        var steps = carriedSteps
        var citations = carriedCitations
        var round = carried?.round ?? 0
        let startedAt = now()
        // How the thinking ended without an answer, while the answer request
        // is under way: stopped or failed before any text, the answer is
        // saved as it was (with "Answer now"), not as stopped or failed.
        var cutOff: ChatFinish?
        // Calls the model made that have no tool result yet; a stop answers
        // them with "Stopped." so the history stays well formed.
        var unanswered: [ToolCall] = []
        // Whether any tool call actually ran (not just "Not run").
        var ranTool = false
        // Ends a runaway session (no fixed round count).
        var progress = ToolRoundGuard(steps: steps, citations: citations)
        // The answer has a tool session: tools offered, or tool results it
        // writes from (Answer from what it read, with the web turned off
        // since). A stray tool call in a chat with neither stays an error.
        let toolSession = toolbox != nil || steps.contains { $0.kind != .elapsed }
        // Divides the characters of tool results a request holds, after a
        // request the model's context could not take.
        var resultShrink = 1
        // The next request lists every tool, so a call to one the request
        // would not offer can be read; and how often that was needed.
        var listEveryTool = false
        var undeclaredCallRetries = 0
        // The answer sent back to search first: kept if the second try is
        // stopped or fails before it writes anything or runs a tool.
        var firstTry: GenerationSummary?
        defer { finishGeneration(conversationID: conversation.id) }
        // Runs before the reset above: whether this answer ended with its
        // tool use over.
        defer {
            if toolSession, toolsWithdrawn(round: round) {
                toolsEndedForLastAnswer.insert(conversation.id)
            } else {
                toolsEndedForLastAnswer.remove(conversation.id)
            }
        }

        do {
            // What the person asked Mference to remember (Settings > Memory),
            // read once per answer.
            let memory = ChatMemoryPrompt.text(facts: store.rememberedFacts())
            while true {
                var turns = store.turns(for: conversation, seesImages: option(for: model)?.seesImages ?? false)
                // One system turn, first: the base prompt every model gets,
                // then the tools', the memory, and hidden context stored with
                // the chat (Calendar's week).
                let stored = turns.filter { $0.role == .system }.compactMap(\.content)
                turns.removeAll { $0.role == .system }
                let offerTools = toolbox != nil && !toolsWithdrawn(round: round)
                let hasResults = ranTool || steps.contains { $0.kind != .elapsed }
                // Without a toolbox, Answer from what it read still writes
                // from the tool results in the chat (Web or Offline mode may
                // have changed since the stop).
                var withdrawn: String? = (toolbox != nil && !offerTools)
                    || (toolbox == nil && (answerNowRequested || toolSessionEnded))
                    ? (toolUseEnded ? Self.toolsEndedNote(after: toolUseEndedBy)
                        : hasResults ? Self.toolsWithdrawnNote : Self.noToolResultsNote) : nil
                // Answer now: a short answer, with thinking off where the
                // model allows it.
                let quickly = withdrawn != nil && answerNowRequested
                if quickly, let note = withdrawn { withdrawn = note + " " + Self.shortAnswerNote }
                let system = [ChatSystemPrompt.text(model: model, now: now()),
                              toolbox?.systemPrompt(now: now()), memory].compactMap { $0 } + stored
                turns.insert(ChatTurn(role: .system, content: system.joined(separator: "\n\n")), at: 0)
                // Many rounds of results: the oldest are shortened to fit
                // (also without a toolbox: Answer from what it read with the
                // web turned off since).
                turns = ToolResultBudget.fit(turns, characters: ToolResultBudget.characters(
                    for: model, listed: option(for: model)?.contextLength ?? 0,
                    maximumCompletionTokens: GenerationOptions().maximumCompletionTokens), shrink: resultShrink)
                // Sent back to search: said on this request only.
                let searchNote = askedToSearch && offerTools && !ranTool ? Self.searchBeforeCitingNote : nil
                // After tool results: what it writes is the answer, not notes
                // (before a tools-withdrawn note, which stays last).
                let answerOnly = turns.last?.role == .tool ? Self.answerOnlyNote : nil
                let notes = [answerOnly, withdrawn ?? searchNote].compactMap { $0 }
                if !notes.isEmpty, let last = turns.indices.last {
                    turns[last].content = ([turns[last].content].compactMap { $0 } + notes).joined(separator: "\n\n")
                }
                // A call to a tool this request would not list fails in the
                // engine; after such a failure every tool is listed, and the
                // app answers the call "Not run".
                let listed = offerTools ? offered(toolbox) : []
                let options = GenerationOptions(thinking: quickly && model.supportsThinking ? false : nil,
                                                tools: listEveryTool ? toolbox?.definitions ?? listed : listed)
                listEveryTool = false
                updateProgress { $0.canAnswerNow = offerTools; $0.isWriting = false; $0.activity = nil }

                cutOff = nil
                var summary: GenerationSummary
                do {
                    if let carrying = carried {
                        // "Answer now" on a cut-off answer: straight to the
                        // answer, from the cut-off thinking (kept for a retry
                        // until that request goes through).
                        cutOff = carrying.finish
                        summary = try await answerAfterThinking(model: model, turns: turns, options: options,
                                                                thinking: carrying.thinking, mayCallTools: offerTools)
                        carried = nil
                    } else {
                        summary = try await generateRound(model: model, turns: turns, options: options,
                                                          mayCallTools: offerTools)
                        if ChatThinkingCutoff.endedWithoutAnswer(summary) {
                            cutOff = ChatFinish(summary.finish)
                            let thinkingTokens = summary.completionTokens
                            summary = try await answerAfterThinking(model: model, turns: turns, options: options,
                                                                    thinking: roundReasoning, mayCallTools: offerTools)
                            summary.completionTokens += thinkingTokens
                        }
                    }
                } catch is CancellationError where offerTools && answerNowRequested && !Task.isCancelled {
                    // Answer now while the model was deciding what to look
                    // up: drop that round and write the answer without tools.
                    discardRound()
                    continue
                } catch EngineServiceError.requestTooLarge
                            where hasResults && resultShrink < 16 && !Task.isCancelled {
                    // The results outgrew the model's context: shorten them
                    // further and answer from what was gathered.
                    resultShrink *= 2
                    toolSessionEnded = true
                    discardRound()
                    continue
                } catch EngineServiceError.generationFailed(let message)
                            where toolSession && Self.isUndeclaredToolCall(message)
                                && undeclaredCallRetries < Self.maxUndeclaredCallRetries && !Task.isCancelled {
                    // A call to a tool this request did not list (tool use
                    // had ended, or that tool was withdrawn): asked again
                    // with every tool listed, so the call can be read and
                    // answered "Not run"; a tool no toolbox has is asked
                    // again as it was.
                    undeclaredCallRetries += 1
                    listEveryTool = options.tools.count < (toolbox?.definitions.count ?? 0)
                    discardRound()
                    continue
                }
                // Still no text: it says it ran out of room if either request did.
                if cutOff == .length, ChatThinkingCutoff.endedWithoutAnswer(summary) { summary.finish = .length }

                // Calls after tool use ended (from a request that listed
                // every tool) are stored and answered "Not run".
                if let toolbox, offerTools || !options.tools.isEmpty,
                   summary.finish == .toolCalls, !summary.toolCalls.isEmpty {
                    // An answer request that called tools did act: a stop from
                    // here on is an ordinary stop, not a cut-off answer.
                    cutOff = nil
                    try store.append(to: conversation, role: .assistant, content: summary.content,
                                     reasoning: summary.reasoning, model: model, now: now()) {
                        $0.toolCalls = summary.toolCalls
                        $0.finishRawValue = ChatFinish.toolCalls.rawValue
                    }
                    // Stored with the calls: a stop from here on saves none of it again.
                    roundContent = ""
                    roundReasoning = ""
                    unanswered = summary.toolCalls
                    // The step card again (a preamble had switched it to the
                    // text), with Answer now while the tools run.
                    updateStreaming { $0.content = "" }
                    updateProgress {
                        $0.isWriting = false
                        $0.canAnswerNow = !answerNowRequested && !toolUseEnded
                    }
                    for call in summary.toolCalls {
                        try Task.checkCancellation()
                        // After Answer now or a runaway, the rest are not run.
                        let outcome: ToolOutcome
                        if withdrawnToolNames.contains(call.name) || toolUseEnded {
                            outcome = ToolOutcome(content: Self.toolNoLongerAvailableNote)
                        } else if toolsWithdrawn(round: round) {
                            outcome = ToolOutcome(content: Self.notRunNote)
                        } else {
                            progress.record(call)
                            outcome = await runTool(call, in: toolbox, after: steps)
                            progress.record(outcome)
                            ranTool = true
                            // Web search is unavailable, or keeps finding
                            // nothing: those tools go; with none left, the
                            // model answers now.
                            withdrawnToolNames.formUnion(outcome.withdrawnTools)
                            if offered(toolbox).isEmpty {
                                toolUseEnded = true
                                toolUseEndedBy = outcome.content
                            }
                        }
                        try store.append(to: conversation, role: .tool, content: outcome.content, now: now()) {
                            $0.toolCallID = call.id
                            $0.toolName = call.name
                        }
                        unanswered.removeFirst()
                        steps += outcome.steps
                        Self.merge(outcome.citations, into: &citations)
                        updateStreaming { $0.steps = steps; $0.citations = citations }
                    }
                    try Task.checkCancellation()
                    if offerTools {
                        progress.endRound()
                        if progress.shouldEndToolUse { toolSessionEnded = true }
                    }
                    round += 1
                    updateStreaming { $0.content = ""; $0.reasoning = nil }
                    continue
                }

                // Source numbers with web search offered and nothing searched:
                // once, the answer is dropped and the model searches first.
                if offerTools, !askedToSearch, !ranTool, citations.isEmpty,
                   offered(toolbox).contains(where: { $0.name == "web_search" }),
                   CitationMarkers.removingUnknown(summary.content, valid: []) != summary.content {
                    askedToSearch = true
                    firstTry = summary
                    discardRound()
                    continue
                }
                // A cut-off answer has no text to cite from yet: it keeps every
                // source, for the answer "Answer now" writes. Whitespace alone
                // is no answer text: stored empty.
                let noAnswer = ChatThinkingCutoff.endedWithoutAnswer(summary)
                // With tools in this answer, numbers with no source are removed.
                let written = toolbox == nil ? summary.content
                    : CitationMarkers.removingUnknown(summary.content, valid: Set(citations.map(\.number)))
                // Cut at the token cap: it ends on its last complete line.
                let content = noAnswer ? "" : summary.finish == .length ? CutAnswerEnding.trimmed(written) : written
                let sources = noAnswer ? citations : Self.shown(citations, in: content)
                let finalSteps = withElapsed(steps, since: startedAt)
                let saved = try store.append(to: conversation, role: .assistant, content: content,
                                             reasoning: summary.reasoning, model: model, now: now()) {
                    $0.steps = finalSteps
                    $0.citations = sources
                    $0.finishRawValue = ChatFinish(summary.finish).rawValue
                    $0.promptTokens = summary.promptTokens
                    $0.completionTokens = summary.completionTokens
                }
                appendFinished(saved, conversationID: conversation.id)
                if summary.historyTrimmed, selectedID == conversation.id { historyTrimmed = true }
                return
            }
        } catch {
            let cancelled = error is CancellationError || Task.isCancelled
            answerUnanswered(unanswered, in: conversation, with: cancelled ? "Stopped." : "Failed.")
            // The model kept calling tools the request did not list (after
            // tool use ended): the answer is left cut off with "Answer now"
            // (a line it wrote before the call is no answer; an answer sent
            // back to search first is kept), never an error. Other failures show.
            let failedAfterTools = if case EngineServiceError.generationFailed(let message) = error,
                                      toolSession, !cancelled, Self.isUndeclaredToolCall(message) { true } else { false }
            if failedAfterTools { toolSessionEnded = true }
            let first = firstTry.flatMap { (roundContent.isEmpty || failedAfterTools) && !ranTool ? $0 : nil }
            // A line written before a call that could not be read is no answer.
            let partial = failedAfterTools && first == nil ? ""
                : first.map { CitationMarkers.removingUnknown($0.content, valid: []) } ?? roundContent
            // An answer request the chat is too long for would fail again:
            // that answer is failed (the error says why), with no "Answer now".
            let tooLong = if case EngineServiceError.requestTooLarge = error { true } else { false }
            let keepsCutOff = !tooLong && partial.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            // Stopped after a tool ran in this answer, even one that reported
            // no step (stopped during its first call): the answer keeps its
            // time, so the chat shows it stopped instead of nothing.
            let stoppedInTool = cancelled && ranTool
            savePartial(conversation: conversation, model: model,
                        content: partial,
                        reasoning: first?.reasoning ?? roundReasoning,
                        steps: withElapsed(steps, since: startedAt, always: stoppedInTool), citations: citations,
                        finish: (keepsCutOff ? cutOff : nil) ?? (failedAfterTools ? .stop
                            : cancelled ? .cancelled : .failed))
            if !cancelled, !failedAfterTools, selectedID == conversation.id {
                errorMessage = Self.message(for: error)
                canRetryAfterError = true
            }
        }
    }

    /// The toolbox's tools still offered in this answer.
    private func offered(_ toolbox: (any ChatToolbox)?) -> [ToolDefinition] {
        (toolbox?.definitions ?? []).filter { !withdrawnToolNames.contains($0.name) }
    }

    /// Answer now, a runaway session (`ToolRoundGuard`), a full context or
    /// the backstop has ended tool use. There is no time limit: each tool
    /// call has its own (a page read, a search), and the person ends a long
    /// session with Answer now or Stop.
    private func toolsWithdrawn(round: Int) -> Bool {
        answerNowRequested || toolUseEnded || toolSessionEnded || round >= maxToolRounds
    }

    /// Steps plus how long the answer took, when it used tools (`always`:
    /// also when a tool was stopped before it reported a step).
    private func withElapsed(_ steps: [ChatStep], since startedAt: Date, always: Bool = false) -> [ChatStep] {
        guard always || steps.contains(where: { $0.kind != .elapsed }) else { return steps }
        let earlier = steps.last { $0.kind == .elapsed }?.seconds ?? 0
        let seconds = earlier + Int(max(0, now().timeIntervalSince(startedAt)).rounded())
        return steps.filter { $0.kind != .elapsed } + [.elapsed(seconds: seconds)]
    }

    /// Streams one round. A round that may call tools can be cut short by
    /// Answer now (it throws `CancellationError` with the answer still
    /// running). `thinking` is reasoning the round continues from (the
    /// answer request after a cut-off).
    private func generateRound(model: AppModel, turns: [ChatTurn], options: GenerationOptions,
                               mayCallTools: Bool, thinking: String = "") async throws -> GenerationSummary {
        roundContent = ""
        roundReasoning = thinking
        let stream = service.generate(model: model, turns: turns, options: options)
        let round = Task { [weak self] () async throws -> GenerationSummary? in
            var summary: GenerationSummary?
            for try await update in stream {
                guard let self else { break }
                switch update {
                case .prepared, .toolCall:
                    break
                case .content(let text):
                    self.roundContent += text
                    self.enqueue(content: text)
                    if self.answerProgress?.isWriting == false {
                        self.updateProgress { $0.isWriting = true; $0.canAnswerNow = false }
                    }
                case .reasoning(let text):
                    self.roundReasoning += text
                    self.enqueue(reasoning: text)
                case .completed(let done):
                    summary = done
                }
            }
            try Task.checkCancellation()
            return summary
        }
        if mayCallTools {
            cancelToolRound = { round.cancel() }
            if answerNowRequested { round.cancel() }
        }
        defer { cancelToolRound = nil }
        let summary = try await withTaskCancellationHandler {
            try await round.value
        } onCancel: {
            round.cancel()
        }
        try Task.checkCancellation()
        guard let summary else { throw ChatError.endedEarly }
        flushNow()
        return summary
    }

    /// Drops what a cut-short round streamed.
    private func discardRound() {
        flushTask?.cancel()
        flushTask = nil
        pendingContent = ""
        pendingReasoning = ""
        roundContent = ""
        roundReasoning = ""
        updateStreaming { $0.content = ""; $0.reasoning = nil }
    }

    /// Runs one tool call, showing its progress on the answer's step list.
    /// Answer now cancels only the call, which returns what it
    /// has; Stop cancels the whole answer.
    private func runTool(_ call: ToolCall, in toolbox: any ChatToolbox, after steps: [ChatStep]) async -> ToolOutcome {
        let (events, continuation) = AsyncStream<ToolProgress>.makeStream()
        let consumer = Task { [weak self] in
            var live = steps
            for await event in events {
                guard let self else { continue }
                switch event {
                case .started(let activity):
                    self.updateProgress { $0.activity = activity }
                case .finished(let step):
                    live.append(step)
                    self.updateStreaming { $0.steps = live }
                }
            }
        }
        let work = Task { await toolbox.run(call) { continuation.yield($0) } }
        cancelToolWork = { work.cancel() }
        if answerNowRequested { work.cancel() }
        let outcome = await withTaskCancellationHandler {
            await work.value
        } onCancel: {
            work.cancel()
        }
        cancelToolWork = nil
        continuation.finish()
        await consumer.value
        updateProgress { $0.activity = nil }
        return outcome
    }

    private func updateProgress(_ change: (inout AnswerProgress) -> Void) {
        guard var progress = answerProgress else { return }
        change(&progress)
        answerProgress = progress
    }

    /// The thinking ended before any answer text: ask once more with
    /// thinking off and the same tools, its end given as notes
    /// (`ChatThinkingCutoff`). The thinking stays on the answer. If this also
    /// ends without text, the answer shows "Answer now".
    private func answerAfterThinking(model: AppModel, turns: [ChatTurn], options: GenerationOptions,
                                     thinking: String, mayCallTools: Bool) async throws -> GenerationSummary {
        // Whitespace the first request wrote before the cap is no answer.
        roundContent = ""
        roundReasoning = thinking
        try Task.checkCancellation()
        flushNow()
        updateStreaming { $0.content = "" }
        var answer = try await generateRound(model: model,
                                             turns: ChatThinkingCutoff.answerTurns(turns, thinking: thinking),
                                             options: ChatThinkingCutoff.answerOptions(after: options),
                                             mayCallTools: mayCallTools, thinking: thinking)
        answer.reasoning = roundReasoning.isEmpty ? nil : roundReasoning
        return answer
    }

    private func answerUnanswered(_ calls: [ToolCall], in conversation: Conversation, with text: String) {
        for call in calls {
            _ = try? store.append(to: conversation, role: .tool, content: text, now: now()) {
                $0.toolCallID = call.id
                $0.toolName = call.name
            }
        }
    }

    private func savePartial(conversation: Conversation, model: AppModel, content: String, reasoning: String,
                             steps: [ChatStep], citations: [ChatCitation], finish: ChatFinish) {
        flushNow()
        // A cut-off answer is saved even when empty, so "Answer now" stays.
        guard !content.isEmpty || !reasoning.isEmpty || !steps.isEmpty || finish == .length || finish == .stop
        else { return }
        guard let saved = try? store.append(to: conversation, role: .assistant, content: content,
                                            reasoning: reasoning, model: model, now: now(), configure: {
                                                $0.steps = steps
                                                $0.citations = citations
                                                $0.finishRawValue = finish.rawValue
                                            }) else { return }
        appendFinished(saved, conversationID: conversation.id)
    }

    private func appendFinished(_ message: StoredMessage, conversationID: UUID) {
        guard selectedID == conversationID, let item = ChatMessageItem.items(from: [message]).first else { return }
        messages.append(item)
    }

    private func finishGeneration(conversationID: UUID) {
        flushTask?.cancel()
        flushTask = nil
        pendingContent = ""
        pendingReasoning = ""
        cancelToolWork = nil
        cancelToolRound = nil
        answerNowRequested = false
        toolUseEnded = false
        toolUseEndedBy = ""
        toolSessionEnded = false
        askedToSearch = false
        withdrawnToolNames = []
        answerProgress = nil
        streaming = nil
        isGenerating = false
        generatingConversationID = nil
        generationTask = nil
        reloadConversations()
    }

    // MARK: Batching

    private func enqueue(content: String = "", reasoning: String = "") {
        pendingContent += content
        pendingReasoning += reasoning
        guard flushTask == nil else { return }
        let interval = flushInterval
        flushTask = Task { [weak self] in
            try? await Task.sleep(for: interval)
            guard !Task.isCancelled else { return }
            self?.flushTask = nil
            self?.flushNow()
        }
    }

    private func flushNow() {
        flushTask?.cancel()
        flushTask = nil
        guard !pendingContent.isEmpty || !pendingReasoning.isEmpty else { return }
        let content = pendingContent
        let reasoning = pendingReasoning
        pendingContent = ""
        pendingReasoning = ""
        flushCount += 1
        updateStreaming { item in
            item.content += content
            if !reasoning.isEmpty { item.reasoning = (item.reasoning ?? "") + reasoning }
        }
    }

    private func updateStreaming(_ change: (inout ChatMessageItem) -> Void) {
        guard var item = streaming else { return }
        change(&item)
        streaming = item
    }

    // MARK: Helpers

    static func merge(_ new: [ChatCitation], into citations: inout [ChatCitation]) {
        for citation in new {
            guard let index = citations.firstIndex(where: { $0.number == citation.number }) else {
                citations.append(citation)
                continue
            }
            // The same source again: a later call may have read it.
            if citation.isRead { citations[index].wasRead = true }
            if citations[index].snippet == nil { citations[index].snippet = citation.snippet }
        }
        citations.sort { $0.number < $1.number }
    }

    /// The sources an answer shows: those it cites and the pages it read,
    /// in number order. Numbers stay as the model saw them, so "[3]" still
    /// opens source 3.
    static func shown(_ citations: [ChatCitation], in answer: String) -> [ChatCitation] {
        let valid = Set(citations.map(\.number))
        var used: Set<Int> = []
        for segment in CitationMarkers.segments(answer, valid: valid) {
            if case .citation(let number) = segment { used.insert(number) }
        }
        return citations.filter { used.contains($0.number) || $0.isRead }
    }

    /// The sentence the chat shows for an error.
    public static func message(for error: any Error) -> String {
        if let error = error as? EngineServiceError { return error.userMessage }
        if let error = error as? ChatError { return error.userMessage }
        if let error = error as? AssistantModelError { return error.userMessage }
        return "Something went wrong while answering. \(error.localizedDescription)"
    }
}

enum ChatError: Error {
    case endedEarly

    var userMessage: String {
        switch self {
        case .endedEarly: "The answer ended before it was finished. Try again."
        }
    }
}

/// The system-prompt section that carries the person's enabled memories.
public enum ChatMemoryPrompt {
    /// Facts beyond these limits are left out, newest changes kept, so
    /// memory never crowds out the conversation.
    public static let maxFacts = 50
    public static let maxCharacters = 4_000

    /// Nil when nothing is remembered.
    public static func text(facts: [String]) -> String? {
        var lines: [String] = []
        var used = 0
        for fact in facts.prefix(maxFacts) {
            let line = "- " + fact.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.count > 2, used + line.count <= maxCharacters else { continue }
            lines.append(line)
            used += line.count + 1
        }
        guard !lines.isEmpty else { return nil }
        return "Things the person asked you to remember about them. Use them when they are relevant; "
            + "do not mention this list unless asked.\n" + lines.joined(separator: "\n")
    }
}

/// The chat's one-time offer of image understanding.
public struct ImageUnderstandingOffer: Sendable, Hashable {
    public var model: AppModel
    /// The download's size.
    public var sizeBytes: UInt64

    public init(model: AppModel, sizeBytes: UInt64) {
        self.model = model
        self.sizeBytes = sizeBytes
    }

    public var title: String { "Let \(model.name) see images?" }

    public var message: String {
        let size = ByteCountFormatter.string(fromByteCount: Int64(clamping: sizeBytes), countStyle: .file)
        return "\(model.name)’s image understanding downloads (\(size)) to this Mac and runs here. "
            + "Until it is installed, pictures are read as text. You can add or remove it later in Settings › Models."
    }
}

/// Where the chat's offer of image understanding goes: whether it was made
/// already, the download's size, and starting the download the person just
/// approved. `ImageUnderstandingDownloads` is the live one.
@MainActor
public protocol ImageUnderstandingOffering: AnyObject {
    var hasOffered: Bool { get set }
    /// The add-on's download size, or nil when this Mac cannot get it.
    func downloadBytes(for model: AppModel) -> UInt64?
    /// Starts the approved download (the offer's Download button).
    func download(_ model: AppModel)
}

/// The live offering: remembered in Settings, downloads through
/// `AppServices.imageDownloads` (offline mode and the memory gate still
/// refuse there).
@MainActor
public final class ImageUnderstandingDownloads: ImageUnderstandingOffering {
    private let settings: AppSettings
    private let downloads: DownloadManager
    private let memoryFit: MemoryFit

    public init(settings: AppSettings, downloads: DownloadManager, memoryFit: MemoryFit = MemoryFit()) {
        self.settings = settings
        self.downloads = downloads
        self.memoryFit = memoryFit
    }

    public var hasOffered: Bool {
        get { settings.hasOfferedImageUnderstanding }
        set { settings.hasOfferedImageUnderstanding = newValue }
    }

    public func downloadBytes(for model: AppModel) -> UInt64? {
        guard memoryFit.isOffered(model) else { return nil }
        return downloads.source(for: model)?.totalBytes
    }

    public func download(_ model: AppModel) {
        guard memoryFit.isOffered(model), let source = downloads.source(for: model) else { return }
        let downloads = self.downloads
        Task { try? await downloads.download(DownloadApproval(confirming: source)) }
    }
}
