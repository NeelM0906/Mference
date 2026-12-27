import Foundation
import Observation

/// The Mail screen's state (mockup 03): Apple Mail's own mailboxes, the
/// list, the open message, its event card and the reply draft. Mail's store
/// is read, never written; the screen follows it as Mail saves changes.
@MainActor @Observable
public final class MailInboxModel {
    /// What the left column selects.
    public enum Folder: Hashable, Sendable {
        /// Favorites: every account's mailbox with this role (Inbox, Drafts, Sent).
        case favorite(MailboxRef.Kind)
        /// Flagged mail anywhere.
        case flagged
        /// One mailbox, by its URL.
        case mailbox(String)
    }

    /// The line at the bottom of the sidebar.
    public enum SyncState: Sendable, Hashable {
        /// Mail is running: what it downloads shows up here within seconds.
        case upToDate
        /// Mail is not running, so nothing new arrives.
        case mailClosed
    }

    /// One account's mailboxes in the sidebar.
    public struct AccountSection: Identifiable, Sendable, Hashable {
        public var account: MailAccount
        public var mailboxes: [Mailbox]
        public var id: String { account.id }
    }

    public enum DraftState: Sendable, Hashable {
        case idle
        case writing
        case ready
        case sending
        case sent
        case failed(String)
    }

    /// Favorites, in Mail's order (Flagged sits after Inbox when the store
    /// records flags).
    public static let favoriteKinds: [MailboxRef.Kind] = [.inbox, .drafts, .sent]

    public private(set) var status: MailStoreStatus?
    public private(set) var folder: Folder = .favorite(.inbox)
    public private(set) var accounts: [MailAccount] = []
    public private(set) var listing = MailboxListing()
    /// The selected folder's messages, newest first.
    public private(set) var messages: [MailMessageSummary] = []
    public private(set) var selected: MailMessageSummary?
    public private(set) var body: MailBody?
    /// A preview after a read error has no trustworthy reply headers.
    public private(set) var replySourceReady = false
    private var replyOpening = UUID()
    @ObservationIgnored private var folderRequest = UUID()
    public private(set) var eventCard: ProposedEvent?
    public var draft: String = ""
    public private(set) var previousReply: String?
    private struct Reply {
        let text: String
        let previous: String?
        let label: String?
    }
    // Window lifetime only. No write to Mail and no extra copy on disk.
    private var drafts: [MailMessageSummary.Occurrence: Reply] = [:]

    public func hasReply(for message: MailMessageSummary) -> Bool {
        if selected?.occurrence == message.occurrence { return !draft.isEmpty && draftState != .sent }
        return drafts[message.occurrence] != nil
    }

    private func keepReply() {
        guard let message = selected else { return }
        drafts[message.occurrence] = draft.isEmpty || draftState == .sent ? nil :
            Reply(text: draft, previous: previousReply, label: draftModelLabel)
    }

    public func undoRewrite() {
        guard let previousReply, draftState == .ready else { return }
        draft = previousReply
        self.previousReply = nil
    }
    public private(set) var draftState: DraftState = .idle
    public private(set) var draftModelLabel: String?
    public private(set) var syncState: SyncState = .upToDate
    /// When the lists were last read from Mail's store.
    public private(set) var lastRefreshed: Date?
    /// Accounts whose mailboxes are folded away in the sidebar.
    public var collapsedAccounts: Set<String> = []
    /// A text field is being edited: bare-letter shortcuts type letters then.
    public var isEditingDraft = false
    /// Bare letters type text while a field is edited or the compose card is
    /// expanded; a minimized card leaves C free to bring it back.
    public var isEditingText: Bool { isEditingDraft || (composer.isOpen && !composer.isMinimized) }
    /// Compose (C): the one new message, kept across sections.
    public let composer: MailComposer
    public private(set) var errorMessage: String?

    @ObservationIgnored private var changeToken: String?
    /// Replies being sent and already sent, per message: reopening one shows
    /// its real state, and it cannot be sent twice.
    @ObservationIgnored private var sendingMessageIDs: Set<MailMessageSummary.Occurrence> = []
    @ObservationIgnored private var sentMessageIDs: Set<MailMessageSummary.Occurrence> = []

    private let source: any MailSource
    private let assistant: any AppleModelServicing
    private let drafter: MailReplyDrafter?
    private let sender: any MailSending
    private let broker: any PermissionBroker
    private let mailApp: any MailAppControlling
    private let onEventSuggested: @MainActor (ProposedEvent) -> Void
    private let timeZone: TimeZone
    private let limit: Int
    private let pollInterval: Duration
    private let now: @MainActor () -> Date

    public init(source: any MailSource, assistant: any AppleModelServicing,
                drafter: MailReplyDrafter?, composeWriter: MailComposeWriter? = nil, sender: any MailSending,
                broker: any PermissionBroker,
                mailApp: any MailAppControlling = SystemMailApp(), timeZone: TimeZone = .current, limit: Int = 300,
                pollInterval: Duration = .seconds(3), now: @escaping @MainActor () -> Date = { .now },
                onEventSuggested: @escaping @MainActor (ProposedEvent) -> Void = { _ in }) {
        self.source = source
        self.assistant = assistant
        self.drafter = drafter
        self.sender = sender
        self.broker = broker
        self.mailApp = mailApp
        self.timeZone = timeZone
        self.limit = limit
        self.pollInterval = pollInterval
        self.now = now
        self.onEventSuggested = onEventSuggested
        composer = MailComposer(writer: composeWriter, sender: sender)
    }

    // MARK: Loading and following Mail

    /// Reads without asking; the screen shows the reason and a button when
    /// Full Disk Access is missing.
    public func load() async {
        await source.reload()
        let status = await source.status()
        self.status = status
        guard case .available = status else { return }
        changeToken = await source.changeToken()
        await refreshLists()
        if selected == nil, let first = messages.first { await open(first) }
    }

    /// What the list shows when Mail's store could not be read.
    nonisolated static func readError(_ error: Error) -> String {
        if case MailSourceError.unreadable(let detail) = error, !detail.isEmpty {
            return "Mail could not be read: \(detail)"
        }
        return "Mail could not be read."
    }

    /// "Try again" under a read error: reads the store and the lists afresh.
    public func retry() async {
        await load()
    }

    /// Follows Mail while the screen is shown: every `pollInterval` it looks
    /// whether Mail saved anything and re-reads the lists if so. Ends when
    /// the calling task is cancelled.
    public func watch() async {
        while !Task.isCancelled {
            do { try await Task.sleep(for: pollInterval) } catch { return }
            await refreshIfChanged()
        }
    }

    /// Re-reads the mailboxes and the open list when Mail's store changed;
    /// keeps the folder and the open message.
    public func refreshIfChanged() async {
        guard case .available = status else { return }
        let token = await source.changeToken()
        guard token != changeToken else {
            syncState = mailApp.isRunning() ? .upToDate : .mailClosed
            return
        }
        changeToken = token
        await source.reload()
        // A failed read keeps this token: it is tried again when Mail saves
        // again or the person presses Try Again, never on every poll (each
        // read takes a snapshot of Mail's store).
        await refreshLists()
    }

    /// Mference came back to the front: look again for access, or for mail.
    public func appBecameActive() async {
        if status == .needsFullDiskAccess || status == nil {
            await recheckAccess()
        } else if status == .notFound {
            // Back from adding an account in Mail ("Open Mail").
            await load()
        } else {
            await refreshIfChanged()
        }
    }

    /// "Open Mail" without an account: the person adds one there.
    public func addAccountInMail() {
        mailApp.openInFront()
    }

    /// "Open Mail" under "Apple Mail is closed".
    public func openMail() {
        mailApp.open()
    }

    private func refreshLists() async {
        let request = folderRequest
        do {
            async let listing = source.mailboxes()
            async let accountList = source.accounts()
            let result = try await (listing, accountList)
            guard request == folderRequest else { return }
            (self.listing, accounts) = result
            if !exists(folder) { folder = .favorite(.inbox) }
            let fresh = try await source.messages(in: selection(for: folder), limit: limit)
            guard request == folderRequest else { return }
            messages = fresh
            errorMessage = nil
            if let current = selected {
                if let updated = fresh.first(where: { $0.occurrence == current.occurrence }) {
                    if updated.mailbox.url == current.mailbox.url {
                        selected = updated
                    } else {
                        // The message moved. Keep its text but verify the new file before sending.
                        await open(updated)
                    }
                } else if fresh.contains(where: { $0.messageID == current.messageID }) {
                    // A different copy cannot inherit the open reply or its source.
                    clearSelection()
                }
            }
        } catch {
            guard request == folderRequest else { return }
            errorMessage = Self.readError(error)
        }
        lastRefreshed = now()
        syncState = mailApp.isRunning() ? .upToDate : .mailClosed
    }

    /// The person clicked the button under the reason: the broker shows the
    /// reason, then opens the Full Disk Access pane itself (it cannot be
    /// asked in a dialog).
    public func requestAccess() async {
        settingsVisit.begin()
        _ = await broker.request(.fullDiskAccess)
        settingsVisit.end()
        await load()
    }

    /// Mference left the foreground (the view forwards
    /// `NSApplication.didResignActiveNotification`): during a request, that
    /// is the Full Disk Access pane opening rather than "Not now".
    public func appResignedActive() {
        settingsVisit.appLeft()
    }

    private var settingsVisit = SettingsVisit()

    /// The person went to the Full Disk Access pane from here at least once.
    public var hasOpenedFullDiskAccessSettings: Bool { settingsVisit.happened }

    /// Full Disk Access was opened but Mail is still not readable: macOS
    /// applies the grant only from the next launch (and an ad hoc rebuild is
    /// a new app to it), so the screen offers Quit and Reopen.
    public var needsRelaunchForAccess: Bool {
        status == .needsFullDiskAccess && hasOpenedFullDiskAccessSettings
    }

    /// "Check again": re-reads the store while access is missing.
    public func recheckAccess() async {
        guard status == .needsFullDiskAccess || status == nil else { return }
        await load()
    }

    // MARK: Mailboxes

    /// On My Mac.
    public var localMailboxes: [Mailbox] { listing.mailboxes.filter(\.isLocal) }

    /// Each account with its mailboxes, in the store's order.
    public var accountSections: [AccountSection] {
        var sections: [AccountSection] = []
        for mailbox in listing.mailboxes where !mailbox.isLocal {
            let id = mailbox.ref.accountID
            if let index = sections.firstIndex(where: { $0.id == id }) {
                sections[index].mailboxes.append(mailbox)
            } else {
                let account = accounts.first { $0.id == id } ?? MailAccount(id: id, name: MailAccount.unnamed)
                sections.append(AccountSection(account: account, mailboxes: [mailbox]))
            }
        }
        return sections
    }

    /// Flagged is offered only when Mail's store records flags.
    public var offersFlagged: Bool { listing.flaggedCount != nil }

    public func mailbox(_ url: String) -> Mailbox? {
        listing.mailboxes.first { $0.ref.url == url }
    }

    /// The sidebar's number: unread mail (every draft for Drafts, every
    /// flagged message for Flagged), as Mail shows it.
    public func count(in folder: Folder) -> Int {
        switch folder {
        case .favorite(let kind): listing.mailboxes.filter { $0.kind == kind }.reduce(0) { $0 + $1.badgeCount }
        case .flagged: listing.flaggedCount ?? 0
        case .mailbox(let url): mailbox(url)?.badgeCount ?? 0
        }
    }

    /// Unread mail in the open folder, for the list header.
    public var unreadInFolder: Int {
        switch folder {
        case .favorite(let kind): listing.mailboxes.filter { $0.kind == kind }.reduce(0) { $0 + $1.unreadCount }
        case .flagged: 0
        case .mailbox(let url): mailbox(url)?.unreadCount ?? 0
        }
    }

    public var folderTitle: String {
        switch folder {
        case .favorite(let kind): MailboxClassifier.standardName(kind) ?? "Mail"
        case .flagged: "Flagged"
        case .mailbox(let url): mailbox(url)?.name ?? "Mail"
        }
    }

    /// Where the open list comes from: "All accounts", an account, or On My Mac.
    public var folderScope: String {
        switch folder {
        case .favorite, .flagged: return "All accounts"
        case .mailbox(let url):
            guard let mailbox = mailbox(url) else { return "" }
            if mailbox.isLocal { return "On My Mac" }
            return accounts.first { $0.id == mailbox.ref.accountID }?.title ?? MailAccount.unnamed
        }
    }

    /// "Google · Inbox": where the open message is, for the reader.
    public func location(of message: MailMessageSummary) -> String {
        let place = message.mailbox.isLocal ? "On My Mac"
            : accounts.first { $0.id == message.mailbox.accountID }?.title ?? MailAccount.unnamed
        return "\(place) · \(folderTitle)"
    }

    public func select(_ folder: Folder) async {
        let request = UUID()
        folderRequest = request
        if self.folder != folder { replyOpening = request }
        self.folder = folder
        guard case .available = status else { return }
        do {
            let fresh = try await source.messages(in: selection(for: folder), limit: limit)
            guard folderRequest == request, self.folder == folder else { return }
            messages = fresh
            errorMessage = nil
        } catch {
            guard folderRequest == request, self.folder == folder else { return }
            messages = []
            errorMessage = Self.readError(error)
        }
        if let first = messages.first { await open(first) } else { clearSelection() }
    }

    private func selection(for folder: Folder) -> MailSelection {
        switch folder {
        case .favorite(let kind): .kinds([kind])
        case .flagged: .flagged
        case .mailbox(let url): .mailbox(url)
        }
    }

    private func exists(_ folder: Folder) -> Bool {
        switch folder {
        case .favorite: true
        case .flagged: offersFlagged
        case .mailbox(let url): mailbox(url) != nil
        }
    }

    // MARK: Reading

    public func open(_ message: MailMessageSummary) async {
        keepReply()
        let saved = drafts.removeValue(forKey: message.occurrence)
        isEditingDraft = false
        let read = UUID()
        replyOpening = read
        replySourceReady = false
        selected = message
        body = nil
        eventCard = nil
        draft = saved?.text ?? ""
        draftModelLabel = saved?.label
        previousReply = saved?.previous
        draftState = sentMessageIDs.contains(message.occurrence) ? .sent
            : sendingMessageIDs.contains(message.occurrence) ? .sending : saved == nil ? .idle : .ready
        do {
            let body = try await source.body(of: message)
            guard replyOpening == read, selected?.occurrence == message.occurrence else { return }
            self.body = body
            replySourceReady = true
            await suggestEvent(for: message, body: body)
        } catch {
            guard replyOpening == read, selected?.occurrence == message.occurrence else { return }
            self.body = MailBody(text: message.snippet)
        }
    }

    /// Re-read the open message only. A changed index requires the normal
    /// Mail screen to refresh first. Never open the message or suggest events.
    package func selectedBodyWithoutAsking(_ occurrence: MailMessageSummary.Occurrence) async -> MailBody? {
        let opening = replyOpening
        guard case .available = status, errorMessage == nil, replySourceReady,
              let message = selected, message.occurrence == occurrence,
              let token = changeToken, await source.changeToken() == token,
              opening == replyOpening, !Task.isCancelled else { return nil }
        let current: MailBody?
        if let apple = source as? AppleMailSource {
            current = await apple.selectedBody(of: message)
        } else {
            current = try? await source.body(of: message)
        }
        guard await source.changeToken() == token, changeToken == token,
              case .available = status, errorMessage == nil, replySourceReady,
              opening == replyOpening, selected?.occurrence == occurrence,
              !Task.isCancelled else { return nil }
        return current
    }

    private func clearSelection() {
        keepReply()
        replyOpening = UUID()
        isEditingDraft = false
        previousReply = nil
        draftModelLabel = nil
        selected = nil
        replySourceReady = false
        body = nil
        eventCard = nil
        draft = ""
        draftState = .idle
    }

    private func suggestEvent(for message: MailMessageSummary, body: MailBody) async {
        let opening = replyOpening
        // Automatic: Apple's model only, never another over the chat model.
        guard let result = try? await assistant.suggestEvent(subject: message.subject, body: body.text,
                                                              received: message.date, timeZone: timeZone,
                                                              allowFallback: false),
              let suggestion = result.value, replyOpening == opening, selected?.occurrence == message.occurrence else { return }
        let name = message.senderName.split(separator: " ").first.map(String.init) ?? message.senderAddress
        var proposal = ProposedEvent(title: suggestion.title, start: suggestion.start, end: suggestion.end,
                                  source: ItemSource(kind: .mail, label: message.senderName.isEmpty
                                                     ? message.senderAddress : message.senderName,
                                                     reference: message.messageID),
                                  note: "From \(name)'s email. Nothing changes until you add it.")
        proposal.mailOccurrenceKey = message.occurrence.plannerKey
        eventCard = proposal
    }

    /// "Add to calendar" hands the card to the Calendar screen's proposals.
    public func addEventCardToCalendar() {
        guard let eventCard else { return }
        onEventSuggested(eventCard)
        self.eventCard = nil
    }

    // MARK: Draft and send

    /// Replies are offered for received mail only: not for Drafts or Sent
    /// (where it is listed or stored), nor for Junk or Trash.
    public var canReply: Bool {
        guard let selected, !selected.isOutgoing else { return false }
        return ![selected.listedKind, selected.mailbox.kind].contains { $0 == .junk || $0 == .trash }
    }

    /// Who the reply goes to and from, and its subject, for the draft card.
    public var replyDraft: MailDraft? {
        guard let message = selected, canReply, replySourceReady, let body else { return nil }
        return MailDraft.reply(to: message, headers: body.headers, accountAddresses: accounts.compactMap(\.address),
                               body: draft)
    }

    /// Send is possible only for a finished draft that is not being
    /// rewritten, sent or already sent.
    public var canSend: Bool {
        guard canReply, replySourceReady, !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        switch draftState {
        case .writing, .sending, .sent: return false
        case .idle, .ready, .failed: return replyDraft?.to.isEmpty == false
        }
    }

    public func writeDraft(tone: DraftTone = .standard) async {
        guard canReply, replySourceReady, let body,
              draftState != .writing, draftState != .sending, draftState != .sent else { return }
        let read = replyOpening
        guard let message = selected, let drafter else {
            draftState = .failed("Choose an installed model in Settings > Models to write drafts.")
            return
        }
        let original = draft
        let previous = tone == .standard ? nil : original
        func stillCurrent() -> Bool {
            guard replyOpening == read, selected?.occurrence == message.occurrence, draftState == .writing else {
                return false
            }
            // The editor can commit a final change after the rewrite was requested.
            guard draft.utf8.elementsEqual(original.utf8) else {
                draftState = draft.isEmpty ? .idle : .ready
                return false
            }
            return true
        }
        draftState = .writing
        do {
            let result = try await drafter.attributedDraft(replyTo: message, body: body.text, tone: tone,
                                               previous: previous)
            // A different message, or a draft that changed state meanwhile,
            // keeps what it has.
            guard stillCurrent() else { return }
            previousReply = draft.isEmpty ? nil : draft
            draft = result.text
            draftModelLabel = result.model.shortName
            draftState = .ready
        } catch {
            guard stillCurrent() else { return }
            switch error {
            case let error as EngineServiceError: draftState = .failed(error.userMessage)
            case let error as AssistantModelError: draftState = .failed(error.userMessage)
            default: draftState = .failed("The draft could not be written.")
            }
        }
    }

    /// Compose (C): a new message, sent through Mail only when the person
    /// clicks Send. Returns nil when sent, else the reason it was not.
    public func sendNewMessage(to: String, subject: String, body: String) async -> String? {
        await MailComposer.send(to: to, subject: subject, body: body, via: sender)
    }

    public struct ReplyReview: Equatable, Sendable {
        fileprivate let opening: UUID
        fileprivate let occurrence: MailMessageSummary.Occurrence
        fileprivate let draft: MailDraft
    }

    /// Bind the button to the exact card that was shown, including a reopen of the same message.
    public var replyReview: ReplyReview? {
        guard let selected, let replyDraft else { return nil }
        return ReplyReview(opening: replyOpening, occurrence: selected.occurrence, draft: replyDraft)
    }

    public func send() async {
        guard let review = replyReview else { return }
        await send(review)
    }

    public func send(_ review: ReplyReview) async {
        guard !Task.isCancelled, canSend, replyReview == review, let message = selected,
              !sendingMessageIDs.contains(message.occurrence), !sentMessageIDs.contains(message.occurrence) else { return }
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        sendingMessageIDs.insert(message.occurrence)
        defer { sendingMessageIDs.remove(message.occurrence) }
        draftState = .sending
        let outcome: DraftState
        do {
            var outgoing = review.draft
            outgoing.body = text
            try await sender.send(outgoing, whileCurrent: { [weak self] in
                self?.replyReview == review
            })
            outcome = .sent
            sentMessageIDs.insert(message.occurrence)
            drafts[message.occurrence] = nil
        } catch let error as MailSendError {
            outcome = .failed(error.userMessage)
        } catch {
            outcome = .failed("Mail could not send the reply.")
        }
        // Whatever is open now: if it is this message (even reopened), it
        // shows the outcome; another message's draft is left alone.
        guard selected?.occurrence == message.occurrence else { return }
        draftState = outcome
    }
}
