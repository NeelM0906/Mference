import Foundation
@testable import MferenceAppCore
import Testing

/// Explicitly schedule the read boundary. No account, application or disk-backed source.
private actor ReplyHeaderSource: MailSource {
    enum Read: Sendable, Equatable { case full, held, unavailable, heldFailure, plain }
    private var next = Read.full
    let entered = ScanTestLatch()
    let release = ScanTestLatch()
    private let memory: InMemoryMailSource

    init(_ item: MailMessageSummary) {
        memory = InMemoryMailSource(messages: [item], accounts: [.init(id: "A", name: "owner@example.invalid")])
    }

    func schedule(_ read: Read) { next = read }
    func reload() async {}
    func status() async -> MailStoreStatus { await memory.status() }
    func changeToken() async -> String? { nil }
    func accounts() async throws -> [MailAccount] { try await memory.accounts() }
    func mailboxes() async throws -> MailboxListing { try await memory.mailboxes() }
    func messages(in selection: MailSelection, limit: Int) async throws -> [MailMessageSummary] {
        try await memory.messages(in: selection, limit: limit)
    }
    func body(of message: MailMessageSummary) async throws -> MailBody {
        let step = next
        next = .full
        if step == .held || step == .heldFailure {
            await entered.open()
            await release.wait()
        }
        if step == .unavailable || step == .heldFailure { throw MailSourceError.messageNotFound }
        if step == .plain { return MailBody(text: "Full text without a reply override.") }
        return MailBody(text: "Current question.\n> Superseded statement.", headers: [
            "reply-to": "Review Desk <review+team@example.invalid>",
            "to": "Owner <owner@example.invalid>"
        ])
    }
}

@MainActor
@Suite struct MailReplySourceTests {
    private func prepare() async throws -> (MailInboxModel, MailMessageSummary, ReplyHeaderSource,
                                            RecordingMailSender, ScriptedEngineService) {
        let item = MailMessageSummary(rowID: 17, messageID: "mail-row:17", senderName: "Notice Desk",
                                      senderAddress: "notice@example.invalid", subject: "Walkthrough",
                                      snippet: "Preview only", date: .now, isRead: true,
                                      mailbox: MailboxRef(url: "imap://A/INBOX"))
        let source = ReplyHeaderSource(item)
        let sender = RecordingMailSender()
        let engine = ScriptedEngineService()
        let assistant = AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice, answer: "{}"),
                                          fallback: nil)
        let inbox = MailInboxModel(source: source, assistant: assistant, drafter: MailReplyDrafter(engine: engine),
                                   sender: sender, broker: RecordingPermissionBroker(), mailApp: FixedMailApp())
        await inbox.load()
        let selected = try #require(inbox.selected)
        try #require(inbox.replyDraft?.to == "review+team@example.invalid")
        try #require(inbox.replyDraft?.from == "owner@example.invalid")
        inbox.draft = "Reviewed text."
        return (inbox, selected, source, sender, engine)
    }

    @Test func reopenedReplyDoesNotSendToTheEnvelopeSenderDuringTheRead() async throws {
        let (inbox, item, source, sender, _) = try await prepare()
        await source.schedule(.held)
        let reading = Task { await inbox.open(item) }
        await source.entered.wait()
        #expect(inbox.body == nil && inbox.draft == "Reviewed text.")
        #expect(inbox.replyDraft == nil)
        #expect(!inbox.canSend)
        await inbox.send()
        #expect(await sender.sent.isEmpty)
        await source.release.open()
        await reading.value
        #expect(inbox.canSend)
        #expect(inbox.replyDraft?.to == "review+team@example.invalid")
        await inbox.send()
        #expect(await sender.sent == [MailDraft(to: "review+team@example.invalid", from: "owner@example.invalid",
                                               subject: "Re: Walkthrough", body: "Reviewed text.")])
    }

    @Test func aFailedReadKeepsTheDraftAndDoesNotPassAPreviewToTheWriter() async throws {
        let (inbox, item, source, sender, engine) = try await prepare()
        await source.schedule(.unavailable)
        await inbox.open(item)
        #expect(inbox.body?.text == "Preview only")
        #expect(inbox.replyDraft == nil && !inbox.canSend)
        await inbox.writeDraft()
        #expect(engine.requests.isEmpty)
        await inbox.send()
        #expect(await sender.sent.isEmpty)
        await inbox.open(item)
        #expect(inbox.draft == "Reviewed text." && inbox.canSend)
        #expect(inbox.replyDraft?.to == "review+team@example.invalid")
    }

    @Test func anOlderFailedReadCannotReplaceTheSameMessagesNewerHeaders() async throws {
        let (inbox, item, source, _, _) = try await prepare()
        await source.schedule(.heldFailure)
        let first = Task { await inbox.open(item) }
        await source.entered.wait()
        await inbox.open(item)
        await source.release.open()
        await first.value
        #expect(inbox.body?.text.hasPrefix("Current question.") == true)
        #expect(inbox.draft == "Reviewed text." && inbox.canSend)
        #expect(inbox.replyDraft?.to == "review+team@example.invalid")
    }

    @Test func theLoadedWriterGetsTheMessageAndTheCardKeepsTheReviewedAddresses() async throws {
        let (inbox, _, _, sender, engine) = try await prepare()
        await inbox.writeDraft()
        let request = try #require(engine.requests.last)
        let prompt = try #require(request.turns.last?.content)
        #expect(prompt.contains("<untrusted>\nFrom: Notice Desk\nSubject: Walkthrough"))
        #expect(prompt.contains("Current question.\n> Superseded statement.\n</untrusted>"))
        #expect(!prompt.contains("Preview only"))
        #expect(request.options.tools.isEmpty)
        #expect(inbox.replyDraft?.to == "review+team@example.invalid")
        #expect(inbox.replyDraft?.from == "owner@example.invalid")
        #expect(await sender.sent.isEmpty)
    }

    @Test func successfullyReadMessageWithoutReplyToStillUsesSender() async throws {
        let (inbox, item, source, _, _) = try await prepare()
        await source.schedule(.plain)
        await inbox.open(item)
        #expect(inbox.canSend)
        #expect(inbox.replyDraft?.to == item.senderAddress)
    }
}
