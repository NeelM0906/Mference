import Foundation
@testable import MferenceAppCore
import Testing

/// A real list may return multiple data rows with the same Message-ID.
private actor OccurrenceSource: MailSource {
    private let memory: InMemoryMailSource
    private var holdNext = false
    let entered = ScanTestLatch()
    let release = ScanTestLatch()
    init(_ item: MailMessageSummary) { memory = InMemoryMailSource(messages: [item]) }
    func replace(_ items: [MailMessageSummary], hold: Bool = false) async {
        await memory.setMessages(items)
        holdNext = hold
    }
    func status() async -> MailStoreStatus { await memory.status() }
    func reload() async {}
    func changeToken() async -> String? { await memory.changeToken() }
    func accounts() async throws -> [MailAccount] { [] }
    func mailboxes() async throws -> MailboxListing { try await memory.mailboxes() }
    func messages(in selection: MailSelection, limit: Int) async throws -> [MailMessageSummary] {
        let result = try await memory.messages(in: selection, limit: limit)
        if holdNext {
            holdNext = false
            await entered.open()
            await release.wait()
        }
        return result
    }
    func body(of item: MailMessageSummary) async throws -> MailBody {
        if item.snippet == "unreadable" { throw MailSourceError.messageNotFound }
        // Deliberately no Reply-To. A fallback new message uses the selected sender.
        return MailBody(text: item.snippet, headers: ["from": item.senderAddress])
    }
}

@MainActor private final class OccurrenceSender: MailSending {
    var afterDispatch: (@MainActor () async -> Void)?
    var sent: [MailDraft] = []
    func send(_ draft: MailDraft) async throws {
        sent.append(draft)
        await afterDispatch?()
    }
}

@MainActor @Suite struct MailOccurrenceTests {
    private func item(_ row: Int64, account: String = "A", sender: String = "staff") -> MailMessageSummary {
        MailMessageSummary(rowID: row, messageID: "<shared@example.invalid>", senderName: sender,
                           senderAddress: "\(sender)@example.invalid", subject: "Workshop",
                           snippet: "Source \(account) \(row)", date: Date(timeIntervalSince1970: Double(row)),
                           isRead: false, mailbox: MailboxRef(url: "imap://\(account)/INBOX"), isFlagged: true)
    }

    private func prepare() async throws -> (MailInboxModel, OccurrenceSource, OccurrenceSender, MailMessageSummary) {
        let source = OccurrenceSource(item(11))
        let sender = OccurrenceSender()
        let assistant = AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice, answer: "{}"),
                                          fallback: nil)
        let model = MailInboxModel(source: source, assistant: assistant, drafter: nil, sender: sender,
                                   broker: RecordingPermissionBroker(), mailApp: FixedMailApp())
        await model.load()
        let original = try #require(model.selected)
        model.draft = "Private staff reply."
        return (model, source, sender, original)
    }

    @Test func aNewerCopyDoesNotReplaceTheReaderOrRedirectAFallback() async throws {
        let (model, source, sender, original) = try await prepare()
        let other = item(12, account: "B", sender: "visitors")
        await source.replace([other, original])
        await model.refreshIfChanged()
        #expect(model.messages.count == 2)
        #expect(model.selected?.rowID == original.rowID)
        #expect(model.body?.text == original.snippet)
        #expect(model.hasReply(for: original) && !model.hasReply(for: other))
        #expect(model.replyDraft?.to == original.senderAddress)
        await model.send()
        let recorded = try #require(sender.sent.first)
        #expect(recorded.to == original.senderAddress && recorded.body == "Private staff reply.")
        // No AppleScript is run. Check the exact fallback address in the generated text.
        #expect(AppleMailSender.script(for: recorded).contains(#"{address:"staff@example.invalid"}"#))
        await model.open(other)
        #expect(model.draftState == .idle && model.draft.isEmpty)
        model.draft = "Visitor reply."
        #expect(model.canSend)
    }

    @Test(arguments: ["account", "row", "sender"])
    func replacementCannotInheritAReviewOrDraft(_ changed: String) async throws {
        let (model, source, sender, original) = try await prepare()
        let review = try #require(model.replyReview)
        let other = item(changed == "row" ? 19 : 11, account: changed == "account" ? "B" : "A",
                         sender: changed == "sender" ? "visitor" : "staff")
        await source.replace([other])
        await model.refreshIfChanged()
        #expect(model.selected == nil && model.body == nil && !model.canSend)
        #expect(model.hasReply(for: original) && !model.hasReply(for: other))
        await model.send(review)
        #expect(sender.sent.isEmpty)
        await model.open(other)
        #expect(model.draft.isEmpty && model.draftState == .idle)
        model.draft = "Only for the other copy."
        await model.open(original)
        #expect(model.draft == "Private staff reply." && model.canSend)
        await model.open(other)
        #expect(model.draft == "Only for the other copy.")
    }

    @Test func aSameAccountMailboxMoveRetainsTheDraftAndRevalidatesHeaders() async throws {
        let (model, source, sender, original) = try await prepare()
        await model.select(.flagged)
        let old = try #require(model.replyReview)
        var moved = original
        moved.mailbox = MailboxRef(url: "imap://A/Archive")
        moved.snippet = "unreadable"
        await source.replace([moved])
        await model.refreshIfChanged()
        #expect(model.selected?.mailbox == moved.mailbox)
        #expect(model.draft == "Private staff reply." && !model.canSend)
        #expect(!model.replySourceReady && model.replyDraft == nil)
        await model.send(old)
        #expect(sender.sent.isEmpty)
        moved.snippet = "Available again."
        await model.open(moved)
        #expect(model.body?.text == moved.snippet)
        #expect(model.draft == "Private staff reply." && model.canSend)
    }

    @Test func finishingADispatchedReplyDoesNotMarkTheOtherCopyAsSent() async throws {
        let (model, _, sender, original) = try await prepare()
        let other = item(12, account: "B")
        sender.afterDispatch = { [weak model] in
            await model?.open(other)
            #expect(model?.draftState == .idle && model?.draft == "")
            model?.draft = "Other account."
        }
        await model.send()
        #expect(sender.sent.count == 1)
        #expect(model.draft == "Other account." && model.canSend)
        await model.open(original)
        #expect(model.draftState == .sent)
        await model.open(other)
        #expect(model.draft == "Other account." && model.canSend)
    }

    @Test func aDelayedRefreshCannotReplaceAReturnToTheSameFolder() async throws {
        let (model, source, _, original) = try await prepare()
        let other = item(13, account: "B")
        await source.replace([other], hold: true)
        let task = Task { await model.refreshIfChanged() }
        await source.entered.wait()
        await source.replace([original])
        await model.select(.flagged)
        await model.select(.favorite(.inbox))
        await source.release.open()
        await task.value
        #expect(model.messages.map(\.rowID) == [original.rowID])
        #expect(model.selected?.rowID == original.rowID)
        #expect(model.body?.text == original.snippet && model.draft == "Private staff reply.")
    }
}
