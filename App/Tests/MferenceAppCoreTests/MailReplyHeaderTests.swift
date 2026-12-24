import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct MailReplyHeaderTests {
    private var item: MailMessageSummary {
        MailMessageSummary(rowID: 31, messageID: "mail-row:31", senderName: "Alerts",
                           senderAddress: "alerts@example.invalid", subject: "Documents",
                           snippet: "", date: .now, isRead: true, mailbox: MailboxRef(url: "imap://A/INBOX"))
    }

    @Test func aCompletelyUnparsedHeaderBlockIsNotASuccessfulMailRead() {
        for prefix in ["", "Unreadable header", ": Missing field name"] {
            let text = prefix + "\r\n\r\nA message body."
            let data = Data("\(text.utf8.count)\n\(text)".utf8)
            #expect(MailMessageParser.parseEMLX(data) == nil)
        }
    }

    @Test func explicitInvalidOrAmbiguousOverrideNeverChoosesTheSenderOrFirstAddress() async throws {
        for field in ["", "bad", "a@example.invalid, b@example.invalid",
                      "A <a@example.invalid>,\r\n B <b@example.invalid>",
                      "A <a@example.invalid> B <b@example.invalid>",
                      "A <a@example.invalid>\r\nReply-To: b@example.invalid",
                      "bad, A <a@example.invalid>", "A <a@example.invalid> trailing"] {
            let data = Data("From: alerts@example.invalid\r\nReply-To: \(field)\r\n\r\nBody.".utf8)
            let body = try #require(MailMessageParser.parseMessage(data))
            let source = InMemoryMailSource(messages: [item], bodies: [item.messageID: body])
            let sender = RecordingMailSender()
            let assistant = AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice, answer: "{}"),
                                              fallback: nil)
            let model = MailInboxModel(source: source, assistant: assistant, drafter: nil, sender: sender,
                                       broker: RecordingPermissionBroker(), mailApp: FixedMailApp())
            await model.open(item)
            model.draft = "Still editable."
            #expect(model.replyDraft?.to == "")
            #expect(!model.canSend)
            await model.send()
            let sent = await sender.sent
            #expect(sent.isEmpty)
            #expect(model.draft == "Still editable.")
        }
    }

    @Test func ordinarySingleMailboxAndAbsentOverrideRemainUsable() throws {
        for field in ["\"Park, Yun\" <yun+review@example.invalid>", "Yun <yun+review@example.invalid>",
                      "=?UTF-8?Q?Park=2C_Yun?= <yun+review@example.invalid>", "yun+review@example.invalid"] {
            let reply = MailDraft.reply(to: item, headers: ["reply-to": field], accountAddresses: [], body: "Ok")
            #expect(reply.to == "yun+review@example.invalid")
        }
        let data = Data("From: alerts@example.invalid\n\nBody.\n> Reply-To: old@example.invalid".utf8)
        let body = try #require(MailMessageParser.parseMessage(data))
        let reply = MailDraft.reply(to: item, headers: body.headers, accountAddresses: [], body: "Ok")
        #expect(reply.to == item.senderAddress)
        #expect(reply.inReplyTo == nil)
    }
}
