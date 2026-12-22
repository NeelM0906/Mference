import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct DraftPresentationTests {
    private let prompt = "Please compose an email to Max about the parcel."
    private let draft = "Subject: Parcel\n\nHello Max,\n\nIt arrived this morning.\n\nBest,\nEden"

    @Test func completePlainDraftIsProseAfterReopening() async throws {
        let ending = "\n\nReview before sending."
        let raw = "```thought\n" + draft + "\n```" + ending
        let engine = ScriptedEngineService(replies: [.init(content: raw)])
        let services = AppServices.preview()
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        await ChatPipelineTests.ask(chat, prompt)
        let id = try #require(chat.selectedID)
        for reopened in [false, true] {
            if reopened { chat.newChat(); chat.select(id) }
            let message = try #require(chat.messages.last)
            #expect(message.content == draft + ending)
            #expect(MarkdownBlock.parse(message.content) == MarkdownBlock.parse(draft + ending))
            #expect((message.reasoning ?? "").isEmpty)
        }
        #expect(services.apple?.mail.composer.isOpen == false)
    }

    @Test func preserveCodeInstructionsAndReceipts() {
        let raw = "```thought\n" + draft + "\n```"
        for request in ["Explain how this message uses Markdown.", "Write a reply as literal code.",
                        "Draft an email demonstrating a thought fence.", "Draft a reply with ``` delimiters."] {
            #expect(ChatWriteIntent.answer(raw, to: request, receipts: []) == raw)
        }
        for text in ["```swift\nprint(1)\n```", "```\n" + draft + "\n```", "```thought\nprint(1)\n```",
                     "```thought\n" + draft + "\n\nprint(1)\n```",
                     "```thought\n" + draft, "Example:\n" + raw, raw + "\n\n" + raw,
                     "```thought\n" + draft + "\n\n`foo`\n```",
                     "```thought\n" + draft + "\n\n[link](https://example.invalid)\n```"] {
            #expect(ChatWriteIntent.answer(text, to: prompt, receipts: []) == text)
        }
        #expect(ChatWriteIntent.answer(raw, to: prompt, receipts: ["Declined."]) == "Declined.")
    }
}
