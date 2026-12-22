import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct CalendarDenial63Tests {
    @Test(arguments: [false, true])
    func availabilityUsesTheActualReadOnSendAndRetry(_ initiallyDenied: Bool) async throws {
        // No event fixtures. Only a successful read may establish an empty window.
        let calendar = try AppleCalendarAccessTests.fixture(access: initiallyDenied ? .denied : .granted)
        let container = try AppModelContainer.inMemory()
        let question = "Am I free on 2031-06-12 from 14:00 to 15:00?"
        let falseClaim = "Yes, you're free the whole hour."
        let checked = "No events overlap the hour you asked about."
        var savedID: UUID?
        // Retry once with the same access. Then verify that a later grant works.
        for attempt in 0..<(initiallyDenied ? 3 : 2) {
            if attempt == 2 { await calendar.service.setCalendarAccess(.granted) }
            let denied = initiallyDenied && attempt < 2
            let call = toolCall("find_events", [
                "from": "2031-06-12", "window_start": "2031-06-12T14:00", "window_end": "2031-06-12T15:00"
            ], id: "lookup-\(attempt)")
            // A fresh script on each reopen keeps a skipped completion out of the next retry.
            let engine = ScriptedEngineService(replies: [
                .init(content: "", toolCalls: [call]), .init(content: denied ? falseClaim : checked)
            ])
            let chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                     plugins: [calendar.plugin])
            if let savedID {
                chat.select(savedID)
                chat.draft = "Unsent correction"
                chat.regenerate()
            } else {
                chat.setPermissionMode(.readOnly)
                chat.draft = question
                chat.send()
                savedID = chat.selectedID
            }
            await chat.waitUntilIdle()
            let id = try #require(savedID)
            let visible = try #require(chat.messages.last)
            try #require(visible.role == .assistant && chat.errorMessage == nil)
            let reader = ConversationStore(container: container)
            let rows = try #require(try reader.conversation(id: id)).orderedMessages
            let result = try #require(rows.last { $0.role == .tool })
            try #require(result.toolCallID == call.id && result.toolName == call.name)
            let saved = try #require(rows.last)
            #expect(saved.id == visible.id && saved.content == visible.content)
            let reopened = ChatViewModel(service: ScriptedEngineService(), store: reader, plugins: [calendar.plugin])
            reopened.select(id)
            #expect(reopened.messages.last?.content == visible.content)
            #expect(chat.draft == (attempt == 0 ? "" : "Unsent correction"))
            #expect(await calendar.service.requests.isEmpty)
            if denied {
                try #require(result.content == CalendarChangePlugin.noAccess(changing: false))
                #expect(visible.content.contains("Calendar access"))
                #expect(!visible.content.contains(falseClaim))
                #expect(!saved.content.contains(falseClaim))
            } else {
                try #require(result.content.hasPrefix("No events"))
                #expect(engine.requests.count == 2)
                #expect(visible.content == checked)
            }
        }
    }

    @Test(arguments: [true, false])
    func deniedLookupCannotHideADeclinedConditionalDraft(_ lookupFirst: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture(calendarAccess: .denied)
        let lookup = toolCall("find_events", [
            "from": "2031-06-12", "window_start": "2031-06-12T14:00", "window_end": "2031-06-12T15:00"
        ], id: "check")
        let draft = toolCall("draft_mail", ["to": "kit@example.invalid", "subject": "Visit",
                                            "body": "That time works."], id: "draft")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: lookupFirst ? [lookup, draft] : [draft, lookup]),
            .init(content: "I sent the email.")
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Check my calendar on 2031-06-12 from 14:00 to 15:00 and draft an email to Kit only if I'm free."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let id = try #require(chat.selectedID)
        let card = try #require(chat.toolApprovals.current(for: id))
        #expect(card.toolName == draft.name && !card.mayAllowForChat && !fixture.composer.isOpen)
        try #require(chat.toolApprovals.answer(card.id, with: .decline))
        await chat.waitUntilIdle()

        let rows = try #require(try ConversationStore(container: container).conversation(id: id)).orderedMessages
        let read = try #require(rows.first { $0.role == .tool && $0.toolCallID == lookup.id })
        let write = try #require(rows.first { $0.role == .tool && $0.toolCallID == draft.id })
        #expect(read.content == CalendarChangePlugin.noAccess(changing: false))
        #expect(chat.chatRecords[id]?.toolResult(at: write.index) == .declined)
        let visible = try #require(chat.messages.last?.content)
        #expect(visible.contains("You declined the change.") && !visible.contains("I sent the email."))
        #expect(rows.last?.content == visible)
        #expect(!fixture.composer.isOpen && chat.toolApprovals.pending.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
    }
}
