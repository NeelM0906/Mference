import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct CalendarWindowBatch73Tests {
    private func windows(otherError: Bool = false) -> [ToolCall] {
        [
            toolCall("find_events", [
                "from": "2026-12-10", "window_start": "2026-12-10T08:58", "window_end": "2026-12-10T09:20"
            ], id: "first"),
            toolCall("find_events", [
                "from": otherError ? "2026-12-12" : "2026-12-11",
                "window_start": "2026-12-11T08:54", "window_end": "2026-12-11T09:30"
            ], id: "second")
        ]
    }

    private let question = "Check my calendar for 2026-12-10 from 08:58 to 09:20 and 2026-12-11 from 08:54 to 09:30."

    @Test(arguments: ["first", "second", "both", "neither", "otherError"])
    func aDenialBelongsOnlyToItsAttemptedWindow(_ denied: String) async throws {
        let first = AppleCalendarEditToolsTests.standup10
        var second = AppleCalendarEditToolsTests.standup11
        second.isFree = true
        let fixture = try AppleCalendarAccessTests.fixture([first, second])
        let settings = ToolSettings(store: InMemorySettingsStore())
        settings.setSetting(.ask, for: "find_events")
        let other = denied == "otherError"
        let calls = windows(otherError: other)
        let answer = other ? "I couldn’t check the first time. The other window is outside the selected day."
            : "Standup blocks the first time. The second listing is marked free."
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: calls), .init(content: answer)
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store, toolSettings: settings, plugins: [fixture.plugin])
        defer { chat.stopObserving() }
        chat.draft = question
        chat.send()
        let id = try #require(chat.selectedID)
        for call in calls {
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            let card = try #require(chat.toolApprovals.current(for: id))
            try #require(card.toolName == call.name)
            let refuse = denied == "both" || denied == call.id || (other && call.id == "first")
            await fixture.service.setCalendarAccess(refuse ? .denied : .granted)
            try #require(chat.toolApprovals.answer(card.id, with: .approveOnce))
        }
        await chat.waitUntilIdle()
        let rows = try #require(try store.conversation(id: id)).orderedMessages
        let reads = rows.filter { $0.role == .tool }
        try #require(reads.count == 2)
        let content = try #require(chat.messages.last?.content)
        #expect(content == rows.last?.content)
        #expect(await fixture.service.requests.isEmpty)
        if other {
            #expect(reads[0].content == CalendarChangePlugin.noAccess(changing: false))
            #expect(reads[1].content.contains("must fit the selected days"))
            #expect(content == answer)
        } else if denied == "neither" {
            #expect(reads[0].content.contains("overlap"))
            #expect(reads[1].content.contains("marked free"))
            #expect(content == answer)
        } else {
            #expect(!content.contains(answer))
            let parts = content.components(separatedBy: "\n\n")
            try #require(parts.count == 2)
            for i in calls.indices {
                let rejected = denied == "both" || denied == calls[i].id
                #expect((reads[i].content == CalendarChangePlugin.noAccess(changing: false)) == rejected)
                #expect(parts[i].contains(i == 0 ? "08:58" : "08:54"))
                #expect(parts[i].contains("Calendar access") == rejected)
                if rejected {
                    #expect(!parts[i].contains("blocking event"))
                } else {
                    #expect(parts[i].contains(i == 0 ? "1 blocking event" : "No blocking events"))
                }
            }
        }
    }

    @Test(arguments: [false, true])
    func aMailProposalStillNeedsItsOwnDecision(_ later: Bool) async throws {
        let f = try AppleChangeToolsTests().fixture(calendarAccess: .denied)
        let draft = toolCall("draft_mail", [
            "to": "kit@example.invalid", "subject": "Labels", "body": "Bring the labels."
        ], id: "draft")
        let engine = ScriptedEngineService()
        engine.enqueue(.init(content: "", toolCalls: later ? windows() : windows() + [draft]))
        if later { engine.enqueue(.init(content: "", toolCalls: [draft])) }
        engine.enqueue(.init(content: "I sent the email."))
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: f.plugins)
        defer { chat.stopObserving() }
        chat.setPermissionMode(.askFirst)
        chat.draft = question + " Also draft an email to kit@example.invalid with subject Labels and body Bring the labels."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let id = try #require(chat.selectedID)
        let card = try #require(chat.toolApprovals.current(for: id))
        try #require(card.toolName == draft.name && !f.composer.isOpen)
        try #require(chat.toolApprovals.answer(card.id, with: .approveOnce))
        await chat.waitUntilIdle()
        let rows = try #require(try ConversationStore(container: container).conversation(id: id)).orderedMessages
        let reads = rows.filter { $0.role == .tool && $0.toolName == "find_events" }
        #expect(reads.count == 2 && reads.allSatisfy { $0.content == CalendarChangePlugin.noAccess(changing: false) })
        #expect(f.composer.isOpen && f.composer.to == "kit@example.invalid" && f.composer.body == "Bring the labels.")
        #expect(await f.sender.sent.isEmpty)
        let reply = try #require(chat.messages.last?.content)
        #expect(reply.contains("I prepared a draft. I didn’t send it.") && !reply.contains("I sent the email."))
        #expect(reply == rows.last?.content)
    }
}
