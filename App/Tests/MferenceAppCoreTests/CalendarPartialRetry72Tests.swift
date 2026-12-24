import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct CalendarPartialRetry72Tests {
    @Test func revokedSecondWindowCannotRepeatOldAvailabilityAfterAnOccurrenceMoves() async throws {
        typealias Samples = AppleCalendarEditToolsTests
        var early = Samples.standup10
        var late = Samples.standup11
        early.calendarName = "Work"
        late.calendarName = "Work"
        let other = CalendarEvent(id: "pickup", title: "Pickup", start: Samples.at("2026-12-10T09:20"),
                                  end: Samples.at("2026-12-10T09:25"), calendarName: "Personal")
        let fixture = try AppleCalendarAccessTests.fixture([early, late, other])
        let settings = ToolSettings(store: InMemorySettingsStore())
        // Ask once per read so the fake OS permission can change between the two lookups.
        settings.setSetting(.ask, for: "find_events")
        let engine = ScriptedEngineService()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store, toolSettings: settings, plugins: [fixture.plugin])
        defer { chat.stopObserving() }
        chat.setPermissionMode(.readOnly)
        let claim = "The second slot is free."
        let script = "The first slot overlaps Standup and Pickup. " + claim
        for retry in [false, true] {
            let first = toolCall("find_events", [
                "from": "2026-12-10", "window_start": "2026-12-10T09:00", "window_end": "2026-12-10T09:30"
            ], id: retry ? "first-again" : "first")
            let second = toolCall("find_events", [
                "from": "2026-12-11", "window_start": "2026-12-11T09:30", "window_end": "2026-12-11T10:00"
            ], id: retry ? "second-again" : "second")
            engine.enqueue(.init(content: "", toolCalls: [first, second]))
            engine.enqueue(.init(content: script))
            if retry {
                // Simulate an external calendar change solely on the test actor.
                let newStart = Samples.at("2026-12-11T09:35")
                let moved = try await fixture.service.update(late.reference, EventChange(start: newStart),
                                                             span: .thisOccurrence)
                try #require(moved.id == late.id && moved.start == newStart && moved.end > moved.start)
                chat.regenerate()
            } else {
                chat.draft = "Check my calendar for 2026-12-10 from 09:00 to 09:30 and 2026-12-11 from 09:30 to 10:00. Which slot is free?"
                chat.send()
            }
            let id = try #require(chat.selectedID)
            for slot in 1...2 {
                try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
                let request = try #require(chat.toolApprovals.current(for: id))
                try #require(request.toolName == "find_events")
                if retry && slot == 2 { await fixture.service.setCalendarAccess(.denied) }
                try #require(chat.toolApprovals.answer(request.id, with: .approveOnce))
            }
            await chat.waitUntilIdle()
            let rows = try #require(try store.conversation(id: id)).orderedMessages
            let one = try #require(rows.first { $0.role == .tool && $0.toolCallID == first.id })
            let two = try #require(rows.first { $0.role == .tool && $0.toolCallID == second.id })
            try #require(one.content.contains(early.id) && one.content.contains("repeats"))
            try #require(one.content.contains("calendar Work") && one.content.contains("calendar Personal"))
            let visible = try #require(chat.messages.last)
            let saved = try #require(rows.last)
            try #require(visible.role == .assistant && visible.id == saved.id && chat.errorMessage == nil)
            if !retry {
                try #require(two.content.hasPrefix("No events") && visible.content == script)
                continue
            }
            try #require(two.content == CalendarChangePlugin.noAccess(changing: false))
            try #require(chat.chatRecords[id]?.toolResult(at: two.index) == .failed)
            let reopened = ChatViewModel(service: ScriptedEngineService(), store: store, plugins: [fixture.plugin])
            reopened.select(id)
            let reread = try #require(reopened.messages.last?.content)
            #expect(!visible.content.isEmpty && !visible.content.contains(claim))
            #expect(!saved.content.contains(claim))
            #expect(!reread.contains(claim))
            #expect(visible.content == saved.content && saved.content == reread)
            #expect(await fixture.service.requests.isEmpty)
        }
    }
}
