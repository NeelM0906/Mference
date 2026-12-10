import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// The app's change tools (harness D1) as `AppRuntime` registers them:
/// `AppServices.changeTools` over the preview services' in-memory Calendar,
/// Notes and Mail, asked through the app's one `ToolApprovals`. Ask first
/// asks before each, Read only runs none, Allow changes runs them, and a
/// mail is only ever a draft. No real Calendar, Reminders, Notes or Mail.
@MainActor
@Suite struct ChatChangeToolsTests {
    static let names = ["create_event", "add_reminder", "create_note", "draft_mail"]

    nonisolated static func calls() -> [ToolCall] {
        [toolCall("create_event", ["title": "Dentist", "start": "2026-12-10T15:00"], id: "c1"),
         toolCall("add_reminder", ["title": "Buy stamps"], id: "c2"),
         toolCall("create_note", ["title": "Groceries", "text": "Eggs"], id: "c3"),
         toolCall("draft_mail", ["to": "sam@example.com", "subject": "Friday", "body": "Lunch?"], id: "c4")]
    }

    /// The chat as the app builds it, set to `mode`, whose model calls all
    /// four tools in one step and then answers.
    static func chat(_ services: AppServices, mode: ToolPermissionMode) -> (ChatViewModel, ScriptedEngineService) {
        let service = ScriptedEngineService(replies: [.init(content: "", toolCalls: calls()),
                                                      .init(content: "Done.")])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(mode)
        return (chat, service)
    }

    /// The tool messages the model read back, in call order.
    static func toolResults(_ service: ScriptedEngineService) throws -> [String] {
        try #require(service.requests.count == 2)
        return service.requests[1].turns.filter { $0.role == .tool }.map { $0.content ?? "" }
    }

    @Test func theAppOffersTheChangeToolsOverItsOwnScreens() throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let plugins = services.changeTools
        #expect(plugins.map(\.id) == ["calendar", "notes", "mail"])
        // Calendar also finds, edits and deletes events (deleting always asks).
        #expect(plugins.flatMap(\.tools).map(\.name) == ["find_events", "create_event", "edit_event", "delete_event",
                                                          "add_reminder", "create_note", "draft_mail"])
        #expect(plugins.flatMap(\.tools).map(\.effect)
            == [.reads, .changes, .changes, .deletes, .changes, .changes, .changes])
        // The same models the Calendar, Notes and Mail screens show.
        let calendar = try #require(plugins[0] as? CalendarChangePlugin).calendar
        let notes = try #require(plugins[1] as? NoteChangePlugin).notes
        let composer = try #require(plugins[2] as? MailDraftPlugin).composer
        let sameCalendar = calendar === apple.calendar
        let sameNotes = notes === services.notes
        let sameComposer = composer === apple.mail.composer
        #expect(sameCalendar && sameNotes && sameComposer)

        let (chat, _) = Self.chat(services, mode: .askFirst)
        let listed = Set(chat.settingsRegistry().plugins.flatMap(\.tools).map(\.name))
        #expect(listed.isSuperset(of: Self.names))
    }

    @Test func askFirstAsksBeforeEachChange() async throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let (chat, service) = Self.chat(services, mode: .askFirst)
        chat.draft = "Plan Thursday"
        chat.send()
        var asked: [String] = []
        for _ in Self.names {
            try await ChatPipelineTests.waitUntil { chat.toolApprovals.current(for: chat.selectedID) != nil }
            let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
            asked.append(request.toolName)
            if asked.count == 1 {
                // Nothing changes before the person answers.
                #expect(apple.calendar.todos.isEmpty && !apple.mail.composer.isOpen)
                #expect(try services.notes.notes(in: .all).isEmpty)
            }
            #expect(chat.toolApprovals.answer(request.id, with: .approveOnce))
        }
        await chat.waitUntilIdle()

        #expect(asked.sorted() == Self.names.sorted())
        #expect(chat.errorMessage == nil)
        let results = try Self.toolResults(service)
        #expect(results.count == 4)
        #expect(results.contains { $0.hasPrefix("Added \u{201C}Dentist\u{201D} to Calendar") }, "\(results)")
        #expect(apple.calendar.todos.map(\.title) == ["Buy stamps"])
        #expect(try services.notes.notes(in: .all).map(\.title) == ["Groceries"])
        #expect(apple.mail.composer.isOpen && apple.mail.composer.subject == "Friday")
        #expect(apple.mail.composer.sendState == .idle, "a draft, never sent")
        #expect(chat.messages.last?.content == "Done.")
    }

    @Test func readOnlyRunsNone() async throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let (chat, service) = Self.chat(services, mode: .readOnly)
        chat.draft = "Plan Thursday"
        chat.send()
        await chat.waitUntilIdle()

        #expect(chat.toolApprovals.pending.isEmpty)
        let results = try Self.toolResults(service)
        #expect(results.count == 4)
        #expect(results.allSatisfy { $0.contains("set to Read only") }, "\(results)")
        #expect(apple.calendar.todos.isEmpty)
        #expect(try services.notes.notes(in: .all).isEmpty)
        #expect(!apple.mail.composer.isOpen)
        #expect(!results.contains { $0.contains("Added") })
    }

    @Test func allowChangesRunsThemWithoutAsking() async throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let (chat, service) = Self.chat(services, mode: .allowChanges)
        chat.draft = "Plan Thursday"
        chat.send()
        try await ChatPipelineTests.waitUntil {
            !chat.isGenerating || chat.toolApprovals.current(for: chat.selectedID) != nil
        }
        let asked = chat.toolApprovals.current(for: chat.selectedID)
        #expect(asked == nil, "Allow changes runs changes without asking")
        if asked != nil { chat.stop() }
        await chat.waitUntilIdle()

        let results = try Self.toolResults(service)
        #expect(results.count == 4)
        #expect(results.contains { $0.hasPrefix("Added \u{201C}Dentist\u{201D} to Calendar") }, "\(results)")
        #expect(apple.calendar.todos.map(\.title) == ["Buy stamps"])
        #expect(try services.notes.notes(in: .all).map(\.title) == ["Groceries"])
        #expect(apple.mail.composer.isOpen && apple.mail.composer.sendState == .idle)
    }
}
