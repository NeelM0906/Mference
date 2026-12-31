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
    static let requestAll = "Create an event at 15:00, add a reminder, create a note and draft an email for Thursday."
    static let names = ["create_event", "add_reminder", "create_note", "draft_mail"]

    nonisolated static func calls() -> [ToolCall] {
        [toolCall("create_event", ["title": "Dentist", "start": "2026-12-10T15:00"], id: "c1"),
         toolCall("add_reminder", ["title": "Buy stamps"], id: "c2"),
         toolCall("create_note", ["title": "Groceries", "text": "Eggs"], id: "c3"),
         toolCall("draft_mail", ["to": "sam@example.com", "subject": "Friday", "body": "Lunch?"], id: "c4")]
    }

    /// The chat as the app builds it, set to `mode`, whose model calls all
    /// four tools in one step and then answers.
    static func chat(_ services: AppServices, mode: ToolPermissionMode,
                     calls: [ToolCall] = calls()) -> (ChatViewModel, ScriptedEngineService) {
        let service = ScriptedEngineService(replies: [.init(content: "", toolCalls: calls),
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

    /// Each stored tool result's mark in the chat's record, in call order.
    static func marks(_ chat: ChatViewModel, _ services: AppServices) throws -> [ToolResultMark?] {
        let id = try #require(chat.selectedID)
        let conversation = try #require(try ConversationStore(container: services.modelContainer).conversation(id: id))
        return conversation.orderedMessages.filter { $0.role == .tool }.map { chat.chatRecords[id]?.toolResult(at: $0.index) }
    }

    @Test func theAppOffersTheChangeToolsOverItsOwnScreens() throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let plugins = services.changeTools(mailTools: false)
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
        chat.draft = Self.requestAll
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
        let receipt = try #require(chat.messages.last?.content)
        #expect(receipt.contains("added the event to Calendar"))
        #expect(receipt.contains("Buy stamps"))
        #expect(receipt.contains("Groceries"))
        #expect(receipt.contains("I didn’t send it"))
    }

    @Test func readOnlyRunsNone() async throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let (chat, service) = Self.chat(services, mode: .readOnly)
        chat.draft = Self.requestAll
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
        // Refused by the mode: none of them worked.
        #expect(try Self.marks(chat, services) == Array(repeating: .failed, count: 4))
    }

    @Test func theOmittedHourNeedsReviewOnlyForTheEvent() async throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let (chat, _) = Self.chat(services, mode: .allowChanges)
        chat.draft = "Create an event, add a reminder, create a note and draft an email for Thursday."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(card.toolName == "create_event" && !card.mayAllowForChat)
        #expect(card.presentation.preview?.contains("2026-12-10T15:00") == true)
        #expect(chat.toolApprovals.answer(card.id, with: .decline))
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        if !chat.toolApprovals.pending.isEmpty {
            Issue.record("Only the proposed event needs a time review")
            chat.stop()
        }
        await chat.waitUntilIdle()
        #expect(try Self.marks(chat, services) == [.declined, .done, .done, .done])
        #expect(apple.calendar.todos.map(\.title) == ["Buy stamps"])
        #expect(try services.notes.notes(in: .all).map(\.title) == ["Groceries"])
        #expect(apple.mail.composer.isOpen && apple.mail.composer.to == "sam@example.com")
        #expect(apple.mail.composer.sendState == .idle)
    }

    @Test func allowChangesRunsThemWithoutAsking() async throws {
        let services = AppServices.preview()
        let apple = try #require(services.apple)
        let (chat, service) = Self.chat(services, mode: .allowChanges)
        chat.draft = Self.requestAll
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

    /// A tool switched Off in Settings › Tools while an answer runs is off
    /// for that answer's later calls too, also in Allow changes.
    @Test func aToolSwitchedOffInSettingsIsOffForTheRunningAnswer() async throws {
        let services = AppServices.preview()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [toolCall("create_note", ["title": "Groceries", "text": "Eggs"], id: "c1")],
                  delay: .milliseconds(400)),
            .init(content: "Done."),
        ])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Note groceries"
        chat.send()
        // The answer has started (its tools are decided) before the switch.
        try await ChatPipelineTests.waitUntil { service.requests.count == 1 }
        services.toolSettings.setSetting(.off, for: "create_note")
        await chat.waitUntilIdle()

        #expect(chat.toolApprovals.pending.isEmpty)
        #expect(try services.notes.notes(in: .all).isEmpty, "the note was created after its tool was switched Off")
    }

    /// A tool already Off is not listed; when the model calls it anyway
    /// (it saw it earlier in the chat), it is told the tool is not
    /// available here and answers, instead of ending cut off.
    @Test func aCallToAToolThatIsOffIsExplainedAndAnswered() async throws {
        let services = AppServices.preview()
        services.toolSettings.setSetting(.off, for: "create_note")
        let call = toolCall("create_note", ["title": "Groceries", "text": "Eggs"], id: "c1")
        let service = ScriptedEngineService(chooser: { turns, _ in
            let told = turns.last?.content?.contains(ChatRunner.toolUnavailableNote(named: "create_note")) == true
            return told ? .init(content: "Notes are switched off for chats, so I did not add it.")
                : .init(content: "", toolCalls: [call])
        })
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Note groceries"
        chat.send()
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        let last = try #require(chat.messages.last)
        #expect(last.content == "Notes are switched off for chats, so I did not add it.")
        #expect(!last.endedWithoutAnswer)
        #expect(try services.notes.notes(in: .all).isEmpty)
        // Said once, however many requests follow.
        let note = ChatRunner.toolUnavailableNote(named: "create_note")
        let sent = try #require(service.requests.last?.turns).compactMap(\.content).joined()
        #expect(sent.components(separatedBy: note).count == 2)
    }

    // MARK: Each result's mark (the row's "Draft ready" / "Open in Mail")

    /// A call that worked is done; one that ran and failed is failed; one
    /// the person declined is declined. No text is matched.
    @Test func eachStoredResultIsMarkedByHowItsCallEnded() async throws {
        let services = AppServices.preview()
        var calls = Self.calls()
        // Ends before it starts: the tool runs and fails.
        calls[0] = toolCall("create_event", ["title": "Dentist", "start": "2026-12-10T15:00",
                                             "end": "2026-12-10T14:00"], id: "c1")
        let (chat, _) = Self.chat(services, mode: .askFirst, calls: calls)
        chat.draft = Self.requestAll
        chat.send()
        while chat.isGenerating {
            try await ChatPipelineTests.waitUntil {
                !chat.isGenerating || chat.toolApprovals.current(for: chat.selectedID) != nil
            }
            guard let request = chat.toolApprovals.current(for: chat.selectedID) else { break }
            _ = chat.toolApprovals.answer(request.id, with: request.toolName == "create_note" ? .decline : .approveOnce)
        }
        await chat.waitUntilIdle()

        #expect(try Self.marks(chat, services) == [.failed, .done, .declined, .done])
        // Saved with the chat.
        let id = try #require(chat.selectedID)
        let saved = try #require(try ConversationStore(container: services.modelContainer).conversation(id: id))
        let restored = try #require(ChatRecord.restored(from: saved.recordJSON, lastIndex: 99))
        let indices = saved.orderedMessages.filter { $0.role == .tool }.map(\.index)
        #expect(indices.map { restored.toolResult(at: $0) } == [.failed, .done, .declined, .done])
    }

    /// Stop while the first question waits: no call ran. A change that
    /// finishes after its answer stopped gets its true mark.
    @Test func stoppedCallsAreNotRunUntilTheyFinishLater() async throws {
        let services = AppServices.preview()
        let (chat, _) = Self.chat(services, mode: .askFirst)
        chat.draft = Self.requestAll
        chat.send()
        try await ChatPipelineTests.waitUntil { chat.toolApprovals.current(for: chat.selectedID) != nil }
        chat.stop()
        await chat.waitUntilIdle()
        #expect(try Self.marks(chat, services) == Array(repeating: .notRun, count: 4))

        let id = try #require(chat.selectedID)
        let presentation = ToolPresentation(title: "Add to Calendar", summary: "Dentist")
        chat.toolFinishedLater(ToolCallResult(call: Self.calls()[0], status: .ran,
                                              outcome: ToolOutcome(content: "Added."), fullContent: "Added.",
                                              presentation: presentation), conversationID: id)
        chat.toolFinishedLater(ToolCallResult(call: Self.calls()[3], status: .ran,
                                              outcome: AppleChangeTools.failure("A draft is already open in Mail."),
                                              fullContent: "A draft is already open in Mail.",
                                              presentation: presentation), conversationID: id)
        #expect(try Self.marks(chat, services) == [.done, .notRun, .notRun, .failed])
        let saved = try #require(try ConversationStore(container: services.modelContainer).conversation(id: id))
        let restored = try #require(ChatRecord.restored(from: saved.recordJSON, lastIndex: 99))
        let first = try #require(saved.orderedMessages.first { $0.role == .tool }).index
        #expect(restored.toolResult(at: first) == .done, "the late mark is saved")
    }

    /// Marks map from every way a call ends.
    @Test func everyCallStatusHasAMark() {
        func mark(_ status: ToolCallStatus, failedStep: Bool = false) -> ToolResultMark {
            let outcome = failedStep ? AppleChangeTools.failure("No.") : ToolOutcome(content: "Yes.")
            return ToolResultMark(ToolCallResult(call: Self.calls()[0], status: status, outcome: outcome,
                                                 fullContent: outcome.content,
                                                 presentation: ToolPresentation(title: "T", summary: "S")))
        }
        #expect(mark(.ran) == .done)
        #expect(mark(.ran, failedStep: true) == .failed)
        for status in [ToolCallStatus.timedOut, .badArguments, .unknownTool, .refused] { #expect(mark(status) == .failed) }
        #expect(mark(.declined) == .declined)
        for status in [ToolCallStatus.cancelled, .closed, .withdrawn, .stillRunning, .answeredByHook] {
            #expect(mark(status) == .notRun)
        }
    }

    /// Marks go with deleted messages, past a restore's last message, and
    /// an old record without them reads as none.
    @Test func marksFollowTheStoredMessages() throws {
        var record = ChatRecord()
        record.markToolResult(.done, at: 2)
        record.markToolResult(.failed, at: 5, started: false)
        let decoded = try JSONDecoder().decode(ChatRecord.self, from: try #require(record.saved))
        #expect(decoded.toolResult(at: 2) == .done && decoded.toolResult(at: 5) == .failed)
        #expect(!decoded.wasRefused(at: 2) && decoded.wasRefused(at: 5))

        let restored = try #require(ChatRecord.restored(from: record.saved, lastIndex: 4))
        #expect(restored.toolResult(at: 2) == .done && restored.toolResult(at: 5) == nil)
        #expect(!restored.wasRefused(at: 5))

        record.rewind(from: 3)
        #expect(record.toolResult(at: 2) == .done && record.toolResult(at: 5) == nil)
        #expect(!record.wasRefused(at: 5))
        // The place can be taken by another call.
        record.markToolResult(.failed, at: 5, started: false)
        record.markToolResult(.done, at: 5)
        #expect(!record.wasRefused(at: 5))

        let old = try JSONEncoder().encode(ChatRecord())
        #expect(!String(decoding: old, as: UTF8.self).contains("toolResults"), "nothing new in records without marks")
        #expect(try JSONDecoder().decode(ChatRecord.self, from: old).toolResult(at: 0) == nil)
    }
}
