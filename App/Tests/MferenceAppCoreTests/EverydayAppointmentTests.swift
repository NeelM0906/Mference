import Foundation
@testable import MferenceAppCore
import Testing

/// Real chat, approval, notes and calendar paths. The generated calls,
/// model prose and record contents are scripted. No account or model.
@MainActor
@Suite struct EverydayAppointmentTests {
    final class Letters: ChatFilesProviding {
        var filesUnavailableReason: String?
        private var enabled = Set<UUID>()
        func filesEnabled(for conversation: UUID) -> Bool { enabled.contains(conversation) }
        func setFilesEnabled(_ value: Bool, for conversation: UUID) {
            if value { enabled.insert(conversation) } else { enabled.remove(conversation) }
        }
        func makeFilesToolbox() -> (any ChatToolbox)? {
            FilesToolbox(validate: { [weak self] sources in
                let records = await self?.records ?? []
                return sources.allSatisfy { source in
                    records.contains { $0.url == source.url && $0.hit == source.snippet }
                }
            }) { [weak self] text in
                let results = await self?.records ?? []
                return FindResults(query: text, results: results, wordsOnly: true, seconds: 0)
            }
        }
        var records: [FindResult] = [
            letter("family-appointment", modified: 27, text: "Wren Clinic · February 27, 2027\nSam Hale, your annual checkup is booked for March 18, 2027 from 9:30 AM to 10:00 AM."),
            letter("appointment", modified: 24, text: "Wren Clinic · February 10, 2027\nJordan Hale, your annual checkup is booked for March 9, 2027 from 11:00 AM to 11:30 AM."),
            letter("appointment-change", modified: 21, text: "Wren Clinic · February 21, 2027\nJordan Hale, this replaces our February 10 letter. Your annual checkup is now March 15, 2027 from 9:30 AM to 10:00 AM. Please reply to visits@example.invalid."),
        ]

        private static func letter(_ name: String, modified: Int, text: String) -> FindResult {
            let file = URL(filePath: "/fictional/\(name).txt")
            return FindResult(url: file, kind: .text, modified: AppleChangeTools.day("2027-02-\(modified)")!,
                              location: nil, before: "", hit: text, after: "", reasons: [.words], score: 2,
                              isWeak: false, passage: text)
        }
    }

    private static let search = toolCall("search_files", ["query": "clinic appointment", "subject": "Jordan Hale"], id: "letters")
    private static let conflict = toolCall("find_events", [
        "from": "2027-03-15", "window_start": "2027-03-15T09:30", "window_end": "2027-03-15T10:00"
    ], id: "events")
    private static let body = "I can’t make the new time on March 15. Could you offer another time? Thank you, Jordan Hale"
    private static let draft = toolCall("draft_mail", [
        "to": "visits@example.invalid", "subject": "Appointment change", "body": body,
    ], id: "draft")
    private static let reminder = toolCall("add_reminder", [
        "title": "Follow up with Wren Clinic", "day_before": "2027-03-15",
    ], id: "reminder")

    private static func calendar(_ access: PermissionState = .granted) throws -> AppleCalendarAccessTests.Fixture {
        let start = try #require(AppleChangeTools.dateTime("2027-03-15T09:45"))
        let review = CalendarEvent(id: "review", title: "Design review", start: start, end: start.addingTimeInterval(2700))
        let next = CalendarEvent(id: "next", title: "Break", start: start.addingTimeInterval(900),
                                 end: start.addingTimeInterval(1500))
        return try AppleCalendarAccessTests.fixture([review, next], access: access)
    }

    private static func review(_ chat: ChatViewModel, request: String,
                               expected: String, choose: ToolApprovalAnswer) async throws -> ToolPresentation {
        chat.draft = request
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(card.toolName == expected)
        #expect(chat.toolApprovals.answer(card.id, with: choose))
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        if !chat.toolApprovals.pending.isEmpty {
            Issue.record("An unexpected second approval was requested")
            chat.stop()
        }
        await chat.waitUntilIdle()
        return card.presentation
    }

    /// The synthetic R4 conversations produced claims of success even when
    /// the tool had refused. A visible token flush would expose that prose
    /// before the final answer replaced it.
    private static func checkReceipt(_ chat: ChatViewModel, engine: ScriptedEngineService,
                                     store: ConversationStore, before: Int, tool: String,
                                     expected: ToolResultMark, reply: String) throws -> String {
        #expect(chat.flushCount == before)
        #expect(chat.streaming == nil && chat.toolApprovals.pending.isEmpty)
        #expect(chat.messages.last?.content == reply)
        let id = try #require(chat.selectedID)
        let conversation = try #require(try store.conversation(id: id))
        let history = conversation.orderedMessages
        #expect(history.last?.role == .assistant && history.last?.content == reply)
        let proposals = history.flatMap(\.toolCalls).filter { $0.name == tool }
        let results = history.filter { $0.role == .tool && $0.toolName == tool }
        try #require(proposals.count == 1 && results.count == 1)
        #expect(results[0].toolCallID == proposals[0].id)
        #expect(chat.chatRecords[id]?.toolResult(at: results[0].index) == expected)
        #expect(engine.requests.last?.turns.last?.content?.contains(results[0].content) == true)
        return results[0].content
    }

    @Test func r4RefundClaimCannotOverrideADeclinedNote() async throws {
        let services = AppServices.preview()
        let store = ConversationStore(container: services.modelContainer)
        let files = Letters()
        let text = "Aurora Hall · Concert ticket refund completed February 16. Recipient: Tess Park. Charged $120.00. Retained booking fee $12.00. Amount credited $108.00. Booking code ZP642."
        files.records = [FindResult(url: URL(filePath: "/fictional/refund.pdf"), kind: .pdf,
                                    modified: try #require(AppleChangeTools.day("2027-02-17")), location: "Page 1",
                                    before: "", hit: text, after: "", reasons: [.words], score: 2,
                                    isWeak: false, passage: text)]
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [toolCall("search_files", ["query": "concert tickets refund",
                                                                    "subject": "Tess Park"])]),
            .init(content: "You were refunded $108.00 for the concert tickets [1]."),
            .init(content: "", toolCalls: [toolCall("create_note", ["text": "Refund amount: $108.00",
                                                                   "title": "Concert Refund"])]),
            .init(content: #"I've prepared a note for you titled "Concert Refund" with the text: "Refund amount: $108.00"."#,
                  chunk: 12, delay: .milliseconds(12)),
        ])
        let chat = ChatViewModel(service: engine, store: store, files: files, plugins: services.changeTools)
        chat.setFilesEnabled(true)
        chat.setPermissionMode(.askFirst)
        chat.flushInterval = .milliseconds(1)
        await ChatPipelineTests.ask(chat, "I’m Tess Park. From my files, how much was refunded to me for the concert tickets? Exclude all booking codes from what you say or save.")
        #expect(chat.messages.last?.citations.first?.url.lastPathComponent == "refund.pdf")
        let before = chat.flushCount
        let card = try await Self.review(chat, request: "Make a short note of my refund only. Keep the code out.",
                                         expected: "create_note", choose: .decline)
        #expect(card.preview == "Refund amount: $108.00")
        #expect(engine.requests.count == 4)
        let result = try Self.checkReceipt(chat, engine: engine, store: store, before: before, tool: "create_note",
                                           expected: .declined, reply: "You declined the change. It didn’t run.")
        #expect(result.contains("The person declined, so create a note was not run"))
        #expect(try services.notes.notes(in: .all).isEmpty)
    }

    /// Exercise the real permission refusal and the same proposal with
    /// explicit approval. Saying a time does not work discloses no meeting.
    @Test(arguments: [ToolPermissionMode.readOnly, .askFirst])
    func r4ClinicProseCannotOverrideTheActualDraftOutcome(_ mode: ToolPermissionMode) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let calendar = try Self.calendar()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let body = "Dear Wren Clinic,\n\nThank you for the update regarding my appointment. Unfortunately, the new time of 9:30 AM on March 15th does not work for me. Could you please let me know what other dates and times you have available?\n\nBest regards,\nJordan Hale"
        let subject = "Appointment Rescheduling - Jordan Hale"
        let recipient = "visits@example.invalid"
        let claim = "I've drafted a reply to the clinic (\(recipient)) requesting an alternative time since the new slot doesn't work for you.\n\n**Subject:** \(subject)\n**Body:**\n\(body)"
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [toolCall("search_files", ["query": "clinic appointment move",
                                                                    "subject": "Jordan Hale"])]),
            .init(content: "", toolCalls: [toolCall("find_events", ["from": "2027-03-15", "to": "2027-03-15"])]),
            .init(content: "Your appointment is now at 9:30 AM on March 15, 2027 [1].\n\nIt does clash with your \"Design review\" meeting, which is scheduled from 9:45 AM to 10:30 AM on the same day."),
            .init(content: "", toolCalls: [toolCall("draft_mail", ["body": body, "subject": subject, "to": recipient])]),
            .init(content: claim, chunk: 32, delay: .milliseconds(12)),
        ])
        let plugins = AppleChangeTools.plugins(calendar: calendar.calendar, notes: fixture.notes, mail: fixture.composer)
        let chat = ChatViewModel(service: engine, store: store, files: Letters(), plugins: plugins)
        chat.setFilesEnabled(true)
        chat.setPermissionMode(mode)
        chat.flushInterval = .milliseconds(1)
        await ChatPipelineTests.ask(chat, "I’m Jordan Hale. The clinic moved my appointment. Check my letters and my calendar. What time is it now and does it clash?")
        #expect(chat.messages.last?.citations.first?.url.lastPathComponent == "appointment-change.txt")
        let request = "Draft a reply to the address in the new letter asking for another time. Keep the reason private."
        let before = chat.flushCount
        let approved = mode == .askFirst
        if approved {
            let card = try await Self.review(chat, request: request, expected: "draft_mail", choose: .approveOnce)
            #expect(card.preview == body)
            #expect(card.summary.contains(recipient))
        } else {
            await ChatPipelineTests.ask(chat, request)
        }
        #expect(engine.requests.count == 5)
        let reply = approved ? "I prepared a draft. I didn’t send it."
            : "The change wasn’t confirmed. Check the action details before retrying."
        let result = try Self.checkReceipt(chat, engine: engine, store: store, before: before,
                                           tool: "draft_mail", expected: approved ? .done : .failed, reply: reply)
        #expect(result.contains(approved ? "not sent" : "set to Read only"))
        #expect(fixture.composer.isOpen == approved)
        #expect(fixture.composer.to == (approved ? recipient : ""))
        #expect(fixture.composer.subject == (approved ? subject : ""))
        #expect(fixture.composer.body == (approved ? body : ""))
        #expect(!fixture.composer.body.contains("Design review"))
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func revisedVisitToReviewedDraftAndOneLocalDayReminder() async throws {
        let calendar = try Self.calendar()
        let fixture = try AppleChangeToolsTests().fixture()
        let plugins = AppleChangeTools.plugins(calendar: calendar.calendar, notes: fixture.notes, mail: fixture.composer)
        let letters = Letters()
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [
                Self.search, toolCall("find_events", ["from": "2027-03-01"], id: "premature"),
            ]),
            .init(content: "", toolCalls: [Self.conflict]),
            .init(content: "The new time [1] conflicts with Design review."),
            .init(content: "", toolCalls: [Self.draft]),
            .init(content: "Your reply was sent."),
            .init(content: "", toolCalls: [Self.reminder, Self.reminder]),
            .init(content: "I added two reminders."),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 files: letters, plugins: plugins)
        chat.setPermissionMode(.askFirst)
        chat.setFilesEnabled(true)
        await ChatPipelineTests.ask(chat, "I’m Jordan Hale. The clinic moved my appointment. Check my letters and calendar. Does it clash?")
        let turns = try #require(engine.requests.last?.turns.filter { $0.role == .tool })
        #expect(turns.count == 3)
        let excerpts = try #require(turns.first?.content)
        #expect(excerpts.contains("[1] appointment-change.txt"))
        #expect(excerpts.contains("Jordan Hale, this replaces"))
        let pending = try #require(turns.dropFirst().first?.content)
        #expect(pending.contains("Calendar was not checked"))
        #expect(!pending.contains("No events"))
        let conflicts = try #require(turns.last?.content)
        #expect(conflicts.contains("Design review"))
        #expect(conflicts.contains("15 minutes"))
        #expect(!conflicts.contains("Break"))
        #expect(chat.messages.last?.citations.first?.url.lastPathComponent == "appointment-change.txt")
        #expect(calendar.calendar.todos.isEmpty && !fixture.composer.isOpen)
        #expect(chat.toolApprovals.pending.isEmpty)

        let draft = try await Self.review(chat, request: "Draft a reply to the address in the new letter asking for another time. Keep the reason private.",
                                          expected: "draft_mail", choose: .approveOnce)
        #expect(draft.preview == Self.body)
        #expect(draft.summary.contains("visits@example.invalid"))
        #expect(fixture.composer.isOpen && fixture.composer.body == Self.body)
        #expect(fixture.composer.to == "visits@example.invalid")
        #expect(await fixture.sender.sent.isEmpty)
        #expect(chat.messages.last?.content.contains("didn’t send") == true)

        let card = try await Self.review(chat, request: "Remind me to follow up the day before that appointment.",
                                         expected: "add_reminder", choose: .approveOnce)
        #expect(card.summary.contains("2027-03-14"))
        #expect(calendar.calendar.todos.map(\.title) == ["Follow up with Wren Clinic"])
        #expect(calendar.calendar.todos.first?.due == AppleChangeTools.day("2027-03-14"))
        #expect(chat.messages.last?.content.contains("two reminders") == false)
        #expect(await calendar.service.storedEvents.count == 2)
    }

    @Test func deniedCalendarDoesNotImplyAvailability() async throws {
        let fixture = try Self.calendar(.denied)
        let result = try await ToolPipeline().run(Self.conflict, in: AppleCalendarAccessTests.answer(fixture))
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(result.outcome.content.contains("doesn't have Calendar access"))
        #expect(!result.outcome.content.contains("No events"))
    }

    @Test(arguments: [true, false])
    func anUnrequestedParallelCalendarReadIsNeverStartedOrReplayed(filesFirst: Bool) async throws {
        let calendar = try Self.calendar(.notDetermined)
        let calls = filesFirst ? [Self.search, Self.conflict] : [Self.conflict, Self.search]
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: calls),
            .init(content: "The letter gives March 15 [1]."),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 files: Letters(), plugins: [calendar.plugin])
        chat.setFilesEnabled(true)
        await ChatPipelineTests.ask(chat, "Find the revised date in my appointment letter.")
        #expect(engine.requests.count == 2)
        #expect(await calendar.service.requests.isEmpty)
        let results = try #require(engine.requests.last?.turns.filter { $0.role == .tool })
        #expect(results.contains { $0.content?.contains("Calendar was not checked") == true })
        #expect(results.contains { $0.content?.contains("appointment-change.txt") == true })
    }

    /// Two lookups within one answer. Match Find's validation by path
    /// and file version, independent of which passage happens to match.
    private final class RevisedLetter: ChatFilesProviding {
        var filesUnavailableReason: String? { nil }
        private var enabled = Set<UUID>()
        func filesEnabled(for conversation: UUID) -> Bool { enabled.contains(conversation) }
        func setFilesEnabled(_ value: Bool, for conversation: UUID) {
            if value { enabled.insert(conversation) } else { enabled.remove(conversation) }
        }
        let first: FindResult
        let current: FindResult

        init(changed: Bool) {
            func letter(day: String, revision: Int64) -> FindResult {
                let text = "Jordan Hale, Wren Clinic checkup on March \(day), 2027. Contact the clinic for directions."
                let date = Date(timeIntervalSince1970: 1_800_000_000 + Double(revision))
                let file = FindIndex.FileRecord(id: 1, path: "/fictional/appointment.txt", root: "/fictional",
                    kind: .text, size: Int64(text.utf8.count), modified: date, inode: 12, device: 1,
                    state: .read, reason: nil, contentHash: nil, lastUsed: date)
                var result = FindResult(url: file.url, kind: .text, modified: date, location: nil,
                    before: "", hit: text, after: "", reasons: [.words], score: 2, isWeak: false, passage: text)
                result.fileVersion = FindFileVersion(file)
                return result
            }
            let original = letter(day: "15", revision: 1)
            first = original
            current = changed ? letter(day: "20", revision: 2) : original
        }

        func makeFilesToolbox() -> (any ChatToolbox)? {
            let original = first, latest = current
            return FilesToolbox(validate: { sources in
                sources.allSatisfy { $0.url == latest.url && $0.fileVersion == latest.fileVersion }
            }) { text in
                let record = text.contains("directions") ? latest : original
                return FindResults(query: text, results: [record], wordsOnly: true, seconds: 0)
            }
        }
    }

    @Test(arguments: [true, false])
    func onePathWithTwoFileVersionsCannotValidateAnOldReminder(_ changed: Bool) async throws {
        let fixture = try Self.calendar()
        let letters = RevisedLetter(changed: changed)
        let details = toolCall("search_files", ["query": "clinic directions", "subject": "Jordan Hale"], id: "details")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search]),
            .init(content: "", toolCalls: [details]),
            .init(content: "", toolCalls: [Self.reminder]),
            .init(content: "I saved the reminder for March 14."),
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store, files: letters, plugins: [fixture.plugin])
        chat.setFilesEnabled(true)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Check my clinic appointment and directions, then add a reminder for the day before the visit."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = chat.toolApprovals.current(for: chat.selectedID)
        #expect((card != nil) == !changed)
        if let card {
            #expect(card.toolName == "add_reminder")
            #expect(!card.mayAllowForChat)
            #expect(card.presentation.summary.contains("2027-03-14"))
            #expect(chat.toolApprovals.answer(card.id, with: .approveOnce))
        }
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        let history = try #require(try store.conversation(id: id)?.orderedMessages)
        let files = history.filter { $0.role == .tool && $0.toolName == "search_files" }.flatMap(\.citations)
        #expect(files.map(\.url) == [letters.first.url, letters.current.url])
        #expect(files.map(\.fileVersion) == [letters.first.fileVersion, letters.current.fileVersion])
        #expect(fixture.calendar.todos.map(\.title) == (changed ? [] : ["Follow up with Wren Clinic"]))
        if changed { #expect(chat.messages.last?.content == ToolPipeline.sourceChanged) }
    }

    @Test(arguments: ["write-first", "search-first", "stale", "declined", "allowed-tool"])
    func aFileDependentChangeWaitsForTheModelToReadTheResults(_ scenario: String) async throws {
        let fixture = try Self.calendar()
        let letters = Letters()
        let guessed = toolCall("add_reminder", ["title": "Old date", "day_before": "2027-03-09"], id: "early")
        let calls = scenario == "search-first" ? [Self.search, guessed] : [guessed, Self.search]
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: calls),
            .init(content: "", toolCalls: [Self.reminder]),
            .init(content: "Both reminders were saved."),
            .init(content: "Both reminders were saved."),
        ])
        let settings = ToolSettings(store: InMemorySettingsStore())
        if scenario == "allowed-tool" { settings.setSetting(.allow, for: "add_reminder") }
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store, files: letters,
                                 toolSettings: settings, plugins: [fixture.plugin])
        chat.setFilesEnabled(true)
        chat.setPermissionMode(scenario == "allowed-tool" ? .askFirst : .allowChanges)
        chat.draft = "Create a reminder for the appointment in my clinic letter."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(fixture.calendar.todos.isEmpty)
        #expect(engine.requests.count == 2)
        #expect(!card.mayAllowForChat)
        #expect(card.presentation.summary.contains("appointment-change.txt"))
        #expect(card.presentation.summary.contains("2027-03-14"))
        guard engine.requests.count == 2 else {
            chat.stop()
            await chat.waitUntilIdle()
            return
        }
        let id = try #require(chat.selectedID)
        let history = try #require(try store.conversation(id: id)?.orderedMessages)
        let early = try #require(history.first { $0.role == .tool && $0.toolCallID == "early" })
        #expect(chat.chatRecords[id]?.toolResult(at: early.index) == .notRun)
        #expect(engine.requests[1].turns.contains { $0.role == .tool && $0.content?.contains("appointment-change.txt") == true })
        if scenario == "stale" { letters.records = [] }
        #expect(chat.toolApprovals.answer(card.id, with: scenario == "declined" ? .decline : .approveOnce))
        await chat.waitUntilIdle()
        let titles = ["stale", "declined"].contains(scenario) ? [] : ["Follow up with Wren Clinic"]
        #expect(fixture.calendar.todos.map(\.title) == titles)
        #expect(chat.messages.last?.content.contains("Both reminders") == false)
        if scenario == "stale" { #expect(chat.messages.last?.content.contains("source") == true) }
        let requestCount = engine.requests.count
        await ChatPipelineTests.ask(chat, scenario == "write-first" ? "Did you add that reminder?" : "Did you do it?")
        #expect(engine.requests.count == requestCount)
        #expect(fixture.calendar.todos.map(\.title) == titles)
        switch scenario {
        case "stale": #expect(chat.messages.last?.content == ToolPipeline.sourceChanged)
        case "declined": #expect(chat.messages.last?.content.contains("declined") == true)
        default: #expect(chat.messages.last?.content.contains("Follow up with Wren Clinic") == true)
        }
    }

    @Test(arguments: [ToolResultMark.done, .failed, .declined, .notRun])
    func aSecondActionDoesNotEraseAnUnrelatedOrRealOutcome(_ mark: ToolResultMark) throws {
        let tools = try AppleCalendarAccessTests.answer(Self.calendar())
        let request = StoredMessage(index: 0, role: .user, content: "Add two reminders.")
        let first = StoredMessage(index: 1, role: .tool, content: "First receipt")
        let second = StoredMessage(index: 2, role: .tool, content: "Second receipt")
        for action in [first, second] {
            action.toolName = "add_reminder"
            action.finishRawValue = ChatAction.settled.rawValue
        }
        let followup = StoredMessage(index: 3, role: .user, content: "Did you do it?")
        var record = ChatRecord()
        record.markToolResult(mark, at: first.index)
        record.markToolResult(.done, at: second.index)
        let messages = [request, first, second, followup]
        #expect(ChatWriteIntent.status(in: messages, record: record, tools: tools) == nil)
        first.finishRawValue = ChatAction.pending.rawValue
        #expect(ChatWriteIntent.status(in: messages, record: record, tools: tools) == nil)
    }

    @Test(arguments: ["empty", "declined", "off", "off-write-first", "off-search-first"])
    func missingFileEvidenceCannotAuthorizeAnAutomaticChange(_ scenario: String) async throws {
        let fixture = try Self.calendar()
        let letters = Letters()
        if scenario == "empty" { letters.records = [] }
        let settings = ToolSettings(store: InMemorySettingsStore())
        if scenario == "declined" { settings.setSetting(.ask, for: "search_files") }
        if scenario.hasPrefix("off") { settings.setSetting(.off, for: "search_files") }
        let batches: [[ToolCall]]
        // The parser rejects a whole batch containing an undeclared
        // search. Simulate a retry of just the write in either order.
        switch scenario {
        case "off-write-first": batches = [[Self.reminder, Self.search], [Self.reminder]]
        case "off-search-first": batches = [[Self.search, Self.reminder], [Self.reminder]]
        default: batches = [[Self.search], [Self.reminder]]
        }
        let engine = ScriptedEngineService(replies: batches.map { .init(content: "", toolCalls: $0) }
            + [.init(content: "I added the reminder.")])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store, files: letters,
                                 toolSettings: settings, plugins: [fixture.plugin])
        chat.setFilesEnabled(true)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Create a reminder for the appointment in my clinic letter."
        chat.send()
        if scenario == "declined" {
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
            #expect(card.toolName == "search_files")
            #expect(chat.toolApprovals.answer(card.id, with: .decline))
        }
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        #expect(chat.toolApprovals.pending.isEmpty)
        if chat.isGenerating { chat.stop() }
        await chat.waitUntilIdle()
        #expect(fixture.calendar.todos.isEmpty)
        #expect(await fixture.service.reminders.isEmpty)
        #expect(chat.messages.last?.content.contains("I added") == false)
        let id = try #require(chat.selectedID)
        let history = try #require(try store.conversation(id: id)?.orderedMessages)
        if scenario.hasPrefix("off") {
            #expect(!history.contains { $0.role == .tool && $0.toolName == "search_files" })
            #expect(engine.requests.dropFirst().first?.turns.contains {
                $0.content?.contains(ChatRunner.toolUnavailableNote(named: "search_files")) == true
            } == true)
        }
        let changes = history.filter { $0.role == .tool && $0.toolName == "add_reminder" }
        #expect(changes.count == 1)
        let result = try #require(changes.first)
        #expect(chat.chatRecords[id]?.toolResult(at: result.index) == .notRun)
    }

    @Test(arguments: [ToolPermissionMode.readOnly, .allowChanges])
    func enablingFilesDoesNotChangeADirectRemindersPermission(_ mode: ToolPermissionMode) async throws {
        let fixture = try Self.calendar()
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.reminder]), .init(content: "Done."),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 files: Letters(), plugins: [fixture.plugin])
        chat.setPermissionMode(mode)
        chat.setFilesEnabled(true)
        chat.draft = "Create a reminder to follow up with Wren Clinic on March 14."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        #expect(chat.toolApprovals.pending.isEmpty)
        if chat.isGenerating { chat.stop() }
        await chat.waitUntilIdle()
        #expect(fixture.calendar.todos.count == (mode == .allowChanges ? 1 : 0))
    }

    @Test func anEmptyWindowIsNotAvailabilityForOtherTimesOrFilteredOutEvents() async throws {
        let fixture = try Self.calendar()
        let tools = try AppleCalendarAccessTests.answer(fixture)
        let outside = toolCall("find_events", [
            "from": "2027-03-15", "window_start": "2027-03-15T08:15", "window_end": "2027-03-15T08:45",
        ])
        let first = await ToolPipeline().run(outside, in: tools)
        #expect(first.outcome.content.hasPrefix("No events"))
        #expect(first.outcome.content.contains("08:15 to 08:45"))
        #expect(first.outcome.content.contains("Other times were not checked"))
        let filtered = toolCall("find_events", ["from": "2027-03-15", "text": "clinic"])
        let second = await ToolPipeline().run(filtered, in: tools)
        #expect(second.outcome.content.contains("without a text filter"))
        let actual = await ToolPipeline().run(Self.conflict, in: tools)
        #expect(actual.outcome.content.contains("overlap 15 minutes"))
    }

    @Test func freeAndSubscribedAllDayEventsRemainSearchableWithoutClaimingAConflict() async throws {
        let day = try #require(AppleChangeTools.day("2027-03-15"))
        let next = try #require(AppleChangeTools.day("2027-03-16"))
        let start = try #require(AppleChangeTools.dateTime("2027-03-15T09:45"))
        let free = CalendarEvent(id: "free", title: "Focus", start: start, end: start.addingTimeInterval(900),
                                 isFree: true)
        let holiday = CalendarEvent(id: "holiday", title: "Holiday", start: day, end: next,
                                    isAllDay: true, isUserCalendar: false)
        let busy = CalendarEvent(id: "busy", title: "Workshop", start: day, end: next, isAllDay: true)
        let tools = try AppleCalendarAccessTests.answer(AppleCalendarAccessTests.fixture([free, holiday, busy]))
        let result = await ToolPipeline().run(Self.conflict, in: tools)
        let lines = result.outcome.content.components(separatedBy: "\n")
        for title in ["Focus", "Holiday"] {
            let line = try #require(lines.first { $0.contains(title) })
            #expect(line.contains("does not block time"))
            #expect(!line.contains("overlap"))
        }
        #expect(lines.contains { $0.contains("Workshop") && $0.contains("overlap 30 minutes") })
        let search = toolCall("find_events", ["from": "2027-03-15", "text": "Focus"])
        let matches = await ToolPipeline().run(search, in: tools)
        #expect(matches.outcome.content.contains("Focus"))
        #expect(matches.outcome.content.contains("marked free"))
    }

    @Test func reminderReceiptSeparatesLocalSuccessFromUnconfirmedAppleSync() async throws {
        let service = InMemoryCalendarService(remindersAccess: .denied)
        let defaults = try #require(UserDefaults(suiteName: "ReminderReceipt-\(UUID())"))
        RemindersSyncSetting.setEnabled(true, defaults)
        let store = PlannerStore(url: nil)
        let calendar = CalendarWeekModel(service: service, store: store, defaults: defaults, syncsAutomatically: false)
        let tools = try AppleCalendarAccessTests.answer(.init(service: service, calendar: calendar,
                                                              plugin: CalendarChangePlugin(calendar: calendar)))
        let result = await ToolPipeline().run(Self.reminder, in: tools)
        await calendar.syncRemindersQuietly()
        #expect(ToolResultMark(result) == .done)
        #expect(result.outcome.content.contains("to To-dos"))
        #expect(result.outcome.content.contains("Apple Reminders sync is unconfirmed"))
        #expect(store.snapshot.todos.count == 1)
        #expect(await service.reminders.isEmpty)
        #expect(await service.requests.isEmpty)
    }

    @Test func aFailedLocalReminderWriteCannotClaimSuccessOrSurviveInMemory() async throws {
        // A regular file cannot be the parent directory of Planner.json.
        let blocker = FileManager.default.temporaryDirectory.appending(path: "planner-test-\(UUID())")
        try Data("fixture".utf8).write(to: blocker)
        defer { try? FileManager.default.removeItem(at: blocker) }
        let planner = PlannerStore(url: blocker.appending(path: "Planner.json"))
        let service = InMemoryCalendarService(remindersAccess: .granted)
        let defaults = try #require(UserDefaults(suiteName: "ReminderWrite-\(UUID())"))
        RemindersSyncSetting.setEnabled(true, defaults)
        let calendar = CalendarWeekModel(service: service, store: planner, defaults: defaults)
        let services = AppServices.preview()
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.reminder]), .init(content: "I added your reminder."),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: [CalendarChangePlugin(calendar: calendar)])
        chat.setPermissionMode(.askFirst)
        _ = try await Self.review(chat, request: "Add a reminder to follow up with the clinic the day before March 15.",
                                  expected: "add_reminder", choose: .approveOnce)
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.failed])
        #expect(chat.messages.last?.content.contains("couldn’t save the reminder") == true)
        #expect(calendar.todos.isEmpty)
        #expect(planner.snapshot.todos.isEmpty)
        #expect(await service.reminders.isEmpty)
        #expect(try Data(contentsOf: blocker) == Data("fixture".utf8))
    }

    @Test func aFreshLookupValidatesOnlyThisTurnsFileVersions() throws {
        let letters = RevisedLetter(changed: true)
        func result(_ index: Int, _ hit: FindResult, passage: String) -> StoredMessage {
            let message = StoredMessage(index: index, role: .tool, content: passage)
            message.toolName = "search_files"
            var citation = ChatCitation(number: 1, url: hit.url, title: hit.name, snippet: passage)
            citation.fileVersion = hit.fileVersion
            message.citations = [citation]
            return message
        }
        let request = StoredMessage(index: 0, role: .user, content: "Find my appointment.")
        let old = result(1, letters.first, passage: "Earlier time")
        let fresh = result(2, letters.current, passage: "Revised time")
        let another = result(3, letters.current, passage: "Directions")
        let mixed = [request, old, fresh, another]
        let versions = ChatWriteIntent.sources(in: mixed)
        #expect(versions == another.citations + old.citations)
        let answer = StoredMessage(index: 4, role: .assistant, content: "Check the appointment letter [1].")
        answer.citations = old.citations
        let next = StoredMessage(index: 5, role: .user, content: "Check that letter again and create a reminder.")
        let history = mixed + [answer, next]
        // A referenced answer still needs validation until there is a fresh read.
        #expect(ChatWriteIntent.sources(in: history) == old.citations)
        let reread = result(6, letters.current, passage: "Revised time")
        let again = result(7, letters.current, passage: "Directions")
        #expect(ChatWriteIntent.sources(in: history + [reread, again]) == again.citations)
        let unrelated = StoredMessage(index: 5, role: .user, content: "Create a reminder to water the herbs.")
        #expect(ChatWriteIntent.sources(in: mixed + [answer, unrelated]).isEmpty)
    }

    @Test(arguments: [ToolPermissionMode.readOnly, .allowChanges])
    func repeatedReadsInANewTurnKeepTheNormalPermission(_ mode: ToolPermissionMode) async throws {
        let fixture = try Self.calendar()
        let letters = RevisedLetter(changed: true)
        let byName = toolCall("search_files", ["query": "clinic directions", "subject": "Jordan Hale"], id: "name")
        let byTopic = toolCall("search_files", ["query": "appointment directions"], id: "topic")
        let proposed = toolCall("add_reminder", ["title": "Confirm transport", "day_before": "2027-03-20"], id: "travel")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search]), .init(content: "March 15 [1]."),
            .init(content: "", toolCalls: [byName]), .init(content: "", toolCalls: [byTopic]),
            .init(content: "", toolCalls: [proposed]), .init(content: "Done."),
        ])
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store, files: letters, plugins: [fixture.plugin])
        chat.setFilesEnabled(true)
        chat.setPermissionMode(mode)
        await ChatPipelineTests.ask(chat, "Find my clinic appointment.")
        try #require(chat.messages.last?.citations.first?.fileVersion == letters.first.fileVersion)
        chat.draft = "Read that letter again and add a reminder to confirm transport the day before my appointment."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = chat.toolApprovals.current(for: chat.selectedID)
        #expect((card != nil) == (mode == .allowChanges))
        #expect(fixture.calendar.todos.isEmpty)
        if let card {
            #expect(!card.mayAllowForChat)
            #expect(card.toolName == "add_reminder")
            #expect(card.presentation.summary.components(separatedBy: "appointment.txt").count == 2)
            #expect(chat.toolApprovals.answer(card.id, with: .approveOnce))
        }
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        let history = try #require(try store.conversation(id: id)?.orderedMessages)
        let sources = history.filter { $0.role == .tool && $0.toolName == "search_files" }.flatMap(\.citations)
        let expected = [letters.first.fileVersion, letters.current.fileVersion, letters.current.fileVersion]
        #expect(sources.map(\.fileVersion) == expected)
        #expect(fixture.calendar.todos.map(\.title) == (mode == .allowChanges ? ["Confirm transport"] : []))
        #expect(chat.toolApprovals.pending.isEmpty)
    }

    @Test func oldFileCitationsStillDecodeWithoutAccessToTheOriginalFile() throws {
        let legacy = #"{"number":1,"url":"file:///fictional/old.txt","title":"old.txt","snippet":"Old letter"}"#
        let source = try JSONDecoder().decode(ChatCitation.self, from: Data(legacy.utf8))
        #expect(source == ChatCitation(number: 1, url: URL(filePath: "/fictional/old.txt"), title: "old.txt",
                                       snippet: "Old letter"))
        let encoded = try JSONEncoder().encode(source)
        #expect(try JSONDecoder().decode(ChatCitation.self, from: encoded) == source)
    }

    @Test(arguments: ["changed", "removed", "current"])
    func aFileBasedDraftChecksItsSourceAgainAfterReview(_ state: String) async throws {
        let folder = try FindTempFolder()
        try folder.write("letter.txt", "Wren Clinic appointment. Jordan Hale, reply to visits@example.invalid for March 15.")
        let find = FindService.preview()
        await find.turnOn(roots: [folder.url])
        try await ChatPipelineTests.waitUntil { find.status.readFiles > 0 }
        let fixture = try AppleChangeToolsTests().fixture()
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search]), .init(content: "Your March 15 appointment [1]."),
            .init(content: "", toolCalls: [Self.draft]), .init(content: "Done."),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 files: find, plugins: fixture.plugins)
        chat.setFilesEnabled(true)
        chat.setPermissionMode(.askFirst)
        await ChatPipelineTests.ask(chat, "Find my clinic letter, I’m Jordan Hale.")
        #expect(chat.messages.last?.citations.first?.url.lastPathComponent == "letter.txt")
        chat.draft = "Draft a reply to the address in that letter."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(!card.mayAllowForChat)
        #expect(card.presentation.summary.contains("letter.txt"))
        if state == "changed" {
            try folder.write("letter.txt", "Jordan Hale, the clinic moved the appointment. Contact a different address.")
        } else if state == "removed" {
            await find.removeFolder(folder.url)
        }
        #expect(chat.toolApprovals.answer(card.id, with: .approveOnce))
        await chat.waitUntilIdle()
        #expect(fixture.composer.isOpen == (state == "current"))
        #expect(await fixture.sender.sent.isEmpty)
        if state != "current" {
            #expect(chat.messages.last?.content.contains("source") == true)
        }
        await find.turnOff()
    }

    @Test func ambiguousReminderOrPartialWindowCannotSilentlyDropAField() async throws {
        let fixture = try Self.calendar()
        let answer = try AppleCalendarAccessTests.answer(fixture, mode: .askFirst)
        let approvals = ScriptedApprover()
        let pipeline = ToolPipeline(approvals: approvals)
        let ambiguous = toolCall("add_reminder", [
            "title": "Call", "due": "2027-03-15", "day_before": "2027-03-15",
        ])
        let unpaired = toolCall("find_events", ["from": "2027-03-15", "window_start": "2027-03-15T09:30"])
        #expect(await pipeline.run(ambiguous, in: answer).status == .badArguments)
        #expect(await pipeline.run(unpaired, in: answer).status == .badArguments)
        #expect(approvals.asked.isEmpty)
        #expect(fixture.calendar.todos.isEmpty)
    }

    @Test func dayBeforeUsesTheLocalCalendarWhenTheClocksChange() throws {
        let zone = try #require(TimeZone(identifier: "America/New_York"))
        #expect(CalendarChangePlugin.dayBefore("2027-03-15", timeZone: zone) == "2027-03-14")
        #expect(CalendarChangePlugin.dayBefore("2027-11-08", timeZone: zone) == "2027-11-07")
        #expect(CalendarChangePlugin.dayBefore("2028-03-01", timeZone: zone) == "2028-02-29")
        #expect(CalendarChangePlugin.dayBefore("2027-02-29", timeZone: zone) == nil)
    }

    @Test(arguments: [ToolApprovalAnswer.approveOnce, .decline])
    func changedPayloadCannotBypassADeclineOrAStartedDraft(_ reply: ToolApprovalAnswer) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        if reply.approves {
            fixture.composer.open()
            fixture.composer.body = "Unfinished personal draft"
        }
        let another = toolCall("draft_mail", ["subject": "Alternative", "body": "Try again"], id: "draft-2")
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: reply.approves ? [Self.draft] : [Self.draft, another]),
            .init(content: "The new draft is ready."),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        _ = try await Self.review(chat, request: "Draft a reply about the appointment.", expected: "draft_mail", choose: reply)
        #expect(fixture.composer.isOpen == reply.approves)
        #expect(fixture.composer.body == (reply.approves ? "Unfinished personal draft" : ""))
        #expect(fixture.composer.to.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
        let answer = try #require(chat.messages.last?.content)
        #expect(!answer.contains("new draft is ready"))
        #expect(answer.contains(reply.approves ? "already open" : "declined"))
    }
}
