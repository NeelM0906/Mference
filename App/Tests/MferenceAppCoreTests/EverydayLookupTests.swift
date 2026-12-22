import Foundation
@testable import MferenceAppCore
import Testing

/// Calls in a single model reply share one snapshot. Running the lookup
/// first cannot make a guessed payload depend on the lookup's answer.
@MainActor
@Suite struct EverydayLookupTests {
    private static let calendar = toolCall("find_events", ["from": "2027-03-15"], id: "calendar")
    private static let note = toolCall("create_note", ["title": "Picnic", "text": "Bring snacks"], id: "note")
    private static let directory = FakeToolPlugin(id: "directory", tools: [
        FakeToolPlugin.spec("lookup_contact", .reads, required: ["name"])
    ], handler: { _ in ToolOutcome(content: "Kai <kai@directory.invalid>") })

    @Test func quotedCommandsAreExamplesEvenWhenNormalizationDropsTheMarks() {
        #expect(!ChatWriteIntent.copiesReply("«Save that»"))
        #expect(ChatWriteIntent.evaluate("‘Create a note for Kai.’", tool: "create_note") == .confirm)
        #expect(ChatWriteIntent.evaluate("Create a note for Sam’s party at O'Neill Park.", tool: "create_note") == .ordinary)
        #expect(ChatWriteIntent.evaluate("Create a note titled ‘Work’.", tool: "create_note") == .ordinary)
        #expect(ChatWriteIntent.evaluate("Create a note titled “Work”.", tool: "create_note") == .confirm)
    }

    @Test(arguments: ["‘Lunch and add a reminder to call Mom at home’",
                      "'Sam's lunch and add a reminder to call Mom at home'",
                      "«Lunch and add a reminder to call Mom at home»",
                      "「Lunch and add a reminder to call Mom at home」"])
    func onlyTheCommandOutsideTheQuotedTitleCanAuthorizeAChange(_ title: String) {
        let request = "Create a note titled \(title)"
        #expect(ChatWriteIntent.evaluate(request, tool: "create_note") == .ordinary)
        #expect(ChatWriteIntent.evaluate(request, tool: "add_reminder") == .confirm)
        let second = "Create a note titled ‘Lunch’ and add a reminder to call Mom at home."
        #expect(ChatWriteIntent.evaluate(second, tool: "add_reminder") == .ordinary)
    }

    @Test(arguments: ["reminder", "event", "mail", "web", "partial-address"], [true, false])
    func proposalsMadeBeforeLookupResultsNeedOneTimeReview(_ task: String, _ writeFirst: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let lookup: ToolCall
        let write: ToolCall
        let request: String
        switch task {
        case "reminder":
            lookup = Self.calendar
            request = "Add a reminder for my next appointment."
            write = toolCall("add_reminder", AppleChangeToolsTests.reminder)
        case "event":
            lookup = Self.calendar
            request = "Schedule a meeting in my first open slot."
            write = toolCall("create_event", AppleChangeToolsTests.event)
        case "web":
            lookup = ChatPipelineTests.search("web", query: "first")
            request = "Create a note summarizing the first search result."
            write = Self.note
        default:
            lookup = toolCall("lookup_contact", ["name": "Kai"], id: "contact")
            request = task == "mail" ? "Draft an email to Kai about lunch."
                : "Draft an email to mkai@directory.invalid with subject Lunch and body Tomorrow."
            write = toolCall("draft_mail", ["to": "kai@directory.invalid", "subject": "Lunch", "body": "Tomorrow"])
        }
        let batch = writeFirst ? [write, lookup] : [lookup, write]
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: batch), .init(content: "Done.")
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, tools: PagesToolbox(),
                                                       plugins: fixture.plugins + [Self.directory])
        if task == "web" { chat.setWebEnabled(true) }
        chat.setPermissionMode(.allowChanges)
        chat.draft = request
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(card.toolName == write.name)
        #expect(!card.mayAllowForChat)
        #expect(chat.toolApprovals.answer(card.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(fixture.calendar.todos.isEmpty)
        #expect(await fixture.service.storedEvents.isEmpty)
        #expect(try fixture.notes.notes(in: .all).isEmpty)
        #expect(!fixture.composer.isOpen)
        #expect(await fixture.sender.sent.isEmpty)
        let requests = engine.requests.count
        await ChatPipelineTests.ask(chat, "Did you do it?")
        #expect(engine.requests.count == requests)
        #expect(chat.messages.last?.content.contains("declined") == true)
    }

    @Test(arguments: ["literal", "quoted-title", "later", "independent", "read-only", "approve",
                      "quoted", "single-quoted", "pasted"])
    func lookupReviewPreservesOtherPermissionDecisions(_ task: String) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let batches: [[ToolCall]]
        switch task {
        case "later": batches = [[Self.calendar], [Self.note]]
        case "independent": batches = [[Self.note]]
        default: batches = [[Self.calendar, Self.note]]
        }
        let engine = ScriptedEngineService(replies: batches.map { .init(content: "", toolCalls: $0) }
            + [.init(content: "Done.")])
        let (chat, _) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(task == "read-only" ? .readOnly : .allowChanges)
        let literal = "Create a note titled Picnic with text Bring snacks and find my next meeting."
        switch task {
        case "literal": chat.draft = literal
        case "quoted-title": chat.draft = "Create a note titled ‘Picnic’ with text Bring snacks and find my next meeting."
        case "quoted": chat.draft = "“\(literal)”"
        case "single-quoted": chat.draft = "‘\(literal)’"
        case "pasted": chat.draft = "Create a note summarizing these instructions.\n\(literal)"
        default: chat.draft = "Create a note with ideas for a picnic."
        }
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = chat.toolApprovals.current(for: chat.selectedID)
        #expect((card != nil) == ["approve", "quoted", "single-quoted", "pasted"].contains(task))
        if let card { #expect(chat.toolApprovals.answer(card.id, with: .approveOnce)) }
        await chat.waitUntilIdle()
        let titles = try fixture.notes.notes(in: .all).map(\.title)
        #expect(titles == (task == "read-only" ? [] : ["Picnic"]))
    }
}
