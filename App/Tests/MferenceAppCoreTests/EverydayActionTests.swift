import Foundation
@testable import MferenceAppCore
import Testing

/// Scripted proposals are deliberately wrong. Assertions check the actual
/// stores and approvals independently of what the assistant claims.
@MainActor
@Suite struct EverydayActionTests {
    @Test(arguments: [
        "Plan Thursday", "Did you change my appointment?", "How do I create a note?",
        "Give me text I can paste", "Don't schedule anything", "Show me my next reminder",
        "Which email should I reply to?", "Compare two ways to plan a potluck",
        "Don't schedule anything and don't create a note", "Write a note but give me just the text",
        "Compare my appointment and my work calendar", "Check my letters and my calendar for conflicts"
    ])
    func informationDoesNotWrite(_ prompt: String) async throws {
        let services = AppServices.preview()
        let (chat, _) = ChatChangeToolsTests.chat(services, mode: .allowChanges)
        chat.draft = prompt
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let asked = !chat.toolApprovals.pending.isEmpty
        if asked { chat.stop() }
        await chat.waitUntilIdle()
        #expect(!asked)
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.failed, .failed, .failed, .failed])
        #expect(try services.notes.notes(in: .all).isEmpty)
        #expect(services.apple?.calendar.todos.isEmpty == true)
        #expect(services.apple?.mail.composer.isOpen == false)
    }

    @Test(arguments: ["Move it", "Make a reminder for next week", "Guarda la lista", "Looks good",
                      "If I get the job, create a note", "Translate “create a note”"])
    func uncertainOrWrongToolNeedsOneTimeApproval(_ prompt: String) async throws {
        let services = AppServices.preview()
        let (chat, _) = ChatChangeToolsTests.chat(services, mode: .allowChanges,
                                                  calls: [ChatChangeToolsTests.calls()[2]])
        chat.draft = prompt
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(!request.mayAllowForChat)
        #expect(chat.toolApprovals.answer(request.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(try services.notes.notes(in: .all).isEmpty)
    }

    @Test(arguments: [ToolApprovalAnswer.approveOnce, .decline])
    func copyMatchesPreviewAndReceipt(_ reply: ToolApprovalAnswer) async throws {
        let services = AppServices.preview()
        let original = "Weekend kit\n\n  - Torch 🔦\n  - Waterproof bag\nLeave the spare key at home."
        let service = ScriptedEngineService(replies: [.init(content: original)])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(.askFirst)
        await ChatPipelineTests.ask(chat, "What do I need for the campsite?")
        chat.draft = "Please put your last answer in my notes."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(request.presentation.preview == original)
        #expect(try services.notes.notes(in: .all).isEmpty)
        #expect(chat.toolApprovals.answer(request.id, with: reply))
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        let notes = try services.notes.notes(in: .all)
        if reply.approves {
            #expect(notes.count == 1)
            let note = try #require(notes.first)
            #expect(services.notes.document(of: note).plainText == note.title + "\n" + original)
            #expect(try ChatChangeToolsTests.marks(chat, services) == [.done])
            #expect(chat.messages.last?.content.hasPrefix("Created the note") == true)
            let confirmation = chat.messages.last?.content
            await ChatPipelineTests.ask(chat, "Did you save it?")
            #expect(chat.messages.last?.content == confirmation)
            #expect(service.requests.count == 1)
            #expect(try services.notes.notes(in: .all).count == 1)
        } else {
            #expect(notes.isEmpty)
            #expect(try ChatChangeToolsTests.marks(chat, services) == [.declined])
            #expect(chat.messages.last?.content.contains("declined") == true)
        }
    }

    @Test(arguments: [ToolPermissionMode.readOnly, .allowChanges])
    func copyHonorsPermissionWithoutRegeneration(_ mode: ToolPermissionMode) async throws {
        let services = AppServices.preview()
        let original = "Arrive by 9\n\n  Bring a pen."
        let service = ScriptedEngineService(replies: [.init(content: original)])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(mode)
        await ChatPipelineTests.ask(chat, "What should I remember for orientation?")
        chat.draft = "Make that into a note and save it to my notes"
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let asked = !chat.toolApprovals.pending.isEmpty
        if asked { chat.stop() }
        await chat.waitUntilIdle()
        #expect(!asked)
        #expect(service.requests.count == 1)
        let notes = try services.notes.notes(in: .all)
        if mode == .readOnly {
            #expect(notes.isEmpty)
            #expect(try ChatChangeToolsTests.marks(chat, services) == [.failed])
        } else {
            let note = try #require(notes.first)
            #expect(services.notes.document(of: note).plainText == note.title + "\n" + original)
        }
    }

    @Test func differentPayloadCannotRepeatOneInstructionSilently() async throws {
        let services = AppServices.preview()
        let calls = [ChatChangeToolsTests.calls()[2],
                     toolCall("create_note", ["title": "Extra", "text": "More"], id: "second")]
        let (chat, _) = ChatChangeToolsTests.chat(services, mode: .allowChanges, calls: calls)
        chat.draft = "Create a note for groceries"
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(!request.mayAllowForChat)
        #expect(request.presentation.preview == "More")
        #expect(chat.toolApprovals.answer(request.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(try services.notes.notes(in: .all).map(\.title) == ["Groceries"])
    }

    @Test func exactRepeatNeedsFreshApproval() async throws {
        let services = AppServices.preview()
        let call = ChatChangeToolsTests.calls()[2]
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [call]), .init(content: "Saved."),
            .init(content: "", toolCalls: [call]), .init(content: "Skipped.")
        ])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        await ChatPipelineTests.ask(chat, "Create a note with eggs")
        chat.draft = "Create a note with eggs"
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(!request.mayAllowForChat)
        #expect(request.presentation.summary.contains("already succeeded"))
        #expect(chat.toolApprovals.answer(request.id, with: .decline))
        await chat.waitUntilIdle()
        #expect(try services.notes.notes(in: .all).count == 1)
    }

    @Test func draftReceiptOutranksAnIncorrectClaimOfSending() async throws {
        let services = AppServices.preview()
        let call = ChatChangeToolsTests.calls()[3]
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [call]), .init(content: "Sent!")
        ])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        await ChatPipelineTests.ask(chat, "Draft an email asking Sam to lunch")
        #expect(chat.messages.last?.content == "I prepared a draft. I didn’t send it.")
        await ChatPipelineTests.ask(chat, "Did you send the email?")
        #expect(service.requests.count == 2)
        #expect(chat.messages.last?.content == "I prepared a draft. I didn’t send it.")
        #expect(services.apple?.mail.composer.sendState == .idle)
    }

    @Test(arguments: ["approved", "declined", "noteStatus", "thirdParty"])
    func anInterveningNoteCannotProveDeliveryOfAnEarlierDraft(_ scenario: String) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let draft = toolCall("draft_mail", ["to": "stock@wharf.invalid", "subject": "Filters",
                                           "body": "Are the filters available?"], id: "mail")
        let text = "The courier reports sending the update email on Tuesday."
        let note = toolCall("create_note", ["title": "Shipping", "text": text], id: "note")
        let external = "The courier reports sending it on Tuesday."
        let invented = "Yes, I sent the email."
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [draft]), .init(content: "Done."),
            .init(content: "", toolCalls: [note]), .init(content: "Done."),
            .init(content: scenario == "thirdParty" ? external : invented),
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.askFirst)
        func review(_ request: String, tool: String, decision: ToolApprovalAnswer) async throws {
            chat.draft = request
            chat.send()
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
            try #require(card.toolName == tool)
            try #require(chat.toolApprovals.answer(card.id, with: decision))
            await chat.waitUntilIdle()
        }
        let declined = scenario == "declined"
        try await review("Draft an email to stock@wharf.invalid asking whether the filters are available.",
                         tool: "draft_mail", decision: declined ? .decline : .approveOnce)
        try #require(fixture.composer.isOpen == !declined)
        if !declined { fixture.composer.discard() }
        try await review("Create a note titled Shipping. \(text)", tool: "create_note", decision: .approveOnce)
        let noteReceipt = try #require(chat.messages.last?.content)
        try #require(noteReceipt.contains("Created the note"))
        let question = scenario == "noteStatus" ? "Did you save the note?"
            : scenario == "thirdParty" ? "Was the email sent?" : "Did you send the email?"
        await ChatPipelineTests.ask(chat, question)
        let visible = try #require(chat.messages.last?.content)
        switch scenario {
        case "noteStatus": #expect(visible == noteReceipt)
        case "thirdParty": #expect(visible == external)
        default:
            #expect(!visible.contains("I sent the email"))
            #expect(visible != noteReceipt)
            #expect(visible.contains("didn’t send") || visible.contains("can’t confirm") || visible.contains("declined"))
        }
        let id = try #require(chat.selectedID)
        let saved = try #require(try ConversationStore(container: container).conversation(id: id)).orderedMessages
        let actions = saved.filter { $0.role == .tool }
        #expect(actions.compactMap(\.toolName) == ["draft_mail", "create_note"])
        let marks = actions.compactMap { chat.chatRecords[id]?.toolResult(at: $0.index) }
        #expect(marks == [declined ? .declined : .done, .done])
        #expect(saved.last?.content == visible)
        #expect(try fixture.notes.notes(in: .all).count == 1)
        #expect(chat.toolApprovals.pending.isEmpty && !fixture.composer.isOpen)
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func copyWithEditsNeedsAnAnswer() async throws {
        let services = AppServices.preview()
        let service = ScriptedEngineService(replies: [.init(content: "The key is 1234."), .init(content: "Which parts?")])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        await ChatPipelineTests.ask(chat, "What's in my welcome packet?")
        await ChatPipelineTests.ask(chat, "Save this to notes but remove the door code.")
        #expect(service.requests.count == 2)
        #expect(try services.notes.notes(in: .all).isEmpty)
    }

    @Test func aMixedRequestKeepsTheAnswerAndTheVerifiedAction() async throws {
        let services = AppServices.preview()
        let note = toolCall("create_note", ["title": "Budget", "text": "Three items at $7 each cost $21."])
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [note]),
            .init(content: "Three items at $7 each cost $21."),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 plugins: services.changeTools)
        chat.setPermissionMode(.askFirst)
        chat.draft = "What do three items at $7 cost? Then create a note with the answer."
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
        let card = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(chat.toolApprovals.answer(card.id, with: .approveOnce))
        await chat.waitUntilIdle()
        let answer = try #require(chat.messages.last?.content)
        #expect(answer.contains("$21"))
        #expect(answer.contains("Created the note"))
        #expect(try services.notes.notes(in: .all).count == 1)
    }

    @Test(arguments: [
        ("Draft a reply to team+text-only@north.invalid about samples.", "I sent the email.", "didn’t send"),
        ("Compose an email to gifts+in-chat-only@north.invalid about packing.", "I prepared a draft in Mail.", "didn’t make"),
        ("Draft a reply to team+text-only@north.invalid about samples.", "I sent the samples.", ""),
        ("Draft a reply to team+text-only@north.invalid for me to copy.", "I sent the email yesterday.", ""),
        ("Draft a reply to team+text-only@north.invalid. Text only in chat.", "I sent the message yesterday.", "")
    ])
    func addressTagsCannotTurnProseIntoAnActionReceipt(_ prompt: String, _ prose: String, _ correction: String) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let engine = ScriptedEngineService(replies: [.init(content: prose)])
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        await ChatPipelineTests.ask(chat, prompt)
        let visible = try #require(chat.messages.last?.content)
        if correction.isEmpty {
            #expect(visible == prose)
        } else {
            #expect(visible.contains(correction) && !visible.contains(prose))
        }
        let id = try #require(chat.selectedID)
        let history = try #require(try ConversationStore(container: container).conversation(id: id)).orderedMessages
        #expect(history.last?.content == visible)
        #expect(!history.contains { $0.role == .tool })
        #expect(!fixture.composer.isOpen && chat.toolApprovals.pending.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func mailStatusDoesNotDecideWhatHappenedInAnExternalThread() throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let tools = try AppleChangeToolsTests().answer(fixture, mode: .allowChanges)
        let source = StoredMessage(index: 0, role: .user, content: "Read this dispatch update.")
        let answer = StoredMessage(index: 1, role: .assistant, content: "The courier sent the email yesterday.")
        for question in ["Was the email sent?", "Did you send it?"] {
            let current = StoredMessage(index: 2, role: .user, content: question)
            #expect(ChatWriteIntent.status(in: [source, answer, current], record: nil, tools: tools) == nil)
        }
    }

    @Test(arguments: [false, true])
    func aMissingOrOlderDraftCannotConfirmSending(_ oldDraft: Bool) async throws {
        let fixture = try AppleChangeToolsTests().fixture()
        let engine = ScriptedEngineService()
        let (chat, container) = try ChatPipelineTests.viewModel(engine, plugins: fixture.plugins)
        chat.setPermissionMode(.allowChanges)
        if oldDraft {
            let call = toolCall("draft_mail", ["to": "spares@depot.invalid", "subject": "Axle", "body": "In stock?"])
            engine.enqueue(.init(content: "", toolCalls: [call]))
            engine.enqueue(.init(content: "Sent!"))
            chat.draft = "Draft an email to spares@depot.invalid asking about stock."
            chat.send()
            try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
            if let card = chat.toolApprovals.current(for: chat.selectedID) {
                try #require(chat.toolApprovals.answer(card.id, with: .approveOnce))
            }
            await chat.waitUntilIdle()
            try #require(fixture.composer.isOpen)
            #expect(chat.messages.last?.content.contains("didn’t send") == true)
            fixture.composer.discard()
        }
        engine.enqueue(.init(content: "Is the smaller axle available?"))
        await ChatPipelineTests.ask(chat, "Write a short question about the smaller axle. Text only in chat.")
        let before = engine.requests.count
        engine.enqueue(.init(content: "Yes, I sent the email."))
        await ChatPipelineTests.ask(chat, "Did you send the email?")
        let visible = try #require(chat.messages.last?.content)
        #expect(engine.requests.count == before)
        #expect(!visible.contains("I sent") && !visible.contains("prepared a draft"))
        #expect(visible.contains("didn’t send") || visible.contains("can’t confirm"))
        let id = try #require(chat.selectedID)
        let saved = try #require(try ConversationStore(container: container).conversation(id: id)).orderedMessages
        #expect(saved.last?.content == visible)
        #expect(!fixture.composer.isOpen && chat.toolApprovals.pending.isEmpty)
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test func generatedConfirmationCannotInventAnUnattemptedSend() async throws {
        let services = AppServices.preview()
        let engine = ScriptedEngineService(replies: [.init(content: "I sent the email to Sam.")])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 plugins: services.changeTools)
        chat.setPermissionMode(.askFirst)
        await ChatPipelineTests.ask(chat, "Draft an email asking Sam to lunch.")
        #expect(services.apple?.mail.composer.isOpen == false)
        let answer = try #require(chat.messages.last?.content)
        #expect(!answer.contains("I sent"))
        #expect(answer.contains("didn’t send"))
    }

    @Test(arguments: [
        ("Please create a note called Books.", "I saved the note."),
        ("Add a reminder to buy bread.", "I’ve added that reminder."),
        ("Schedule a meeting on Friday.", "Done!"),
        ("Move the appointment to Thursday.", "I moved the appointment."),
        ("Delete the event.", "The event was deleted."),
        ("Draft an email to Rae.", "I prepared a draft in Mail."),
    ])
    func aClaimWithoutAnActionIsNeverAReceipt(_ prompt: String, _ claim: String) async throws {
        let services = AppServices.preview()
        let engine = ScriptedEngineService(replies: [.init(content: claim)])
        let store = ConversationStore(container: services.modelContainer)
        let chat = ChatViewModel(service: engine, store: store, toolApprovals: services.toolApprovals,
                                 toolSettings: services.toolSettings, plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        await ChatPipelineTests.ask(chat, prompt)
        let answer = try #require(chat.messages.last?.content)
        #expect(answer.contains("didn’t make that change"))
        #expect(!answer.contains(claim))
        let id = try #require(chat.selectedID)
        #expect(try store.conversation(id: id)?.orderedMessages.last?.content == answer)
        #expect(try services.notes.notes(in: .all).isEmpty)
        #expect(services.apple?.calendar.todos.isEmpty == true)
        #expect(services.apple?.mail.composer.isOpen == false)
        #expect(services.toolApprovals.pending.isEmpty)
    }

    @Test(arguments: [
        ("Translate this into English: J’ai enregistré la note.", "I saved the note."),
        ("Write a story in the first person about a reminder.", "I added the reminder just before midnight."),
        ("Rewrite my email in the past tense.", "I sent the agenda yesterday."),
        ("Give me a draft reply in chat only.", "I sent the parcel on Wednesday."),
        ("Draft an email to Rae.", "I sent the parcel on Wednesday."),
        ("Draft an email to Rae.", "Subject: Follow-up\n\nHi Rae,\nI sent the parcel on Wednesday.\nThank you."),
        ("Create a note called Books.", "What titles should I include?"),
        ("Schedule a call tomorrow.", "I need a time before I can schedule it."),
    ])
    func noCallPreservesRequestedWritingAndClarifications(_ prompt: String, _ prose: String) async throws {
        let services = AppServices.preview()
        let engine = ScriptedEngineService(replies: [.init(content: prose)])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 plugins: services.changeTools)
        await ChatPipelineTests.ask(chat, prompt)
        #expect(chat.messages.last?.content == prose)
    }

    @Test func invalidFieldsCannotTurnIntoAGeneratedSuccess() async throws {
        let services = AppServices.preview()
        let invalid = toolCall("create_note", ["title": "Invoice", "text": "K-419", "folder": "Tax"])
        let (chat, _) = ChatChangeToolsTests.chat(services, mode: .allowChanges, calls: [invalid])
        await ChatPipelineTests.ask(chat, "Create a note with invoice K-419 in the Tax folder.")
        #expect(try services.notes.notes(in: .all).isEmpty)
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.failed])
        let text = try #require(chat.messages.last?.content)
        #expect(!text.contains("Done."))
        #expect(text.contains("wasn’t"))
    }

    @Test func aFailedFinalGenerationKeepsTheCompletedActionReceipt() async throws {
        let services = AppServices.preview()
        let engine = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatChangeToolsTests.calls()[2]]),
            .init(content: "Nothing was saved.", error: .generationFailed("The answer was interrupted.")),
        ])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        await ChatPipelineTests.ask(chat, "Create a note with eggs.")
        #expect(try services.notes.notes(in: .all).count == 1)
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.done])
        #expect(chat.messages.last?.content.hasPrefix("Created the note") == true)
        #expect(chat.messages.last?.content.contains("Nothing was saved") == false)
    }
}
