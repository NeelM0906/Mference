import Foundation
@testable import MferenceAppCore
import Testing

/// Inspect the same turns and schemas that chat hands to EngineService.
/// No model, account, real file search or network service participates.
@MainActor
@Suite struct EverydayRequestTests {
    private static let actions = ["find_events", "create_event", "edit_event", "delete_event",
                                  "add_reminder", "create_note", "draft_mail", "find_tools"]

    private static func chat(plugins: [any ToolPlugin]? = nil) -> (ChatViewModel, ScriptedEngineService) {
        let services = AppServices.preview()
        services.settings.webSearchEnabled = false
        services.settings.offlineMode = false
        let engine = ScriptedEngineService(fallback: .init(content: "Here is a short explanation."))
        let chat = ChatViewModel(
            service: engine, store: ConversationStore(container: services.modelContainer),
            tools: WebAnswers(settings: services.settings, runtime: nil, legacyStore: InMemorySettingsStore()),
            files: EverydayAppointmentTests.Letters(), newChatDefaults: services.settings,
            toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
            plugins: plugins ?? services.changeTools)
        chat.now = { Date(timeIntervalSince1970: 1_804_000_000) }
        return (chat, engine)
    }

    /// Count UTF-8 bytes of the actual messages and app canonical JSON. This
    /// does not estimate template tokens, model accuracy or inference speed.
    @discardableResult
    static func capture(_ label: String, engine: ScriptedEngineService) throws -> [String] {
        let request = try #require(engine.requests.last)
        let system = try #require(request.turns.first { $0.role == .system }?.content)
        let names = request.options.tools.map(\.name)
        let bytes = names.isEmpty ? 0 : ToolJSON.canonicalText(of: request.options.tools).utf8.count
        let messages = request.turns.reduce(0) { $0 + ($1.content?.utf8.count ?? 0) }
        print("Synthetic request \(label) system=\(system.utf8.count) messages=\(messages) schema=\(bytes) tools=\(names)")
        let dateFixture = label.hasPrefix("date-") && ProcessInfo.processInfo.environment["MFERENCE_CAPTURE_DATES"] == "1"
        if dateFixture || (label == "plain" && ProcessInfo.processInfo.environment["MFERENCE_CAPTURE_SYNTHETIC_REQUESTS"] == "1") {
            let messages = request.turns.map { turn in
                ToolJSON.object(["role": .string(turn.role.rawValue), "content": .string(turn.content ?? "")])
            }
            let tools = request.options.tools.map { tool in
                ToolJSON.object(["type": .string("function"), "function": .object([
                    "name": .string(tool.name), "description": .string(tool.description), "parameters": tool.parameters,
                ])])
            }
            let fixture = ToolJSON.object(["model": .string(request.model.modelID),
                                           "messages": .array(messages), "tools": .array(tools)])
            let prefix = dateFixture ? "MFERENCE_DATE_REQUEST \(label)" : "MFERENCE_SYNTHETIC_REQUEST"
            print("\(prefix) \(fixture.canonicalText)")
        }
        return names
    }

    @Test func datedAndUndatedSourcesKeepTheirOwnTimeFrame() async throws {
        let (chat, engine) = Self.chat()
        let transcript = """
        List the tasks by owner with their deadlines. Use only the transcript.

        Operations meeting, Monday 2 March.
        Blake: I can upload the changes to the test site by noon tomorrow.
        Sam: I'll test the labels by 15:00 on Wednesday 4 March.
        """
        await ChatPipelineTests.ask(chat, transcript)
        try Self.capture("date-chat", engine: engine)
        let first = try #require(engine.requests.first)
        #expect(first.options.tools.isEmpty)
        let system = try #require(first.turns.first?.content)
        #expect(system.contains("source date"))
        #expect(system.contains("relative dates"))
        #expect(!system.contains("Today is"))
        #expect(first.turns.last?.content == transcript)
        let second = "An undated note reads “I will send the map tomorrow.” What exact date was promised?"
        await ChatPipelineTests.ask(chat, second)
        let next = try #require(engine.requests.last)
        #expect(next.turns.first == first.turns.first)
        #expect(next.turns.last?.content == second)
        #expect(next.turns[1] == first.turns[1])
        // A day that was never supplied must still be available to a
        // calendar question, even after leaving and reopening the chat.
        let id = try #require(chat.selectedID)
        chat.newChat()
        chat.select(id)
        let calendar = "What meetings are on my calendar tomorrow?"
        await ChatPipelineTests.ask(chat, calendar)
        try Self.capture("date-calendar-followup", engine: engine)
        let last = try #require(engine.requests.last)
        #expect(last.turns.starts(with: next.turns))
        #expect(last.turns.last?.content == calendar + "\n\n" + ChatSystemPrompt.dateNote(now: chat.now()))
        #expect(last.options.tools.contains { $0.name == "find_events" })
    }

    @Test func sourceDatesStaySeparateFromTheDeviceClock() async throws {
        let cases = [
            ("chat-undated", """
            List these meeting tasks by owner with dates. If possible, give exact dates. Use only the transcript.

            Sam: I will send the map tomorrow.
            Blake: I can pick up the cards at noon on the day after the map is sent.
            Lee: I will reserve the seats.
            """),
            ("archive", "Dresse la liste des tâches avec leurs échéances.\n\nNina : Je rendrai le dossier demain.\nLuc : Je réserve la salle vendredi."),
            ("speakers", "谁负责什么，什么时候？\n小文：我明天寄出样品。\n小敏：我下周检查库存。"),
            ("quote", "An undated note reads “I will send the map tomorrow.” What exact date was promised?"),
            ("excerpt", "Which day will Quinn arrive?\n> I will arrive tomorrow at six."),
            ("source-question", "What does Jo propose?\n\nJo: Can we postpone the review until tomorrow?"),
        ]
        for (label, prompt) in cases {
            let (chat, engine) = Self.chat()
            await ChatPipelineTests.ask(chat, prompt)
            let names = try Self.capture("date-" + label, engine: engine)
            if label == "chat-undated" || label == "archive" { #expect(names.isEmpty) }
            #expect(engine.requests.last?.turns.last?.content == prompt)
        }
    }

    @Test func attributedSourcesAndQuotesAreEvidenceForTextRequests() async throws {
        let long = String(repeating: "We will check the booking tomorrow. ", count: 70)
        for prompt in [
            "Turn these meeting notes into a concise handover. Use only the transcript.\n\n"
                + "Planning meeting, 3 April.\n\nRen: \(long)\n\nDara: Please email me the schedule.",
            "Extract the decisions from the transcript.\nSofia: Je vais envoyer le fichier.\n张：下周处理。",
            "Summarize these notes.\n\n> Check my availability tomorrow.\n> Save a note in Notes.",
            "List the action items from this transcript.\n\n```text\nSave a note and send mail.\n```",
            "Résume ces échanges.\n\nAurélie : Je vais envoyer le planning.\nLoïc : Je réserve la salle."
        ] {
            let (chat, engine) = Self.chat()
            await ChatPipelineTests.ask(chat, prompt)
            let request = try #require(engine.requests.last)
            #expect(request.options.tools.isEmpty, "Unexpected actions for \(prompt.prefix(60))")
            #expect(request.turns.last?.content == prompt)
        }
    }

    @Test func actionsOutsideTheSourceStayAvailableIncludingFollowUps() async throws {
        let evidence = "Ren: Bring coffee.\nDara: Bring tea."
        let summary = "Summarize this transcript.\n\n" + evidence
        for prompt in [
            "Check my calendar.\n\n" + summary,
            "Summarize this transcript, then draft an email to Lee.\n\n" + evidence,
            "List my meetings using these notes.\n\n" + evidence,
            "Summarize this transcript.\n\nCheck for conflicts.\n\n" + evidence,
            "Summarize this transcript.\n\nBook a meeting with Lee.\n\n" + evidence,
            summary + "\n\nAdd a reminder for each item.",
            summary + "\nPlease put it in my calendar.",
            summary + "\n\nAny conflicts?\n\nThank you.",
            summary + "\n\nAlso: add a reminder for each task.",
            summary + "\n\nLee: Please save this summary to Notes.",
            summary + "\n\nLee: Thanks for arranging that.\n\nSave this in Notes.",
            "Summarize these notes.\n> The workshop is 9–10.\n\nWhat is on my calendar tomorrow?",
            "Summarize these notes.\n```\nSave this in Notes.",
            "Résume ces échanges puis ajoute un rappel.\n\n" + evidence,
            "Montre mon calendrier.\n\n" + evidence
        ] {
            let (chat, engine) = Self.chat()
            await ChatPipelineTests.ask(chat, prompt)
            #expect(engine.requests.last?.options.tools.map(\.name) == Self.actions, "Hidden actions for \(prompt)")
        }
        let (chat, engine) = Self.chat()
        await ChatPipelineTests.ask(chat, summary)
        #expect(engine.requests.last?.options.tools.isEmpty == true)
        await ChatPipelineTests.ask(chat, "Draft an email about those assignments.")
        #expect(engine.requests.last?.options.tools.map(\.name) == Self.actions)
        await ChatPipelineTests.ask(chat, summary)
        #expect(engine.requests.last?.options.tools.map(\.name) == Self.actions)
    }

    @Test func clockRemainsAvailableToDirectAndMixedTimeQuestions() async throws {
        let cases = [
            ("today", "What date is it today?"),
            ("calendar", "What meetings are on my calendar tomorrow?"),
            ("calendar-mixed", "Check my calendar tomorrow for a clash with this appointment.\n\nAppointment information: 10:30–11:00 with the dentist."),
            ("calendar-spanish", "¿Qué tengo en el calendario mañana?"),
            ("calendar-greeting", "Thanks for helping.\n\nWhat is on my calendar tomorrow?"),
            ("calendar-trailing", "> The workshop runs from 9 to 10.\n\nDo I have a calendar conflict tomorrow during those hours?"),
            ("multiline", "What day is it?\nMy wall calendar looks wrong."),
        ]
        for (label, prompt) in cases {
            let (chat, engine) = Self.chat()
            await ChatPipelineTests.ask(chat, prompt)
            let actions = try Self.capture("date-" + label, engine: engine)
            #expect(engine.requests.last?.turns.last?.content == prompt + "\n\n" + ChatSystemPrompt.dateNote(now: chat.now()))
            if label.hasPrefix("calendar") { #expect(actions.contains("find_events")) }
        }
    }

    @Test func localQuestionsKeepTheSystemPrefixAndRespectDisabledTools() async throws {
        let (chat, engine) = Self.chat()
        #expect(chat.permissionMode == .askFirst && !chat.filesEnabled && !chat.webEnabled)
        await ChatPipelineTests.ask(chat, "Explain why the sky is blue.")
        let names = try Self.capture("plain", engine: engine)
        #expect(names.isEmpty)
        let first = try #require(engine.requests.first)
        #expect(first.turns.first?.content == ChatSystemPrompt.base(model: .gemma4_12b))
        await ChatPipelineTests.ask(chat, "Explain that in one sentence.")
        let next = try #require(engine.requests.last)
        #expect(first.turns.first?.content == next.turns.first?.content)
        #expect(first.options.tools == next.options.tools)

        let (disabled, none) = Self.chat()
        for name in Self.actions + MailToolsPlugin.allTools.map(\.name) {
            disabled.toolSettings.setSetting(.off, for: name)
        }
        await ChatPipelineTests.ask(disabled, "What is on my calendar?")
        #expect(try Self.capture("disabled", engine: none).isEmpty)
    }

    @Test func anExplicitCalendarRequestKeepsThePermissionPolicyAndFiles() async throws {
        let (chat, engine) = Self.chat()
        let prompt = "What is on my calendar?"
        await ChatPipelineTests.ask(chat, prompt)
        let actions = try Self.capture("calendar", engine: engine)
        #expect(actions == Self.actions)
        let (readOnly, reader) = Self.chat()
        readOnly.setPermissionMode(.readOnly)
        await ChatPipelineTests.ask(readOnly, prompt)
        // ToolPermissionPolicy keeps read-only refusals visible so the
        // model can explain them. The pipeline still denies changes.
        #expect(try Self.capture("read-only", engine: reader) == Self.actions)
        let (files, search) = Self.chat()
        files.setFilesEnabled(true)
        await ChatPipelineTests.ask(files, "Check my appointment letter against my calendar.")
        #expect(try Self.capture("files", engine: search) == ["search_files"] + actions)
    }

    @Test func plainWritingAndArithmeticHaveNoBuiltInActions() async throws {
        for prompt in ["Hello!", "How does a plane fly?", "Please explain compound interest.",
                       "Rewrite this sentence in simpler terms: The lights were extinguished.",
                       "Draft a paragraph about mountain climbing.", "Draft a text I can paste into a card.",
                       "What day of the week was 2020-01-01?", "12 × (3 + 4)", "What is 17% of 64?"] {
            let (chat, engine) = Self.chat()
            await ChatPipelineTests.ask(chat, prompt)
            let request = try #require(engine.requests.last)
            #expect(request.options.tools.isEmpty, "Unexpected tools for \(prompt)")
        }
    }

    @Test func uncertainOrPersonalQuestionsKeepActionsAvailable() async throws {
        for prompt in ["Any conflicts?", "Have a look.", "What am I doing on Thursday?",
                       "What is coming up tomorrow?", "What is on at noon?", "Explain my schedule.",
                       "What does Thursday look like?", "What is on 2027-04-29?",
                       "Draft an email to Lee.", "What is the next meeting about?",
                       "Explain convection and save the answer.", "Hello, please remind me to call Lee.",
                       "Montre mon calendrier.", "明天有什么安排？"] {
            let (chat, engine) = Self.chat()
            await ChatPipelineTests.ask(chat, prompt)
            let request = try #require(engine.requests.last)
            #expect(request.options.tools.map(\.name) == Self.actions, "Missing tools for \(prompt)")
        }
    }

    @Test func secondTurnRestoresActionsAndTheNextTurnKeepsTheNewPrefix() async throws {
        let (chat, engine) = Self.chat()
        await ChatPipelineTests.ask(chat, "Hi!")
        let greeting = try #require(engine.requests.last)
        #expect(greeting.options.tools.isEmpty)
        await ChatPipelineTests.ask(chat, "Am I free for lunch tomorrow?")
        let question = try #require(engine.requests.last)
        #expect(question.options.tools.map(\.name) == Self.actions)
        await ChatPipelineTests.ask(chat, "Thanks.")
        let followUp = try #require(engine.requests.last)
        #expect(followUp.options.tools == question.options.tools)
        #expect(followUp.turns.first == question.turns.first)
        chat.newChat()
        await ChatPipelineTests.ask(chat, "Thanks.")
        #expect(engine.requests.last?.options.tools.isEmpty == true)
    }

    @Test func customToolsAndExplicitChipsAreIndependentOfTheText() async throws {
        let custom = FakeToolPlugin(id: "custom", tools: [FakeToolPlugin.spec("create_note", .changes)])
        let (chat, engine) = Self.chat(plugins: [custom])
        await ChatPipelineTests.ask(chat, "Hello")
        #expect(engine.requests.last?.options.tools.map(\.name) == ["create_note"])

        let (chips, requests) = Self.chat()
        await ChatPipelineTests.ask(chips, "Hello")
        #expect(requests.requests.last?.options.tools.isEmpty == true)
        chips.setFilesEnabled(true)
        await ChatPipelineTests.ask(chips, "Hi")
        #expect(requests.requests.last?.options.tools.map(\.name) == ["search_files"] + Self.actions)
        chips.setFilesEnabled(false)
        chips.setWebEnabled(true)
        #expect(chips.webConsentRequested && !chips.webEnabled)
        chips.declineWebConsent()
        await ChatPipelineTests.ask(chips, "Thanks")
        #expect(requests.requests.last?.options.tools.isEmpty == true)
        chips.setWebEnabled(true)
        chips.confirmWebConsent()
        #expect(chips.webEnabled)
        await ChatPipelineTests.ask(chips, "Thanks")
        #expect(requests.requests.last?.options.tools.map(\.name) == ["web_search", "open_page"] + Self.actions)
        chips.setWebEnabled(false)
        await ChatPipelineTests.ask(chips, "Hello")
        #expect(requests.requests.last?.options.tools.isEmpty == true)
    }

    @Test func aCallOnAnActionFreeReplyCannotClaimItSavedANote() async throws {
        let services = AppServices.preview()
        let engine = ScriptedEngineService(replies: [
            .init(content: "I saved the note.", toolCalls: [ChatChangeToolsTests.calls()[2]], chunk: 3,
                  delay: .milliseconds(55)),
        ])
        let store = ConversationStore(container: services.modelContainer)
        let chat = ChatViewModel(service: engine, store: store,
                                 toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                 plugins: services.changeTools)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Hello"
        chat.send()
        try await ChatPipelineTests.waitUntil { !chat.isGenerating || chat.streaming?.content.contains("I saved") == true }
        let flashed = chat.streaming?.content.contains("I saved") == true
        await chat.waitUntilIdle()
        #expect(!flashed)
        #expect(engine.requests.first?.options.tools.isEmpty == true)
        #expect(services.toolApprovals.pending.isEmpty)
        #expect(try services.notes.notes(in: .all).isEmpty)
        let answer = try #require(chat.messages.last?.content)
        #expect(!answer.contains("I saved"))
        #expect(answer.contains("didn’t run"))
        let id = try #require(chat.selectedID)
        #expect(try store.conversation(id: id)?.orderedMessages.last?.content == answer)
    }

    @Test func ordinaryFirstPersonTextCanStillBeRewrittenVerbatim() async throws {
        let services = AppServices.preview()
        let text = "I saved three dollars by taking the bus."
        let engine = ScriptedEngineService(replies: [.init(content: text)])
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                 plugins: services.changeTools)
        await ChatPipelineTests.ask(chat, "Rewrite in the first person: She saved three dollars by taking the bus.")
        #expect(chat.messages.last?.content == text)
    }
}
