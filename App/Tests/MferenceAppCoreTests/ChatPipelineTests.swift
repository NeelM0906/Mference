import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Synchronization
import Testing

/// P3 of the chat runtime: the runner on the tool pipeline (harness spec
/// 3.2). Sources are numbered once per chat, earlier sources may be cited
/// again, tools that change something ask first (or are refused in Read
/// only), Stop ends a waiting question as nobody's answer, and a write that
/// was still running when its answer stopped is reported before the next
/// request.
@MainActor
@Suite struct ChatPipelineTests {
    nonisolated static func search(_ id: String, query: String) -> ToolCall {
        ToolCall(id: id, name: "web_search", arguments: .object(["query": .string(query)]),
                 argumentsJSON: "{\"query\":\"\(query)\"}")
    }

    nonisolated static func note(_ id: String, title: String = "Groceries") -> ToolCall {
        ToolCall(id: id, name: "create_note", arguments: .object(["title": .string(title)]),
                 argumentsJSON: "{\"title\":\"\(title)\"}")
    }

    static func viewModel(_ service: any EngineServicing, tools: (any ChatToolboxProvider)? = nil,
                          plugins: [any ToolPlugin] = []) throws -> (ChatViewModel, ModelContainer) {
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container), tools: tools,
                                 plugins: plugins)
        return (chat, container)
    }

    static func ask(_ chat: ChatViewModel, _ text: String) async {
        chat.draft = text
        chat.send()
        await chat.waitUntilIdle()
    }

    /// Waits (wall clock, generous for a loaded full run) until `condition`.
    static func waitUntil(_ condition: @MainActor () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(30)
        while !condition(), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(condition())
    }

    // MARK: Sources numbered once per chat

    @Test func aSecondAnswerNumbersItsSourcesAfterTheFirst() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("s1", query: "first")]),
            .init(content: "First [1] and [2]."),
            .init(content: "", toolCalls: [Self.search("s2", query: "second")]),
            .init(content: "Again [2], new [3]."),
        ])
        let (chat, _) = try Self.viewModel(service, tools: PagesToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "First question")
        await Self.ask(chat, "Second question")

        #expect(chat.errorMessage == nil)
        // The page found again keeps its number; the new one gets the next.
        let result = try #require(service.requests[3].turns.last?.content)
        #expect(result.contains("[2] Page B"))
        #expect(result.contains("[3] Page C"))
        #expect(!result.contains("[1] Page B"))
        let second = try #require(chat.messages.last)
        #expect(second.content == "Again [2], new [3].")
        #expect(second.citations.map(\.number) == [2, 3])
        #expect(second.citations.map(\.url) == [PagesToolbox.url("b"), PagesToolbox.url("c")])
        // The first answer is as it was.
        let first = chat.messages[1]
        #expect(first.content == "First [1] and [2].")
        #expect(first.citations.map(\.number) == [1, 2])
    }

    @Test func anEarlierSourceCitedAgainNeedsNoNewSearch() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("s1", query: "first")]),
            .init(content: "First [1]."),
            .init(content: "As said before [2]."),
        ])
        let (chat, _) = try Self.viewModel(service, tools: PagesToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "First question")
        await Self.ask(chat, "And again?")

        // Not sent back to search first: [2] is a source of this chat.
        #expect(service.requests.count == 3)
        let answer = try #require(chat.messages.last)
        #expect(answer.content == "As said before [2].")
        #expect(answer.citations.map(\.number) == [2])
        #expect(answer.citations.first?.url == PagesToolbox.url("b"))
        #expect(answer.citations.first?.isRead == false)
    }

    @Test func sourcesShownInEarlierResultsAreNeverNumberedAgain() async throws {
        // The first answer cites only [1]; its result also showed [2]. A new
        // page in the second answer must not take number 2.
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("s1", query: "first")]),
            .init(content: "Only [1]."),
            .init(content: "", toolCalls: [Self.search("s2", query: "third")]),
            .init(content: "New [3]."),
        ])
        let (chat, _) = try Self.viewModel(service, tools: PagesToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "First question")
        await Self.ask(chat, "Something else")

        let result = try #require(service.requests[3].turns.last?.content)
        #expect(result.contains("[3] Page D"))
        #expect(chat.messages.last?.citations.map(\.number) == [3])
    }

    // MARK: Permissions

    @Test func aChangeAsksFirstAndRunsOnceApproved() async throws {
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("n1")]),
            .init(content: "Saved it."),
        ])
        let (chat, _) = try Self.viewModel(service, plugins: [NotesPlugin(log: log)])
        chat.draft = "Note groceries"
        chat.send()
        try await Self.waitUntil { chat.toolApprovals.current(for: chat.selectedID) != nil }
        let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
        #expect(request.toolName == "create_note")
        #expect(log.titles.isEmpty)
        #expect(chat.toolApprovals.answer(request.id, with: .allowForChat))
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        #expect(log.titles == ["Groceries"])
        #expect(chat.messages.last?.content == "Saved it.")
        let id = try #require(chat.selectedID)
        #expect(chat.toolApprovals.isAllowedForChat("create_note", in: id))
        // A narrower mode takes the grant back.
        chat.setPermissionMode(.readOnly)
        #expect(chat.permissionMode == .readOnly)
        #expect(!chat.toolApprovals.isAllowedForChat("create_note", in: id))
    }

    /// The composer's Web switch reaches the answer being written, and binds
    /// a tool that sends as much as a web search.
    @Test func turningWebOffWhileACardWaitsSendsNothing() async throws {
        let sent = NotesLog()
        let plugin = FakeToolPlugin(id: "post", tools: [
            ToolSpec(definition: ToolDefinition(name: Self.note("n1").name, description: "Posts", parameters: .object([:])), effect: .sends, title: "Post it", leavesMac: true),
        ], handler: { _ in sent.add("sent"); return ToolOutcome(content: "sent") })
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("n1")]),
            .init(content: "Not posted."),
        ])
        let (chat, _) = try Self.viewModel(service, tools: PagesToolbox(), plugins: [plugin])
        chat.setWebEnabled(true)
        chat.draft = "Post groceries"
        chat.send()
        try await Self.waitUntil { chat.toolApprovals.current(for: chat.selectedID) != nil }
        let request = try #require(chat.toolApprovals.current(for: chat.selectedID))
        chat.setWebEnabled(false)
        chat.toolApprovals.answer(request.id, with: .approveOnce)
        await chat.waitUntilIdle()
        #expect(sent.titles.isEmpty)
        #expect(service.requests.last?.turns.last?.content?.contains("web search is off") == true)
    }

    @Test func readOnlyRefusesAChangeWithoutAsking() async throws {
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("n1")]),
            .init(content: "I could not save it."),
        ])
        let (chat, _) = try Self.viewModel(service, plugins: [NotesPlugin(log: log)])
        // Chosen before the chat is saved: it starts in Read only.
        chat.setPermissionMode(.readOnly)
        await Self.ask(chat, "Note groceries")

        #expect(log.titles.isEmpty)
        #expect(chat.toolApprovals.pending.isEmpty)
        let result = try #require(service.requests[1].turns.last?.content)
        #expect(result.contains("set to Read only"))
        #expect(chat.permissionMode == .readOnly)
        try Self.expectOneFailure(in: chat, refused: true)
    }

    /// A tool that ran and failed is not one that never started.
    @Test func aToolThatRanAndFailedWasNotRefused() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [toolCall("look_up")]), .init(content: "It did not work."),
        ])
        var lookUp = FakeToolPlugin(id: "look", tools: [FakeToolPlugin.spec("look_up", .reads)])
        lookUp.handler = { _ in ToolOutcome(content: "No", steps: [ChatStep(kind: .failed, detail: "No")]) }
        let (chat, _) = try Self.viewModel(service, plugins: [lookUp])
        await Self.ask(chat, "Look it up")
        try Self.expectOneFailure(in: chat, refused: false)
    }

    /// The chat's only tool result failed, and whether its tool never started.
    private static func expectOneFailure(in chat: ChatViewModel, refused: Bool) throws {
        let conversation = try #require(chat.selectedConversation), record = try #require(chat.chatRecords[conversation.id])
        let result = try #require(conversation.orderedMessages.first { $0.role == .tool })
        #expect(record.toolResult(at: result.index) == .failed && record.wasRefused(at: result.index) == refused)
    }

    @Test func stopWhileAQuestionWaitsIsNotADecline() async throws {
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [.init(content: "", toolCalls: [Self.note("n1")])],
                                            fallback: .init(content: "Never asked."))
        let (chat, container) = try Self.viewModel(service, plugins: [NotesPlugin(log: log)])
        chat.draft = "Note groceries"
        chat.send()
        try await Self.waitUntil { chat.toolApprovals.current(for: chat.selectedID) != nil }
        chat.stop()
        await chat.waitUntilIdle()

        #expect(chat.toolApprovals.pending.isEmpty)
        #expect(log.titles.isEmpty)
        #expect(service.requests.count == 1)
        let stored = try ChatViewModelTests.storedMessages(container)
        let result = try #require(stored.last { $0.role == .tool })
        #expect(result.content.hasPrefix("Stopped before"))
        #expect(!result.content.contains("declined"))
    }

    // MARK: Settings > Tools

    @Test func theSettingsRegistryListsEveryPluginWhateverTheChips() throws {
        let (chat, _) = try Self.viewModel(ScriptedEngineService(replies: []), tools: StubToolbox(),
                                           plugins: [NotesPlugin(log: NotesLog())])
        #expect(!chat.webEnabled && !chat.filesEnabled)

        let registry = chat.settingsRegistry()
        #expect(registry.plugins.map(\.id) == ["web", "files", "notes"])
        let names = Set(registry.plugins.flatMap(\.tools).map(\.name))
        #expect(names.isSuperset(of: ["web_search", "open_page", "search_files", "create_note"]))
        // The Web plugin needs the Web chip in an answer, Files the Files chip.
        #expect(registry.plugins.first { $0.id == "web" }?.chip == .web)
        #expect(registry.plugins.first { $0.id == "files" }?.chip == .files)
    }

    // MARK: Thinking per chat

    @Test func theChatsThinkingChoiceReachesEachRequestAndIsLogged() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "One."), .init(content: "Two."),
                                                      .init(content: "Three.")])
        let (chat, container) = try Self.viewModel(service)
        try #require(chat.model.supportsThinking)
        await Self.ask(chat, "First")
        #expect(service.requests[0].options.thinking == nil)

        chat.setThinking(false)
        #expect(chat.thinking == false)
        await Self.ask(chat, "Second")
        #expect(service.requests[1].options.thinking == false)

        chat.setThinking(nil)
        await Self.ask(chat, "Third")
        #expect(service.requests[2].options.thinking == nil)

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(record.rewrites.contains(ChatRecord.thinkingChanged(false)))
        #expect(record.rewrites.contains(ChatRecord.thinkingChanged(nil)))
        // Saved with the chat.
        chat.setThinking(true)
        let saved = try #require(try ModelContext(container).fetch(FetchDescriptor<Conversation>()).first?.recordJSON)
        #expect(try JSONDecoder().decode(ChatRecord.self, from: saved).thinking == true)
        chat.newChat()
        #expect(chat.thinking == nil)
        chat.select(id)
        #expect(chat.thinking == true)
    }

    @Test func aNewChatStartsWithItsThinkingChoiceWithoutARewrite() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "One.")])
        let (chat, _) = try Self.viewModel(service)
        chat.setThinking(true)
        await Self.ask(chat, "First")

        #expect(service.requests[0].options.thinking == true)
        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(record.thinking == true)
        #expect(!record.rewrites.contains(ChatRecord.thinkingChanged(true)))
    }

    @Test func modelsWithoutAThinkingSwitchKeepTheirDefault() async throws {
        let fixed = AppModel.engineModels.filter { !$0.supportsThinking }
        #expect(fixed == [.k2Horizon_3_7b, .museGlimmer30B])
        for model in fixed {
            #expect(AppSettings(store: InMemorySettingsStore(["thinkingByDefault": true])).thinking(for: model) == nil)
        }
        // Exercise the separate injected Apple route without invoking the
        // system model.
        let (routing, _, _, _) = AppleChatTests.routing()
        let (chat, _) = try Self.viewModel(routing)
        let model = AppModel.apple
        chat.refreshModels()
        for _ in 0..<500 where chat.option(for: model)?.availability != .ready {
            try await Task.sleep(for: .milliseconds(2))
        }
        chat.selectModel(model)
        try #require(chat.model == model)
        chat.setThinking(true)
        #expect(chat.thinking == nil)
    }

    // MARK: A write still running when the answer stopped

    @Test(arguments: [false, true])
    func aRetryDoesNotLoseTheOutcomeOfAnEarlierWrite(_ settlesDuringRetry: Bool) async throws {
        var refusal = ScriptedEngineService.Reply(content: "", error: .loadFailed("Synthetic refusal"))
        refusal.updates = []
        let paused = ScriptedEngineService.Reply(content: "Unused", delay: .seconds(30))
        let service = ScriptedEngineService(replies: [
            settlesDuringRetry ? paused : refusal, .init(content: "Replacement")
        ])
        let (chat, container) = try Self.viewModel(service)
        let store = chat.store
        let saved = try store.createConversation(model: .gemma4_12b, isPrivate: true)
        let other = try store.createConversation(model: .gemma4_12b)
        let call = Self.note("earlier")
        try store.append(to: saved, role: .user, content: "Save groceries")
        try store.append(to: saved, role: .assistant, content: "") { $0.toolCalls = [call] }
        let receipt = try store.append(to: saved, role: .tool, content: "Pending") {
            $0.toolCallID = call.id
            $0.toolName = call.name
            $0.finishRawValue = ChatAction.pending.rawValue
        }
        let stopped = try store.append(to: saved, role: .assistant, content: "") {
            $0.finishRawValue = ChatFinish.cancelled.rawValue
            $0.steps = [.elapsed(seconds: 1)]
        }
        let question = try store.append(to: saved, role: .user, content: "Which day?")
        let old = try store.append(to: saved, role: .assistant, content: "Friday")
        let oldID = old.id
        var record = ChatRecord()
        record.markToolResult(.notRun, at: receipt.index)
        record.add("Belongs to Friday", after: old.index)
        try store.update(saved) { $0.recordJSON = record.saved }
        chat.select(saved.id)
        let text = "Saved the note Groceries."
        var result = ToolCallResult(call: call, status: .ran,
                                    outcome: ToolOutcome(content: text, steps: [.search("Groceries", results: 1)]),
                                    fullContent: text, presentation: .init(title: "Save a note", summary: "Groceries"))
        result.writeReceiptID = receipt.id
        if !settlesDuringRetry { chat.toolFinishedLater(result, conversationID: saved.id) }
        chat.regenerate()
        if settlesDuringRetry {
            try await Self.waitUntil { service.requests.count == 1 }
            chat.toolFinishedLater(result, conversationID: saved.id)
            #expect(chat.messages.first { $0.id == stopped.id }?.steps.first?.query == "Groceries")
            chat.select(other.id)
            #expect(chat.messages.isEmpty)
            chat.select(saved.id)
            #expect(chat.messages.last?.id == question.id)
            chat.stop()
        }
        await chat.waitUntilIdle()
        try #require(service.requests.count == 1 && chat.messages.last?.id == oldID)
        let reader = ConversationStore(context: ModelContext(container))
        let reopened = try #require(try reader.conversation(id: saved.id))
        let bytes = try #require(reopened.recordJSON)
        let durable = try JSONDecoder().decode(ChatRecord.self, from: bytes)
        #expect(durable.notes[old.index] == ["Belongs to Friday"])
        #expect(reopened.orderedMessages.first { $0.id == receipt.id }?.finishRawValue == ChatAction.settled.rawValue)
        #expect(durable.toolResult(at: receipt.index) == .done)
        #expect(ChatWriteIntent.repeated(call, in: reopened.orderedMessages, record: durable))
        #expect(chat.chatRecords[saved.id]?.toolResult(at: receipt.index) == .done)
        chat.regenerate()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2)
        let prompt = service.requests[1].turns.compactMap(\.content).joined(separator: "\n")
        #expect(prompt.contains("was still running when an earlier answer stopped"))
        #expect(!prompt.contains("Belongs to Friday"))
        #expect(chat.messages.last?.content == "Replacement")
        #expect(chat.takeLateNotes(conversationID: saved.id).isEmpty)
    }

    @Test func aWriteThatFinishesAfterStopIsReportedBeforeTheNextRequest() async throws {
        let log = NotesLog()
        let started = FakeEngineLatch()
        let release = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("n1")]),
            .init(content: "It is saved."),
        ])
        let (chat, container) = try Self.viewModel(service, plugins: [
            NotesPlugin(log: log, started: started, release: release),
        ])
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Note groceries"
        chat.send()
        try await started.wait()
        chat.stop()
        await chat.waitUntilIdle()

        // Stopped while the write ran: the model reads that its outcome is
        // not known yet, and the write goes on.
        let stored = try ChatViewModelTests.storedMessages(container)
        let pending = try #require(stored.last { $0.role == .tool })
        #expect(pending.content.contains("was still running when the answer stopped"))
        #expect(pending.finishRawValue == ChatAction.pending.rawValue)
        chat.regenerate()
        #expect(chat.errorMessage?.contains("no confirmed result") == true)
        #expect(!chat.isGenerating)
        #expect(log.titles.isEmpty)

        release.open()
        try await Self.waitUntil { log.titles == ["Groceries"] }
        // The stopped answer's steps show what it did.
        try await Self.waitUntil { chat.messages.last?.steps.contains { $0.query == "Groceries" } == true }

        let settled = try #require(try ChatViewModelTests.storedMessages(container).first { $0.id == pending.id })
        #expect(settled.finishRawValue == ChatAction.settled.rawValue)
        #expect(settled.content == "Saved the note Groceries.")
        await Self.ask(chat, "Did it work?")
        let request = try #require(service.requests.last)
        let told = request.turns.compactMap(\.content).joined(separator: "\n")
        #expect(told.contains("was still running when an earlier answer stopped"))
        #expect(told.contains("Saved the note Groceries."))
        #expect(chat.messages.last?.content == "It is saved.")
    }
}

/// Web pages by query, numbered from 1 in each result as the web toolbox
/// does; the chat gives them their chat numbers.
struct PagesToolbox: ChatToolbox, ChatToolboxProvider {
    static let pages = ["first": ["a", "b"], "second": ["b", "c"], "third": ["d"]]

    nonisolated static func url(_ page: String) -> URL { URL(string: "https://pages.example/\(page)")! }

    func systemPrompt(now: Date) -> String? { "Use the tools." }

    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome {
        let query = call.arguments[string: "query"] ?? ""
        let found = Self.pages[query] ?? []
        let lines = found.enumerated().map { "[\($0.offset + 1)] Page \($0.element.uppercased())" }
        return ToolOutcome(content: lines.joined(separator: "\n"),
                           steps: [.search(query, results: found.count)],
                           citations: found.enumerated().map {
                               ChatCitation(number: $0.offset + 1, url: Self.url($0.element),
                                            title: "Page \($0.element.uppercased())")
                           })
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

/// The notes a test plugin saved.
final class NotesLog: Sendable {
    private let saved = Mutex<[String]>([])
    var titles: [String] { saved.withLock { $0 } }
    func add(_ title: String) { saved.withLock { $0.append(title) } }
}

/// `create_note`, a change: asks first in Ask first, refused in Read only.
/// With latches, it waits for `release` once started.
struct NotesPlugin: ToolPlugin {
    let log: NotesLog
    var started: FakeEngineLatch?
    var release: FakeEngineLatch?

    var id: String { "notes" }
    var title: String { "Notes" }
    var symbol: String { "note.text" }
    var tools: [ToolSpec] {
        [ToolSpec(definition: ToolDefinition(
            name: "create_note", description: "Saves a note",
            parameters: .object(["type": .string("object"),
                                 "properties": .object(["title": .object(["type": .string("string")])]),
                                 "required": .array([.string("title")])])),
            effect: .changes, title: "Save a note")]
    }

    func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? { Session(plugin: self) }

    struct Session: ToolSession {
        let plugin: NotesPlugin

        func systemPrompt(now: Date) -> String? { nil }

        func run(_ call: ToolCall, context: ToolRunContext) async -> ToolOutcome {
            let title = call.arguments[string: "title"] ?? ""
            plugin.started?.open()
            if let release = plugin.release { try? await release.wait() }
            plugin.log.add(title)
            return ToolOutcome(content: "Saved the note \(title).", steps: [.search(title, results: 1)])
        }
    }
}
