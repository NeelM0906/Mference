import Foundation
import Mference
import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

/// A toolbox that answers every call with one fixed source.
struct StubToolbox: ChatToolbox, ChatToolboxProvider {
    func systemPrompt(now: Date) -> String? { "Use the tools." }

    var definitions: [ToolDefinition] {
        [ToolDefinition(name: "web_search", description: "Search", parameters: .object(["type": .string("object")]))]
    }

    func run(_ call: ToolCall) async -> ToolOutcome {
        ToolOutcome(content: "[1] Oakline Duo sale, $499",
                    steps: [.search("oakline duo sale", results: 3)],
                    citations: [ChatCitation(number: 1, url: URL(string: "https://oakline.example/sale")!,
                                             title: "Oakline Duo sale")])
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

/// Needs consent until granted.
@MainActor final class ConsentTools: ChatToolboxProvider {
    var granted = false
    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { !granted }
    func grantWebConsent() { granted = true }
}

/// A toolbox whose tool runs until it is cancelled.
struct HangingToolbox: ChatToolbox, ChatToolboxProvider {
    let started: FakeEngineLatch

    func systemPrompt(now: Date) -> String? { nil }
    var definitions: [ToolDefinition] { StubToolbox().definitions }

    func run(_ call: ToolCall) async -> ToolOutcome {
        started.open()
        try? await Task.sleep(for: .seconds(30))
        return ToolOutcome(content: "interrupted")
    }

    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { self }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
}

@MainActor
@Suite struct ChatViewModelTests {
    static func fakeService(_ script: FakeEngineScript,
                            journal: FakeEngineJournal = FakeEngineJournal()) -> EngineService {
        let scripts = Dictionary(uniqueKeysWithValues: AppModel.allCases.map { ($0.modelID, script) })
        let native = FakeEngineBackend(engine: .mference, journal: journal, scripts: scripts)
        let llama = FakeEngineBackend(engine: .llamaCpp, journal: journal, scripts: scripts)
        let catalog = EngineCatalog(models: AppModel.allCases.map { model in
            FakeEngineBackend.descriptor(id: model.modelID,
                                         engine: model.engineLabel == "llama.cpp" ? .llamaCpp : .mference,
                                         product: EngineProductSlot(modelID: model.modelID))
        })
        return EngineService(discover: { catalog }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [native, llama], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
    }

    static func viewModel(_ service: any EngineServicing,
                          tools: (any ChatToolboxProvider)? = nil) throws -> (ChatViewModel, ModelContainer) {
        let container = try AppModelContainer.inMemory()
        let model = ChatViewModel(service: service, store: ConversationStore(container: container), tools: tools)
        return (model, container)
    }

    static func storedMessages(_ container: ModelContainer) throws -> [StoredMessage] {
        try ModelContext(container).fetch(FetchDescriptor<StoredMessage>(sortBy: [SortDescriptor(\.index)]))
    }

    @Test @MainActor func sourceReviewUsesAnUnsentPrivateDraft() throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let chat = ChatViewModel(service: ScriptedEngineService(status: WeekAnswererTests.miniCPMResident,
                                                                fallback: .init(content: "Unused")), store: store)
        chat.draft = "Preserve this"
        #expect(!chat.prepareReview(goal: "Review", sources: ["Email"]))
        #expect(chat.draft == "Preserve this")
        chat.draft = ""
        #expect(!chat.prepareReview(goal: "Review", sources: []))
        #expect(chat.prepareReview(goal: "Review", sources: ["Email", "Transcript"]))
        #expect(chat.isPrivate && !chat.webEnabled && !chat.filesEnabled)
        #expect(chat.permissionMode == .readOnly)
        #expect(chat.draft.contains("[Source 1] Email") && chat.draft.contains("[Source 2] Transcript"))
        #expect(try store.conversations().isEmpty)
    }

    @Test func sendStreamsThroughTheEngineAndSavesBothMessages() async throws {
        let service = Self.fakeService(FakeEngineScript(events: [.reasoning("Let me think."), .content("Hello"),
                                                                 .content(" world")]))
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Say hello"
        chat.send()
        #expect(chat.isGenerating)
        #expect(chat.draft.isEmpty)
        await chat.waitUntilIdle()

        #expect(!chat.isGenerating)
        #expect(chat.streaming == nil)
        #expect(chat.errorMessage == nil)
        #expect(chat.messages.map(\.content) == ["Say hello", "Hello world"])
        #expect(chat.messages.last?.reasoning == "Let me think.")
        #expect(chat.messages.last?.model == .gemma4_12b)
        #expect(chat.messages.last?.finish == .stop)
        let stored = try Self.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant])
        try #require(stored.count == 2)
        #expect(chat.contextUsage?.window == 4_096)
        #expect(stored[1].reasoning == "Let me think.")
        #expect(stored[1].completionTokens == 3)
        #expect(chat.title == "Say hello")
        #expect(chat.groups.groups.first?.rows.first?.title == "Say hello")
    }

    @Test func stopKeepsThePartialAnswer() async throws {
        let reached = FakeEngineLatch()
        let service = Self.fakeService(FakeEngineScript(
            events: [.content("Partial"), .content(" answer"), .content(" never")],
            holdAfterEvents: 2, holdReached: reached, holdGate: FakeEngineLatch()))
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Long question"
        chat.send()
        try await reached.wait()
        await waitUntil("the partial answer", timeout: .seconds(5)) { chat.streaming?.content == "Partial answer" }
        chat.stop()
        await chat.waitUntilIdle()

        #expect(!chat.isGenerating)
        #expect(chat.errorMessage == nil)
        let stored = try Self.storedMessages(container)
        #expect(stored.count == 2)
        #expect(stored[1].content == "Partial answer")
        #expect(stored[1].finish == .cancelled)
        #expect(chat.messages.last?.finish == .cancelled)
        #expect(service.status.isGenerating == false)
    }

    @Test func regenerateReplacesTheLastAnswer() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "First"), .init(content: "Second")])
        let (chat, container) = try Self.viewModel(service)
        let day = Date(timeIntervalSince1970: 1_800_000_000)
        chat.now = { day }
        chat.draft = "Question"
        chat.send()
        await chat.waitUntilIdle()
        chat.regenerate()
        await chat.waitUntilIdle()

        #expect(chat.messages.map(\.content) == ["Question", "Second"])
        #expect(try Self.storedMessages(container).map(\.content) == ["Question", "Second"])
        #expect(service.requests.count == 2)
        // The question as first sent, its date note included.
        #expect(service.requests[1].turns.filter { $0.role != .system }.map(\.content)
                == ["Question\n\n" + ChatSystemPrompt.dateNote(now: day)])
    }

    @Test func reasoningIsReplayedInHistory() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Paris.", reasoning: "Capital of France.")])
        let (chat, _) = try Self.viewModel(service)
        chat.draft = "Capital of France?"
        chat.send()
        await chat.waitUntilIdle()
        chat.draft = "And Spain?"
        chat.send()
        await chat.waitUntilIdle()

        let history = service.requests[1].turns.filter { $0.role != .system }
        #expect(history.map(\.role) == [.user, .assistant, .user])
        #expect(history[1].reasoning == "Capital of France.")
        #expect(history[1].content == "Paris.")
    }

    @Test func tokenUpdatesAreBatched() async throws {
        let text = String(repeating: "x", count: 400)
        let service = ScriptedEngineService(replies: [.init(content: text, chunk: 1)])
        let (chat, _) = try Self.viewModel(service)
        chat.draft = "Write a lot"
        chat.send()
        await chat.waitUntilIdle()

        #expect(chat.messages.last?.content == text)
        #expect(chat.flushCount >= 1)
        #expect(chat.flushCount < 100, "\(chat.flushCount) view updates for 400 tokens")
    }

    @Test func streamingTextReachesTheView() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "abcdef", chunk: 1, delay: .milliseconds(20))])
        let (chat, _) = try Self.viewModel(service)
        chat.flushInterval = .milliseconds(10)
        chat.draft = "Go"
        chat.send()
        var seen: Set<String> = []
        while chat.isGenerating {
            if let text = chat.streaming?.content { seen.insert(text) }
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(seen.contains { !$0.isEmpty && $0 != "abcdef" }, "no intermediate text: \(seen)")
        #expect(chat.messages.last?.content == "abcdef")
    }

    @Test func errorsUseTheServiceMessage() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "", error: .busy)])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Hello"
        chat.send()
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == EngineServiceError.busy.userMessage)
        #expect(chat.canRetryAfterError)
        chat.errorMessage = nil
        #expect(!chat.canRetryAfterError)
        #expect(try Self.storedMessages(container).map(\.role) == [.user])
    }

    @Test func toolLoopStoresHistoryAndShowsOneAnswerWithSources() async throws {
        let call = ToolCall(id: "call-1", name: "web_search", arguments: .object(["query": .string("oakline duo sale")]),
                            argumentsJSON: #"{"query":"oakline duo sale"}"#)
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: "I should search.", toolCalls: [call]),
            .init(content: "The Oakline Duo is on sale [1]."),
        ])
        let (chat, container) = try Self.viewModel(service, tools: StubToolbox())
        let fixed = Date(timeIntervalSince1970: 1_800_000_000)
        chat.now = { fixed }
        chat.setWebEnabled(true)
        chat.draft = "Is the Oakline Duo on sale?"
        chat.send()
        await chat.waitUntilIdle()

        let stored = try Self.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored[1].toolCalls == [call])
        #expect(stored[2].toolCallID == "call-1")
        #expect(stored[3].citations.map(\.number) == [1])
        #expect(stored[3].steps.filter { $0.kind != .elapsed } == [.search("oakline duo sale", results: 3)])
        #expect(stored[3].steps.last?.kind == .elapsed)

        #expect(chat.messages.count == 2)
        #expect(chat.messages[1].content == "The Oakline Duo is on sale [1].")
        #expect(chat.messages[1].stepsTitle == "1 search")

        let second = service.requests[1]
        #expect(second.turns.first?.role == .system)
        #expect(second.turns.map(\.role) == [.system, .user, .assistant, .tool])
        #expect(second.turns[2].reasoning == "I should search.")
        #expect(second.options.tools.map(\.name) == ["web_search"])
    }

    @Test func deletingTheChatBeingAnsweredStopsItFirst() async throws {
        let reached = FakeEngineLatch()
        let service = Self.fakeService(FakeEngineScript(
            events: [.content("Partial"), .content(" never")],
            holdAfterEvents: 1, holdReached: reached, holdGate: FakeEngineLatch()))
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Question"
        chat.send()
        let id = try #require(chat.selectedID)
        try await reached.wait()
        await chat.delete(id)

        #expect(!chat.isGenerating)
        #expect(chat.selectedID == nil)
        #expect(chat.groups.groups.isEmpty)
        #expect(try Self.storedMessages(container).isEmpty)
        #expect(try ModelContext(container).fetch(FetchDescriptor<Conversation>()).isEmpty)
    }

    @Test func stoppingDuringToolsAnswersEveryCall() async throws {
        let calls = [
            ToolCall(id: "a", name: "web_search", arguments: .object([:]), argumentsJSON: "{}"),
            ToolCall(id: "b", name: "web_search", arguments: .object([:]), argumentsJSON: "{}"),
        ]
        let started = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [.init(content: "", toolCalls: calls)])
        let (chat, container) = try Self.viewModel(service, tools: HangingToolbox(started: started))
        chat.draft = "Search twice"
        chat.send()
        try await started.wait()
        chat.stop()
        await chat.waitUntilIdle()

        let stored = try Self.storedMessages(container)
        // The stopped answer is kept (PR #301 review): the chat shows it
        // stopped, not nothing.
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .tool, .assistant])
        #expect(stored[2].toolCallID == "a")
        #expect(stored[3].toolCallID == "b")
        #expect(stored[3].content == "Stopped.")
        #expect(stored[4].finish == .cancelled)
        #expect(chat.messages.last?.isStoppedBeforeAnswering == true)
        #expect(chat.errorMessage == nil)
    }

    @Test func webAsksForConsentOnce() throws {
        let tools = ConsentTools()
        let (chat, _) = try Self.viewModel(ScriptedEngineService(), tools: tools)
        chat.setWebEnabled(true)
        #expect(chat.webConsentRequested)
        #expect(!chat.webEnabled)
        chat.declineWebConsent()
        #expect(!chat.webConsentRequested)
        #expect(!chat.webEnabled)
        chat.setWebEnabled(true)
        chat.confirmWebConsent()
        #expect(tools.granted)
        #expect(chat.webEnabled)
        chat.setWebEnabled(false)
        chat.setWebEnabled(true)
        #expect(!chat.webConsentRequested)
        #expect(chat.webEnabled)
    }

    @Test func aNewChatStartsWithWebOff() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "One"), .init(content: "Two")])
        let (chat, _) = try Self.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "First"
        chat.send()
        await chat.waitUntilIdle()
        let first = try #require(chat.selectedID)

        for isPrivate in [false, true] {
            chat.newChat(isPrivate: isPrivate)
            #expect(!chat.webEnabled)
        }
        chat.draft = "Second, private"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.last?.options.tools.isEmpty == true)
        #expect(chat.selectedConversation?.webEnabled == false)

        chat.select(first)
        #expect(chat.webEnabled)
    }

    @Test func answersKeepOnlyTheSourcesTheyCite() async throws {
        let call = ToolCall(id: "c", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [call]),
            .init(content: "No sources cited here."),
        ])
        let (chat, _) = try Self.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Q"
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.messages.last?.citations.isEmpty == true)
        #expect(chat.messages.last?.steps.filter { $0.kind != .elapsed }.count == 1)
    }

    @Test func everyAnswerStartsWithTheMferenceBasePrompt() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Hello.")])
        let (chat, _) = try Self.viewModel(service)
        let fixed = Date(timeIntervalSince1970: 1_800_000_000)
        chat.now = { fixed }
        chat.draft = "Hi"
        chat.send()
        await chat.waitUntilIdle()
        let turns = service.requests[0].turns
        #expect(turns.map(\.role) == [.system, .user])
        // The date is a note in the question, so the system turn stays the
        // same from answer to answer (prompt-prefix reuse).
        #expect(turns[0].content == ChatSystemPrompt.base(model: chat.model))
        #expect(turns[1].content == "Hi\n\n" + ChatSystemPrompt.dateNote(now: fixed))
    }

    @Test func basePromptNamesMferenceTheModelAndTheReplyLanguage() {
        let fixed = Date(timeIntervalSince1970: 1_800_000_000)
        for model in AppModel.allCases {
            let prompt = ChatSystemPrompt.text(model: model, now: fixed)
            #expect(prompt.hasPrefix("You are Mference, a private assistant running entirely on this Mac."))
            #expect(prompt.contains("the \(model.shortName) model"))
            // The date in the Mac's own calendar and digits, whatever the locale.
            #expect(prompt.contains("Today is \(fixed.formatted(.dateTime.weekday(.wide).day().month(.wide).year()))."))
            #expect(prompt.contains("reply in the language the person writes in"))
            #expect(prompt.contains("turns on web search") == model.isEngineModel)
            // The app's own models get the same base without the date.
            let date = fixed.formatted(.dateTime.weekday(.wide).day().month(.wide).year())
            #expect(ChatSystemPrompt.base(model: model) == prompt.replacingOccurrences(of: " Today is \(date).", with: ""))
            #expect(!ChatSystemPrompt.base(model: model).contains("Today is"))
        }
    }

    @Test func whitespaceReasoningIsNotDisclosed() {
        let empty = ChatMessageItem(role: .assistant, content: "Answer", reasoning: "\n\n")
        #expect(empty.stepsTitle == nil)
        let real = ChatMessageItem(role: .assistant, content: "Answer", reasoning: "Let me check.")
        #expect(real.stepsTitle == "Reasoning")
    }

    @Test func toolsAreWithheldWhenWebIsOff() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Offline answer.")])
        let (chat, _) = try Self.viewModel(service, tools: StubToolbox())
        chat.draft = "Hi"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests[0].options.tools.isEmpty)
        // Only the base prompt: no tool prompt without web.
        #expect(service.requests[0].turns.map(\.role) == [.system, .user])
        #expect(service.requests[0].turns[0].content?.contains("Use the tools.") == false)
    }

    @Test func enabledMemoriesReachTheModelAsASystemTurn() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Noted.")])
        let container = try AppModelContainer.inMemory()
        let memory = MemoryStore(container: container)
        _ = try memory.add("I live in Lisbon.")
        let off = try #require(try memory.add("I am vegetarian."))
        try memory.setEnabled(off, false)
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        chat.draft = "Where should I eat tonight?"
        chat.send()
        await chat.waitUntilIdle()
        let turns = service.requests[0].turns
        #expect(turns.map(\.role) == [.system, .user])
        #expect(turns[0].content?.contains("- I live in Lisbon.") == true)
        #expect(turns[0].content?.contains("vegetarian") == false)
    }

    @Test func memoryJoinsTheToolPromptInOneSystemTurn() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Answer.")])
        let container = try AppModelContainer.inMemory()
        _ = try MemoryStore(container: container).add("My name is Sam.")
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container), tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Q"
        chat.send()
        await chat.waitUntilIdle()
        let turns = service.requests[0].turns
        #expect(turns.map(\.role) == [.system, .user])
        #expect(turns[0].content?.hasPrefix("You are Mference") == true)
        #expect(turns[0].content?.contains("\n\nUse the tools.\n\n") == true)
        #expect(turns[0].content?.contains("- My name is Sam.") == true)
    }

    @Test func memoryPromptIsBounded() throws {
        #expect(ChatMemoryPrompt.text(facts: []) == nil)
        #expect(ChatMemoryPrompt.text(facts: ["  "]) == nil)
        let many = (0..<200).map { "Fact number \($0) " + String(repeating: "x", count: 60) }
        let text = try #require(ChatMemoryPrompt.text(facts: many))
        let lines = text.split(separator: "\n").filter { $0.hasPrefix("- ") }
        #expect(lines.count <= ChatMemoryPrompt.maxFacts)
        #expect(lines.reduce(0) { $0 + $1.count + 1 } <= ChatMemoryPrompt.maxCharacters + 1)
        #expect(lines.first?.contains("Fact number 0 ") == true)
    }

    @MainActor final class DefaultModelBox {
        var model: AppModel
        init(_ model: AppModel) { self.model = model }
    }

    @Test func newChatsStartWithTheDefaultModel() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Hi.")])
        let container = try AppModelContainer.inMemory()
        let preferred = DefaultModelBox(.minicpm5_15b)
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 defaultModel: { preferred.model })
        #expect(chat.model == .minicpm5_15b)
        chat.start()
        try await ChatPipelineTests.waitUntil { chat.option(for: .swiftQwen4)?.availability == .ready }

        chat.draft = "Hello"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests[0].model == .minicpm5_15b)

        // Settings changes the default; the next new chat uses it.
        preferred.model = .swiftQwen4
        chat.newChat()
        #expect(chat.model == .swiftQwen4)
        chat.stopObserving()
    }

    /// The backstop (far above any real task; lowered here) ends tool use;
    /// the tools stay listed, so the prompt prefix holds. A model that keeps
    /// calling is answered "Not run" and the answer ends cut off with Answer
    /// now, never an error.
    @Test func theToolRoundBackstopEndsInAnAnswerState() async throws {
        let call = ToolCall(id: "c", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(fallback: .init(content: "", toolCalls: [call]))
        let (chat, _) = try Self.viewModel(service, tools: StubToolbox())
        chat.maxToolRounds = 2
        chat.setWebEnabled(true)
        chat.draft = "Loop"
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count >= 3)
        #expect(service.requests[1].options.tools.isEmpty == false)
        #expect(service.requests.allSatisfy { $0.options.tools == service.requests[0].options.tools })
        #expect(service.requests[2].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
        // Two rounds of calls answered "Not run" after the end, then cut off.
        #expect(service.requests.count == 5)
        #expect(chat.errorMessage == nil)
        #expect(chat.messages.last?.endedWithoutAnswer == true)
        #expect(chat.canAnswerNow)
    }

    // MARK: Thinking past the length cap

    static let longThinking = String(repeating: "Consider the loop invariant again. ", count: 400)

    @Test func thinkingPastTheCapStillEndsInAnAnswer() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length),
            .init(content: "Use a binary search.", reasoning: "\n\n")])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Fix my search code"
        chat.send()
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        try #require(service.requests.count == 2)
        let answerPhase = service.requests[1]
        #expect(answerPhase.options.thinking == false)
        #expect(answerPhase.options.tools.isEmpty)
        // The cut-off thinking reaches the answer phase as notes on the last turn, bounded.
        let last = try #require(answerPhase.turns.last)
        #expect(last.role == .user)
        #expect(last.content?.hasPrefix("Fix my search code") == true)
        #expect(last.content?.contains("Consider the loop invariant again.") == true)
        let lastContent = try #require(last.content)
        #expect(lastContent.count < ChatThinkingCutoff.notesLimit + 1_000)
        #expect(answerPhase.turns.count == service.requests[0].turns.count)

        let answer = try #require(chat.messages.last)
        #expect(answer.content == "Use a binary search.")
        #expect(answer.finish == .stop)
        #expect(answer.reasoning?.hasPrefix(Self.longThinking) == true)
        #expect(!answer.endedWithoutAnswer)
        let stored = try Self.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant])
        #expect(stored[1].content == "Use a binary search.")
        #expect(stored[1].finish == .stop)
        // The person's message is stored as they wrote it; the notes were for one request only.
        #expect(stored[0].content == "Fix my search code")
    }

    @Test func thinkingPastTheCapTwiceShowsTheCutOffState() async throws {
        // Through the real service path: 4,100 reasoning tokens against the 4,096 cap, every time.
        let journal = FakeEngineJournal()
        let service = Self.fakeService(FakeEngineScript(
            events: Array(repeating: .reasoning("hmm "), count: 4_100)), journal: journal)
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "A long question"
        chat.send()
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        // The first request and one answer request, then the cut-off state: no loop.
        let generations = journal.entries.filter { if case .generationStarted = $0 { true } else { false } }
        #expect(generations.count == 2)
        let answer = try #require(chat.messages.last)
        #expect(answer.role == .assistant)
        #expect(answer.content.isEmpty)
        #expect(answer.finish == .length)
        #expect(answer.endedWithoutAnswer)
        #expect(chat.canAnswerNow)
        let stored = try Self.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant])
        #expect(stored[1].finish == .length)
    }

    @Test func anEmptyAnswerAfterTheCapIsStoredEmptyAndCutOff() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length),
            .init(content: "\n\n")])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "A long question"
        chat.send()
        await chat.waitUntilIdle()

        try #require(service.requests.count == 2)
        let answer = try #require(chat.messages.last)
        #expect(answer.content == "")
        #expect(answer.finish == .length)
        #expect(answer.endedWithoutAnswer)
        let stored = try #require(try Self.storedMessages(container).last)
        #expect(stored.content == "")
        #expect(stored.finish == .length)
    }

    @Test func answerNowReplacesTheCutOffAnswer() async throws {
        let cut = ScriptedEngineService.Reply(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length)
        let service = ScriptedEngineService(replies: [cut, cut, .init(content: "Here is the fix.")])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Fix my search code"
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.messages.last?.endedWithoutAnswer == true)
        #expect(chat.canAnswerNow)

        chat.answerNow()
        await chat.waitUntilIdle()

        try #require(service.requests.count == 3)
        let request = service.requests[2]
        #expect(request.options.thinking == false)
        #expect(request.options.tools.isEmpty)
        #expect(request.turns.filter { $0.role == .assistant }.isEmpty)
        #expect(request.turns.last?.content?.contains("Consider the loop invariant again.") == true)
        #expect(chat.messages.map(\.content) == ["Fix my search code", "Here is the fix."])
        #expect(chat.messages.last?.reasoning?.contains("Consider the loop invariant again.") == true)
        #expect(!chat.canAnswerNow)
        #expect(try Self.storedMessages(container).map(\.content) == ["Fix my search code", "Here is the fix."])
    }

    @Test func thinkingThatStopsWithoutAnAnswerAlsoGetsOne() async throws {
        // Seen on Qwen 4: a short think block, then end of turn with no answer text.
        let service = ScriptedEngineService(replies: [
            .init(content: "\n\n", reasoning: "The user wants step 3 in more detail."),
            .init(content: "Step 3 in detail: ...")])
        let (chat, _) = try Self.viewModel(service)
        chat.draft = "Elaborate step 3"
        chat.send()
        await chat.waitUntilIdle()

        try #require(service.requests.count == 2)
        #expect(service.requests[1].options.thinking == false)
        #expect(service.requests[1].turns.last?.content?.contains("The user wants step 3 in more detail.") == true)
        #expect(chat.messages.last?.content == "Step 3 in detail: ...")
        #expect(chat.messages.last?.finish == .stop)
    }

    @Test func anAnswerThatStopsEmptyTwiceShowsAnswerNow() async throws {
        let empty = ScriptedEngineService.Reply(content: "", reasoning: "Thinking briefly.")
        let service = ScriptedEngineService(replies: [empty, empty, .init(content: "Now the answer.")])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Elaborate step 3"
        chat.send()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        let answer = try #require(chat.messages.last)
        #expect(answer.content.isEmpty)
        #expect(answer.finish == .stop)
        #expect(answer.endedWithoutAnswer)
        #expect(chat.canAnswerNow)

        chat.answerNow()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 3)
        #expect(chat.messages.map(\.content) == ["Elaborate step 3", "Now the answer."])
        #expect(try Self.storedMessages(container).map(\.content) == ["Elaborate step 3", "Now the answer."])
    }

    @Test func theAnswerRequestAfterToolsAsksInAUserTurn() async throws {
        let call = ToolCall(id: "c1", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: "Search first.", toolCalls: [call]),
            .init(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length),
            .init(content: "The Oakline Duo [1].")])
        let (chat, _) = try Self.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        await chat.waitUntilIdle()

        try #require(service.requests.count == 3)
        // The answer request keeps the round's tools: the system turn still asks for them, and
        // a call to a tool that was not offered fails in the engine's parser.
        #expect(service.requests[1].options.tools.isEmpty == false)
        #expect(service.requests[2].options.tools == service.requests[1].options.tools)
        #expect(service.requests[2].options.thinking == false)
        let turns = service.requests[2].turns.filter { $0.role != .system }
        try #require(turns.map(\.role) == [.user, .assistant, .tool, .user])
        // The tool result reaches the model as the tool returned it, then the answer-only note.
        #expect(turns[2].content == "[1] Oakline Duo sale, $499\n\n" + ChatViewModel.answerOnlyNote)
        #expect(turns[3].content?.contains("Consider the loop invariant again.") == true)
        #expect(chat.messages.last?.content == "The Oakline Duo [1].")
        #expect(chat.messages.last?.citations.map(\.number) == [1])
    }

    @Test func aSearchFromTheAnswerRequestRunsAsAToolRound() async throws {
        // The model thought past the cap before its first search; with thinking off it searches now.
        let call = ToolCall(id: "c1", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length),
            .init(content: "", toolCalls: [call]),
            .init(content: "The Oakline Duo [1].")])
        let (chat, container) = try Self.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        try #require(service.requests.count == 3)
        #expect(service.requests[1].options.tools.isEmpty == false)
        #expect(service.requests[1].options.thinking == false)
        // The next round is an ordinary one, with the tool result in history.
        #expect(service.requests[2].options.thinking == nil)
        #expect(service.requests[2].turns.last?.role == .tool)
        #expect(chat.messages.last?.content == "The Oakline Duo [1].")
        #expect(chat.messages.last?.citations.map(\.number) == [1])
        let stored = try Self.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored[1].toolCalls.map(\.id) == ["c1"])
    }

    @Test func stoppingASearchTheAnswerRequestStartedIsStopped() async throws {
        let call = ToolCall(id: "c1", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let started = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length),
            .init(content: "", toolCalls: [call])])
        let (chat, container) = try Self.viewModel(service, tools: HangingToolbox(started: started))
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        try await started.wait()
        chat.stop()
        await chat.waitUntilIdle()

        // The answer request did act (it searched): this answer was stopped, not cut off.
        let answer = try #require(chat.messages.last)
        #expect(answer.finish == .cancelled)
        #expect(!answer.endedWithoutAnswer)
        #expect(!chat.canAnswerNow)
        let stored = try Self.storedMessages(container)
        #expect(stored.map(\.role) == [.user, .assistant, .tool, .assistant])
        #expect(stored[2].toolCallID == "c1")
        #expect(stored.last?.finish == .cancelled)
    }

    @Test func answerNowKeepsTheToolRoundsAlreadyUsed() async throws {
        let call = ToolCall(id: "c1", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let cut = ScriptedEngineService.Reply(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length)
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [call]), cut, cut, .init(content: "Done.")])
        let (chat, _) = try Self.viewModel(service, tools: StubToolbox())
        chat.maxToolRounds = 1
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 3)
        // Round 1 was the last allowed: its requests still list the tools, and say they ended.
        #expect(service.requests[1].options.tools == service.requests[0].options.tools)
        #expect(service.requests[1].turns.last?.content?.contains(ChatViewModel.toolsWithdrawnNote) == true)
        #expect(chat.canAnswerNow)

        chat.answerNow()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 4)
        #expect(service.requests[3].options.tools == service.requests[0].options.tools)
        #expect(chat.messages.last?.content == "Done.")
    }

    @Test func answerNowAfterASearchKeepsItsSources() async throws {
        let call = ToolCall(id: "c1", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        let cut = ScriptedEngineService.Reply(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length)
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: "Search first.", toolCalls: [call]), cut, cut,
            .init(content: "The Oakline Duo [1].")])
        let (chat, container) = try Self.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        chat.draft = "Best desk deal?"
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.messages.last?.endedWithoutAnswer == true)
        #expect(chat.messages.last?.steps.isEmpty == false)

        chat.answerNow()
        await chat.waitUntilIdle()

        try #require(service.requests.count == 4)
        #expect(service.requests[1].options.tools.isEmpty == false)
        #expect(service.requests[2].options.tools == service.requests[1].options.tools)
        #expect(service.requests[3].options.tools == service.requests[1].options.tools)
        let answer = try #require(chat.messages.last)
        #expect(answer.content == "The Oakline Duo [1].")
        #expect(answer.citations.map(\.number) == [1])
        #expect(answer.steps.isEmpty == false)
        let stored = try #require(try Self.storedMessages(container).last)
        #expect(stored.citations.map(\.number) == [1])
    }

    @Test func aChatTooLongForTheAnswerRequestSaysSoWithoutAnswerNow() async throws {
        // The context filled before the cap; the notes make the answer request too large.
        let cut = ScriptedEngineService.Reply(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length)
        let tooLarge = ScriptedEngineService.Reply(content: "", error: .requestTooLarge("Start a new chat."))
        let service = ScriptedEngineService(replies: [cut, tooLarge])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "One more question"
        chat.send()
        await chat.waitUntilIdle()

        #expect(service.requests.count == 2)
        #expect(chat.errorMessage?.contains("too long") == true)
        let answer = try #require(chat.messages.last)
        #expect(answer.finish == .failed)
        #expect(!answer.endedWithoutAnswer)
        #expect(!chat.canAnswerNow)
        #expect(try Self.storedMessages(container).last?.finish == .failed)
    }

    @Test func stoppingAnswerNowWithNoThinkingKeepsTheCutOffAnswer() async throws {
        // A cut-off answer with no text and no thinking at all (the cap ran out inside a tool-call block).
        let empty = ScriptedEngineService.Reply(content: "", finish: .length)
        let slow = ScriptedEngineService.Reply(content: "Never shown", delay: .seconds(30))
        let service = ScriptedEngineService(replies: [empty, empty, slow])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Question"
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.canAnswerNow)

        chat.answerNow()
        await waitUntil("the third request", timeout: .seconds(5)) { service.requests.count >= 3 }
        try #require(service.requests.count == 3)
        chat.stop()
        await chat.waitUntilIdle()

        #expect(chat.messages.count == 2)
        #expect(chat.messages.last?.endedWithoutAnswer == true)
        #expect(chat.canAnswerNow)
        #expect(try Self.storedMessages(container).last?.finish == .length)
    }

    @Test func stoppingTheAnswerRequestKeepsAnswerNow() async throws {
        let cut = ScriptedEngineService.Reply(content: "", reasoning: Self.longThinking, chunk: 400, finish: .length)
        // The answer request is recorded as soon as it starts; its first update waits 30 s.
        // (The waits below are wall-clock and generous: a full parallel run can hold the main
        // actor for seconds.)
        let slow = ScriptedEngineService.Reply(content: "Never shown", delay: .seconds(30))
        let service = ScriptedEngineService(replies: [cut, slow])
        let (chat, container) = try Self.viewModel(service)
        chat.draft = "Fix my search code"
        chat.send()
        await waitUntil("the answer request", timeout: .seconds(5)) { service.requests.count >= 2 }
        try #require(service.requests.count == 2)
        chat.stop()
        await chat.waitUntilIdle()

        // Stopped before any answer text: still the cut-off answer, with Answer now.
        let answer = try #require(chat.messages.last)
        #expect(answer.content.isEmpty)
        #expect(answer.finish == .length)
        #expect(answer.reasoning?.hasPrefix(Self.longThinking) == true)
        #expect(chat.canAnswerNow)
        #expect(try Self.storedMessages(container).last?.finish == .length)
    }

    @Test func aShortAnswerIsOneRequestWithTheModelsDefaults() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Paris.", reasoning: "Easy.")])
        let (chat, _) = try Self.viewModel(service)
        chat.draft = "Capital of France?"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        #expect(service.requests[0].options.thinking == nil)
        #expect(service.requests[0].options.maximumCompletionTokens == 4_096)
        #expect(!chat.canAnswerNow)
    }

    @Test func aCutOffAnswerWithTextIsNotRewritten() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "The first half of a long answer", reasoning: "Plan.", finish: .length)])
        let (chat, _) = try Self.viewModel(service)
        chat.draft = "Write a lot"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        #expect(chat.messages.last?.finish == .length)
        #expect(chat.messages.last?.endedWithoutAnswer == false)
        #expect(!chat.canAnswerNow)
    }

    @Test func modelChoiceIsPerChatAndNotInstalledIsRefused() async throws {
        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready),
            ModelOption(model: .minicpm5_15b, availability: .notInstalled(reason: "Not downloaded.")),
            ModelOption(model: .swiftQwen4, availability: .ready),
        ])
        let (chat, _) = try Self.viewModel(service)
        chat.start()
        try await ChatPipelineTests.waitUntil { chat.option(for: .swiftQwen4)?.availability == .ready }
        chat.selectModel(.minicpm5_15b)
        #expect(chat.model == .gemma4_12b)
        chat.selectModel(.swiftQwen4)
        #expect(chat.model == .swiftQwen4)
        chat.draft = "Hi"
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.last?.model == .swiftQwen4)
        let first = try #require(chat.selectedID)

        chat.newChat()
        chat.selectModel(.gemma4_12b)
        chat.draft = "Second"
        chat.send()
        await chat.waitUntilIdle()
        chat.select(first)
        #expect(chat.model == .swiftQwen4)
        #expect(chat.messages.map(\.content) == ["Hi", "Hello from a scripted model."])
        chat.stopObserving()
    }
}
