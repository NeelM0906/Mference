import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing

extension ChatPipelineTests {
    @Test(arguments: [ToolPermissionMode.allowChanges, .readOnly])
    func unsentDraftCannotChangeSavedPermissions(_ savedMode: ToolPermissionMode) async throws {
        let settings = InMemorySettingsStore()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: ScriptedEngineService(fallback: .init(content: "OK")),
                                 store: store, toolSettings: ToolSettings(store: settings))
        chat.setPermissionMode(savedMode)
        await Self.ask(chat, "Saved chat")
        let id = try #require(chat.selectedID)
        chat.draft = "Saved draft"
        chat.newChat()
        chat.setPermissionMode(savedMode == .readOnly ? .allowChanges : .readOnly)
        chat.draft = "Unsent new chat"
        chat.select(id)
        #expect(chat.draft == "Saved draft")
        #expect(chat.permissionMode == savedMode)
        chat.send()
        await chat.waitUntilIdle()
        let reopened = ChatViewModel(service: ScriptedEngineService(), store: store,
                                     toolSettings: ToolSettings(store: settings))
        reopened.select(id)
        #expect(reopened.permissionMode == savedMode)
        #expect(reopened.hasPermissionOverride)
        reopened.resetPermissionMode()
        #expect(!reopened.hasPermissionOverride)
        #expect(ToolSettings(store: settings).mode(for: id) == .askFirst)
    }

    @Test func raisingTheDefaultDoesNotWidenAnUnsentMessage() async throws {
        let (chat, _) = try ChatViewModelTests.viewModel(ScriptedEngineService(fallback: .init(content: "Done")))
        chat.toolSettings.defaultMode = .readOnly
        chat.draft = "Already written"
        chat.toolSettings.defaultMode = .allowChanges
        #expect(chat.permissionMode == .readOnly)
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.permissionMode == .readOnly)
        chat.newChat()
        #expect(chat.permissionMode == .allowChanges)
    }

    @Test func wideningTheGlobalDefaultDoesNotAuthorizeSavedOrRunningChats() async throws {
        let settings = InMemorySettingsStore()
        let log = NotesLog()
        let legacy = UUID()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("first")]), .init(content: "Declined."),
            .init(content: "", toolCalls: [Self.note("second")]), .init(content: "Saved."),
        ])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 toolSettings: ToolSettings(store: settings), plugins: [NotesPlugin(log: log)])
        chat.draft = "Note groceries"
        chat.send()
        let saved = try #require(chat.selectedID)
        chat.toolSettings.defaultMode = .allowChanges
        try await Self.waitUntil { chat.toolApprovals.current(for: saved) != nil || !chat.isGenerating }
        let request = try #require(chat.toolApprovals.current(for: saved))
        chat.toolApprovals.answer(request.id, with: .decline)
        await chat.waitUntilIdle()
        #expect(log.titles.isEmpty)
        chat.newChat()
        await Self.ask(chat, "Note groceries again")
        #expect(log.titles == ["Groceries"])
        let reopened = ToolSettings(store: settings)
        #expect(reopened.mode(for: legacy) == .askFirst)
        #expect(reopened.mode(for: saved) == .askFirst)
        let recent = try #require(chat.selectedID)
        #expect(reopened.mode(for: recent) == .allowChanges)
        reopened.defaultMode = .readOnly
        reopened.defaultMode = .allowChanges
        let restored = ToolSettings(store: settings)
        #expect(restored.mode(for: legacy) == .readOnly)
        #expect(restored.mode(for: recent) == .readOnly)
    }

    @Test(arguments: [true, false])
    func tighteningSettingsInvalidatesChatGrants(_ byTool: Bool) async throws {
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("a")]), .init(content: "Done."),
            .init(content: "", toolCalls: [Self.note("b")]), .init(content: "Stopped."),
        ])
        let (chat, _) = try Self.viewModel(service, plugins: [NotesPlugin(log: log)])
        chat.draft = "Write a note"
        chat.send()
        let id = try #require(chat.selectedID)
        try await Self.waitUntil { chat.toolApprovals.current(for: id) != nil }
        let request = try #require(chat.toolApprovals.current(for: id))
        chat.toolApprovals.answer(request.id, with: .allowForChat)
        await chat.waitUntilIdle()
        #expect(chat.toolApprovals.isAllowedForChat("create_note", in: id))
        if byTool {
            chat.toolSettings.setSetting(.ask, for: "create_note")
        } else {
            chat.toolSettings.defaultMode = .readOnly
            chat.toolSettings.defaultMode = .askFirst
            #expect(chat.permissionMode == .readOnly)
            chat.resetPermissionMode()
        }
        #expect(!chat.toolApprovals.isAllowedForChat("create_note", in: id))
        chat.draft = "Write once more"
        chat.send()
        try await Self.waitUntil { chat.toolApprovals.current(for: id) != nil }
        let waiting = try #require(chat.toolApprovals.current(for: id))
        chat.toolSettings.setSetting(.off, for: "create_note")
        #expect(!chat.toolApprovals.answer(waiting.id, with: .allowForChat))
        await chat.waitUntilIdle()
        #expect(log.titles == ["Groceries"])
    }

    @Test func aHookCannotCarryAnObsoleteAutomaticPermissionIntoTheWrite() async throws {
        struct Tighten: ToolCallHook {
            func willRun(_ call: ToolCall, spec: ToolSpec, in answer: ToolAnswer) async -> ToolOutcome? {
                answer.updatePermissions(mode: .readOnly, settings: [:])
                return nil
            }
        }
        let log = NotesLog()
        let registry = ToolRegistry()
        _ = try registry.register(NotesPlugin(log: log))
        let answer = try #require(registry.makeAnswer(for: ToolRequest(conversation: UUID(), mode: .allowChanges)))
        let result = await ToolPipeline(hooks: [Tighten()]).run(Self.note("a"), in: answer)
        #expect(result.status == .refused)
        #expect(log.titles.isEmpty)
    }

    @Test(arguments: [true, false])
    func retryAfterWritePreservesResultsEvenAfterReopening(_ failed: Bool) async throws {
        let log = NotesLog()
        let plugin = NotesPlugin(log: log)
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("n1"), Self.note("n2")]),
            failed ? .init(content: "", error: .busy) : .init(content: "Done."),
        ])
        let (chat, container) = try Self.viewModel(service, plugins: [plugin])
        chat.setPermissionMode(.allowChanges)
        await Self.ask(chat, "Save groceries")
        let id = try #require(chat.selectedID)
        let original = try #require(try ChatViewModelTests.storedMessages(container).first { $0.role == .tool })
        let receipt = original.id
        #expect(log.titles == ["Groceries"])
        #expect(original.finishRawValue == ChatAction.settled.rawValue)
        let second = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("n3")]), .init(content: "Rewritten."),
            .init(content: "", toolCalls: [Self.note("n1")]), .init(content: "Again."),
        ])
        let reopened = ChatViewModel(service: second, store: ConversationStore(container: container),
                                     toolSettings: chat.toolSettings, plugins: [plugin])
        reopened.select(id)
        reopened.regenerate()
        reopened.regenerate()
        await reopened.waitUntilIdle()
        #expect(log.titles == ["Groceries"])
        #expect(reopened.messages.last?.content == "Rewritten.")
        let prompt = try #require(second.requests.first).turns.compactMap(\.content).joined()
        #expect(prompt.contains("Saved the note Groceries."))
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.contains { $0.id == receipt && $0.toolCallID == "n1" })
        await Self.ask(reopened, "Save a second copy")
        #expect(log.titles == ["Groceries", "Groceries"])
    }

    @Test func anUnknownPriorWriteRequiresAnExplicitDecisionOnANewTurn() async throws {
        let log = NotesLog()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.note("n1")]), .init(content: "Stopped."),
        ])
        let (chat, container) = try Self.viewModel(service, plugins: [NotesPlugin(log: log)])
        let store = ConversationStore(container: container)
        let conversation = try store.createConversation(model: .gemma4_12b)
        try store.append(to: conversation, role: .user, content: "Write a note")
        try store.append(to: conversation, role: .assistant, content: "") { $0.toolCalls = [Self.note("n1")] }
        try store.append(to: conversation, role: .tool, content: "Unknown") {
            $0.toolName = "create_note"
            $0.toolCallID = "n1"
            $0.finishRawValue = ChatAction.pending.rawValue
        }
        chat.select(conversation.id)
        chat.setPermissionMode(.allowChanges)
        chat.draft = "Try that note again"
        chat.send()
        try await Self.waitUntil { !chat.toolApprovals.pending.isEmpty || !chat.isGenerating }
        let request = try #require(chat.toolApprovals.pending.first)
        #expect(!request.mayAllowForChat)
        #expect(request.presentation.summary.contains("unconfirmed"))
        chat.toolApprovals.answer(request.id, with: .decline)
        await chat.waitUntilIdle()
        #expect(log.titles.isEmpty)
    }

    @Test func missingResultAfterInterruptionCannotReplayAChange() async throws {
        let log = NotesLog()
        let service = ScriptedEngineService()
        let (chat, container) = try Self.viewModel(service, plugins: [NotesPlugin(log: log)])
        let store = ConversationStore(container: container)
        let conversation = try store.createConversation(model: .gemma4_12b)
        try store.append(to: conversation, role: .user, content: "Write a note")
        try store.append(to: conversation, role: .assistant, content: "") { $0.toolCalls = [Self.note("a")] }
        chat.select(conversation.id)
        chat.regenerate()
        #expect(chat.errorMessage?.contains("no confirmed result") == true)
        #expect(service.requests.isEmpty)
        #expect(conversation.orderedMessages.count == 2)
    }
}
