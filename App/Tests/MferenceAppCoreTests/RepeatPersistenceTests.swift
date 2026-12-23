import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

// Capture only the synthetic toolbox's actual results. Sessions do not share allowlists.
@MainActor
private final class RepeatWeb: ChatToolboxProvider {
    var calls: [(ToolCall, ToolOutcome)] = []
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}
    func webUsageChanged(enabled: Bool) {}
    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? {
        guard webEnabled, let box = try? WebToolboxTests.depthToolbox() else { return nil }
        return Capture(box: box, owner: self)
    }

    private struct Capture: ChatToolbox {
        let box: WebToolbox
        let owner: RepeatWeb
        var definitions: [ToolDefinition] { box.definitions }
        func systemPrompt(now: Date) -> String? { box.systemPrompt(now: now) }
        func allowPages(writtenBy texts: [String]) { box.allowPages(writtenBy: texts) }
        func run(_ call: ToolCall) async -> ToolOutcome {
            await run(call, progress: { _ in })
        }
        func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
            let result = await box.run(call, progress: progress)
            await MainActor.run { owner.calls.append((call, result)) }
            return result
        }
    }
}

// This suite already serializes access to StubURLProtocol.
extension WebToolboxTests {
    @Test @MainActor func repeatedReferenceSurvivesReopenAndEditedRetry() async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await AnswerEvidence.$scopedCorrection.withValue(true) {
                try await checkRepeatPersistence()
            }
        }
    }

    @MainActor private func checkRepeatPersistence() async throws {
        let address = "https://lantern.example/loom"
        let url = try #require(URL(string: address))
        let old = "The loom uses copper thread."
        let new = "The loom uses silver thread."
        let preview = "Weaving room bulletin"
        func install(_ body: String) {
            StubURLProtocol.reset([
                Self.searchKey: Self.searchReply([(address, "Loom", preview)]),
                address: Self.page("Loom", body)
            ])
        }
        func script() -> ScriptedEngineService {
            ScriptedEngineService(replies: [
                .init(content: "", toolCalls: [Self.call("web_search", ["query": "loom thread"])]),
                .init(content: "", toolCalls: [Self.call("open_page", ["url": address])]),
                .init(content: "“\(old)” [2]")
            ])
        }
        let provider = RepeatWeb()
        let service = script()
        let (chat, container) = try ChatPipelineTests.viewModel(service, tools: provider)
        let seed = ConversationStore(container: container)
        let thread = try seed.createConversation(model: .gemma4_12b, webEnabled: true)
        try seed.append(to: thread, role: .user, content: "Which room?")
        try seed.append(to: thread, role: .assistant, content: "Studio [1].") {
            $0.citations = [ChatCitation(number: 1, url: URL(string: "https://room.example/")!, title: "Studio")]
            $0.finishRawValue = ChatFinish.stop.rawValue
        }
        install(old)
        chat.select(thread.id)
        await ChatPipelineTests.ask(chat, "Find the loom notice and quote the thread description.")
        try #require(service.requests.count == 3 && provider.calls.count == 2)
        try #require(Self.pageHosts == ["lantern.example"])
        let saved = try #require(chat.messages.last)
        try #require(saved.content == "“\(old)” [2]")
        let initial = try ChatViewModelTests.storedMessages(container).filter { $0.role == .tool }
        try #require(initial.count == 2)
        let oldIDs = Set(initial.map(\.id))

        // A new context must decode the saved tool rows, not reuse the stream's chips.
        let other = ConversationStore(context: ModelContext(container))
        let replacement = script()
        let fresh = RepeatWeb()
        let reopened = ChatViewModel(service: replacement, store: other, tools: fresh)
        reopened.select(thread.id)
        let conversation = try #require(reopened.selectedConversation)
        let rows = conversation.orderedMessages
        let tools = rows.filter { $0.role == .tool }
        try #require(tools.map(\.id) == initial.map(\.id))
        let read = try #require(tools[0].citations.first)
        let reference = try #require(tools[1].citations.first)
        #expect(read.number == 2 && read.url == url && read.isRead && read.snippet == preview)
        #expect(reference.number == 2 && reference.url == url && reference.wasRead == nil && reference.snippet == nil)
        #expect(tools[0].content.contains(old) && !tools[1].content.contains(old))
        #expect(tools[1].content.contains("Page [2] was already read"))
        #expect(ToolResultBudget.size(of: tools[0].turn) == tools[0].content.count)
        #expect(ToolResultBudget.size(of: tools[1].turn) == tools[1].content.count)
        let visible = try #require(reopened.messages.last)
        #expect(visible.citations == [read] && visible.citations == saved.citations)
        #expect(visible.steps.filter { $0.kind == .readPage }.compactMap(\.url) == [url])
        #expect(visible.stepsTitle?.hasPrefix("1 search · read 1 page") == true)
        let sources = ChatRunner.chatSources(in: rows)
        try #require(sources.map(\.number) == [1, 2] && sources.last == read)
        #expect(ChatRunner.chatSources(in: rows.filter { $0.id != tools[1].id }) == sources)

        // Replay the two captured results with the persisted chat numbers into a fresh byte meter.
        var meter = AnswerEvidence()
        var progress = ToolRoundGuard()
        let page = try #require(provider.calls[0].1.webReads.first)
        try #require(page.text.contains(old) && provider.calls[1].1.webReads.isEmpty)
        for (i, pair) in provider.calls.enumerated() {
            var result = pair.1
            result.citations = tools[i].citations
            result.content = tools[i].content
            progress.record(result, tool: pair.0.name)
            progress.endRound()
            #expect(progress.idleRounds == i)
            meter.observe(.init(call: pair.0, status: .ran, outcome: result, fullContent: result.content,
                                pluginID: "web", effect: .leavesMac, presentation: .init(title: "", summary: "")))
            #expect(meter.retainedBytes == page.text.utf8.count)
        }
        #expect(meter.clarification(for: "“\(new)” [2]", earlier: [sources[0]])?.contains("source 2") == true)

        // A remembered URL supplies numbering only. No user turn contains this link.
        let empty = try Self.depthToolbox()
        empty.allowPages(writtenBy: rows.filter { $0.role == .user }.map(\.content))
        let plugin = ToolboxPlugin.web(spec: try WebAnswersSpec.load()) { _ in empty }
        let session = try ToolPipelineTests().answer([plugin], chips: [.web], sources: sources)
        let before = StubURLProtocol.requests.count
        let denied = await ToolPipeline().run(Self.call("open_page", ["url": address]), in: session)
        #expect(denied.outcome.content.hasPrefix("Not opened:") && denied.outcome.citations.isEmpty)
        #expect(denied.outcome.webReads.isEmpty && StubURLProtocol.requests.count == before)

        // Edit the stored question through the store, then replace its complete read-only suffix.
        let user = try #require(rows.last { $0.role == .user })
        let revised = "Check the revised loom bulletin."
        try other.update(conversation) { _ in user.content = revised }
        install(new)
        reopened.regenerate()
        await reopened.waitUntilIdle()
        try #require(replacement.requests.count == 3 && fresh.calls.count == 2)
        #expect(Self.pageHosts == ["lantern.example"])
        #expect(replacement.requests[0].turns.last(where: { $0.role == .user })?.content?.contains(revised) == true)
        let replay = replacement.requests.flatMap { $0.turns }.filter { $0.role == .tool }
        #expect(!replay.contains { $0.content?.contains(old) == true })
        #expect(replay.contains { $0.content?.contains(new) == true })
        let stored = try ChatViewModelTests.storedMessages(container)
        let current = stored.filter { $0.role == .tool }
        try #require(current.count == 2 && oldIDs.isDisjoint(with: current.map(\.id)))
        #expect(current[0].content.contains(new) && !current[1].content.contains(new))
        #expect(current[1].citations == [reference])
        #expect(ChatRunner.chatSources(in: stored).map(\.number) == [1, 2])
        let final = try #require(stored.last)
        #expect(final.content == reopened.messages.last?.content)
        #expect(final.content.contains("Source check — I couldn’t verify the exact wording in source 2."))
        #expect(final.citations.count == 1 && final.citations.first?.isRead == true)
        #expect(final.steps.filter { $0.kind == .readPage }.count == 1)
        #expect(chat.toolApprovals.grants.isEmpty && reopened.toolApprovals.grants.isEmpty)
    }
}
