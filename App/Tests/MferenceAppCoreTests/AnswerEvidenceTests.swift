import Foundation
import MferenceEngine
import Testing
@testable import MferenceAppCore

/// No web client. Use the app's page renderer, numbering and result pipeline.
private struct EvidencePages: ChatToolbox, ChatToolboxProvider {
    let bodies: [String]
    var failed = false
    var metadataOnly = false

    var definitions: [ToolDefinition] { StubToolbox().definitions }
    func systemPrompt(now: Date) -> String? { nil }
    func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? { webEnabled ? self : nil }
    func webUsageChanged(enabled: Bool) {}
    var needsWebConsent: Bool { false }
    func grantWebConsent() {}

    func run(_ call: ToolCall) async -> ToolOutcome {
        var result = ToolOutcome(content: "")
        for (offset, body) in bodies.enumerated() {
            let url = URL(string: "https://synthetic.invalid/bulletin/\(offset)")!
            let page = ReadablePage(url: url, title: "Bulletin", text: body, isTruncated: false)
            let source = ChatCitation(number: offset + 1, url: url, title: "Bulletin",
                                      snippet: "The bridge is open year round.", isRead: true)
            result.content += WebToolbox.pageBlock(citation: source, url: url, page: page, fallbackTitle: "Bulletin") + "\n"
            result.citations.append(source)
            result.steps.append(.readPage(url, title: page.title))
            if !metadataOnly { result.webReads.append(page) }
        }
        if failed { result.steps.append(.init(kind: .failed, detail: "Incomplete lookup")) }
        return result
    }
}

@MainActor
@Suite struct AnswerEvidenceTests {
    private let prompt = "Check the current signal color for Fenwood against the bulletins."
    private let signal = "Fenwood’s signal color is indigo [1]."
    private let blue = "Fenwood — Signal color: Indigo"
    private let amber = "Fenwood — Signal color: Amber"

    private func run(_ pages: EvidencePages, answer: String, question: String? = nil,
                     enabled: Bool = true, finish: GenerationFinish = .stop) async throws -> String {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.search("lookup", query: "signal bulletin")]),
            .init(content: answer, chunk: 2, finish: finish)
        ])
        let (chat, container) = try ChatPipelineTests.viewModel(service, tools: pages)
        chat.setWebEnabled(true)
        chat.setThinking(false)
        await AnswerEvidence.$enabled.withValue(enabled) {
            await ChatPipelineTests.ask(chat, question ?? prompt)
        }
        try #require(service.requests.count == 2)
        #expect(service.requests.allSatisfy { $0.options.thinking == false })
        let visible = try #require(chat.messages.last)
        let stored = try ChatViewModelTests.storedMessages(container)
        let final = try #require(stored.last)
        #expect(final.role == .assistant)
        #expect(visible.content == final.content)
        #expect(visible.citations == final.citations)
        #expect(stored.filter { $0.role == .tool }.count == 1)
        #expect(chat.errorMessage == nil)
        return visible.content
    }

    @Test func contradictionHasOneVisibleClarificationAndNoRegeneration() async throws {
        let pages = EvidencePages(bodies: [blue, amber])
        let draft = signal + "\n" + signal
        let final = try await run(pages, answer: draft)
        #expect(final.hasPrefix(draft + "\n\nSource check"))
        #expect(final.components(separatedBy: "Source check").count == 2)
        #expect(final.contains("different values"))
        #expect(final.hasSuffix("?"))
        let baseline = try await run(pages, answer: draft, enabled: false)
        #expect(baseline == draft)
    }

    @Test func onlyCurrentSuccessfulReadsCanBackAQuote() async throws {
        let text = "“The bridge is open year round.” [1]"
        let request = "My draft claims “The bridge is open year round.” [1]. Verify the wording."
        for pages in [EvidencePages(bodies: ["Work continues."]),
                      EvidencePages(bodies: ["The bridge is open year round."], failed: true),
                      EvidencePages(bodies: ["The bridge is open year round."], metadataOnly: true)] {
            let final = try await run(pages, answer: text, question: request)
            #expect(final.hasPrefix(text + "\n\nSource check"))
        }
        let verified = try await run(EvidencePages(bodies: ["The bridge is open year round."]),
                                     answer: text, question: request)
        #expect(verified == text)
    }

    @Test func citationMustBelongToTheRightEntity() async throws {
        let other = "Hilltop — Signal color: Indigo"
        let result = try await run(EvidencePages(bodies: [other, blue]), answer: signal)
        #expect(result.contains("Source check"))
        let matched = try await run(EvidencePages(bodies: [blue, other]), answer: signal)
        #expect(matched == signal)
        let unclear = try await run(EvidencePages(bodies: [blue, other]), answer: "Signal color: Indigo [1].")
        #expect(unclear.contains("Which subject"))
    }

    @Test func conditionsAndPartialAnswers() async throws {
        let pages = EvidencePages(bodies: [blue + " if the test passes"])
        let result = try await run(pages, answer: signal)
        #expect(result.contains("Source check"))
        let partial = try await run(pages, answer: signal, finish: .length)
        #expect(!partial.contains("Source check"))
    }

    @Test func previousReadCannotCertifyCurrentStatus() async throws {
        let now = "The current signal color is indigo [1]."
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.search("original", query: "signal")]),
            .init(content: signal), .init(content: now)
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(service, tools: EvidencePages(bodies: [blue]))
        chat.setWebEnabled(true)
        await AnswerEvidence.$enabled.withValue(true) {
            await ChatPipelineTests.ask(chat, prompt)
            await ChatPipelineTests.ask(chat, "Is that still the case today?")
        }
        #expect(chat.messages.last?.content.contains("earlier") == true)
        #expect(chat.messages.last?.citations.first?.isRead == false)
        #expect(service.requests.count == 3)
    }

    @Test func readOnlyReceiptIsUntouchedAndNeverReplayed() async throws {
        let services = AppServices.preview()
        let call = toolCall("create_note", ["title": "Beacon", "text": "Signal observations"], id: "one")
        let (chat, service) = ChatChangeToolsTests.chat(services, mode: .readOnly, calls: [call])
        await AnswerEvidence.$enabled.withValue(true) {
            await ChatPipelineTests.ask(chat, "Save a note titled Beacon with the text Signal observations.")
        }
        #expect(try ChatChangeToolsTests.marks(chat, services) == [.failed])
        #expect(chat.messages.last?.content == ChatWriteIntent.receipt(tool: call.name, mark: .failed, result: ""))
        #expect(try services.notes.notes(in: .all).isEmpty)
        #expect(service.requests.count == 2)
        #expect(chat.toolApprovals.pending.isEmpty)
    }

    @Test func cancellationKeepsTheExistingPartialPath() async throws {
        let latch = FakeEngineLatch()
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ChatPipelineTests.search("cancel", query: "bridge works")])
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(service, tools: HangingToolbox(started: latch))
        chat.setWebEnabled(true)
        await AnswerEvidence.$enabled.withValue(true) {
            chat.draft = "Look up the bridge construction bulletin."
            chat.send()
            try? await ChatPipelineTests.waitUntil { latch.isOpen || !chat.isGenerating }
            #expect(latch.isOpen)
            chat.stop()
            await chat.waitUntilIdle()
        }
        #expect(!chat.messages.contains { $0.content.contains("Source check") })
        #expect(service.requests.count == 1)
    }
}

extension AnswerEvidenceTests {
    @Test func boundedWorkAndSingleUse() async {
        let call = ChatPipelineTests.search("size", query: "district signal")
        let pages = EvidencePages(bodies: [blue, amber])
        let outcome = await pages.run(call)
        var result = ToolCallResult(call: call, status: .ran, outcome: outcome, fullContent: outcome.content,
                                    pluginID: "web", effect: .leavesMac, presentation: .init(title: "", summary: ""))
        var evidence = AnswerEvidence()
        evidence.observe(result)
        #expect(evidence.retainedBytes == blue.utf8.count + amber.utf8.count)
        let first = evidence.clarification(for: signal, earlier: [])
        let second = evidence.clarification(for: signal, earlier: [])
        #expect(first != nil)
        #expect(second == nil)

        var huge = AnswerEvidence()
        result.outcome.webReads[0].text = String(repeating: "z", count: AnswerEvidence.pageLimit + 1)
        huge.observe(result)
        #expect(huge.retainedBytes == amber.utf8.count)
        let long = signal + "\n" + String(repeating: "a", count: AnswerEvidence.answerLimit)
        let skipped = huge.clarification(for: long, earlier: [])
        #expect(skipped == nil)

        var untrusted = AnswerEvidence()
        result.pluginID = "unrelated"
        untrusted.observe(result)
        #expect(untrusted.retainedBytes == 0)
        let ignored = untrusted.clarification(for: signal, earlier: [])
        #expect(ignored == nil)
    }

    @Test func directPathDoesNotGenerateAgainOrDelayFirstChunkUntilCompletion() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "Orchid and heather.", chunk: 2, delay: .milliseconds(40))
        ])
        let (chat, _) = try ChatPipelineTests.viewModel(service)
        try await AnswerEvidence.$enabled.withValue(true) {
            chat.draft = "Name two purple flowering plants."
            chat.send()
            try await ChatPipelineTests.waitUntil { chat.streaming?.content.isEmpty == false || !chat.isGenerating }
            #expect(chat.isGenerating)
            await chat.waitUntilIdle()
        }
        #expect(service.requests.count == 1)
        #expect(chat.messages.last?.content == "Orchid and heather.")
    }
}

#if DEBUG
extension AnswerEvidenceTests {
    // No intent to change anything. This refusal intentionally adds no
    // receipt line, so it exercises invalidation independent of receipt text.
    @Test func unsolicitedWriteEndsScopedReviewEvenWithoutReceiptProse() async throws {
        #expect(!AnswerEvidence.enabled && !AnswerEvidence.scopedCorrection)
        let read = ChatPipelineTests.search("read", query: "studio directory")
        let args = ToolJSON.object(["title": .string("Studio directory"), "text": .string("Reference copy")])
        let proposal = ToolCall(id: "unsolicited", name: "create_note", arguments: args,
                                argumentsJSON: args.canonicalText)
        let reply = "Finch’s studio code is S28 [1]."
        let notice = "\n\nSource check — I couldn’t match the stated code to source 1. Treat it as unconfirmed."
        for (scoped, mixed) in [(false, false), (true, false), (true, true)] {
            let services = AppServices.preview()
            let calls = mixed ? [read, proposal] : [read]
            let engine = ScriptedEngineService(replies: [
                .init(content: "", toolCalls: calls), .init(content: reply, chunk: 4)
            ], fallback: .init(content: "", error: .engineUnavailable))
            let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer),
                                     tools: EvidencePages(bodies: ["Finch — Studio code: S82"]),
                                     toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                                     plugins: services.changeTools)
            chat.newChat(isPrivate: true)
            chat.setWebEnabled(true)
            chat.setPermissionMode(.askFirst)
            try await AnswerEvidence.$enabled.withValue(scoped) {
                try await AnswerEvidence.$scopedCorrection.withValue(scoped) {
                    chat.draft = "What is Finch’s studio code in the directory?"
                    chat.send()
                    try await ChatPipelineTests.waitUntil { !chat.isGenerating || !chat.toolApprovals.pending.isEmpty }
                    if chat.isGenerating {
                        chat.stop()
                        Issue.record("An unsolicited proposal reached approval.")
                    }
                    await chat.waitUntilIdle()
                }
            }
            try #require(engine.requests.count == 2 && chat.errorMessage == nil)
            #expect(engine.requests.allSatisfy { $0.options.thinking == nil })
            #expect(engine.requests[1].turns.flatMap(\.toolCalls) == calls)
            let rows = try ChatViewModelTests.storedMessages(services.modelContainer)
            let results = rows.filter { $0.role == .tool }
            try #require(results.map(\.toolCallID) == calls.map { Optional($0.id) })
            #expect(results[0].citations.first?.isRead == true && results[0].content.contains("S82"))
            let marks = try ChatChangeToolsTests.marks(chat, services)
            if mixed {
                #expect(marks == [.done, .failed])
                #expect(results[1].content == ToolPipeline.noChangeRequested)
                #expect(results[1].finishRawValue == ChatAction.settled.rawValue)
            } else {
                #expect(marks == [.done])
            }
            let expected = scoped && !mixed ? reply + notice : reply
            let visible = try #require(chat.messages.last)
            #expect(visible.finish == .stop && visible.content == expected)
            #expect(rows.last?.content == expected && rows.last?.id == visible.id)
            #expect(visible.citations == results[0].citations && rows.last?.citations == visible.citations)
            #expect(try services.notes.notes(in: .all).isEmpty)
            #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
        }
        #expect(!AnswerEvidence.enabled && !AnswerEvidence.scopedCorrection)
    }
}
#endif
