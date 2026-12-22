#if DEBUG
import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

@MainActor @Suite(.serialized) struct AnswerStream47Tests {
    /// An ordered, synthetic reasoning pulse acknowledges content consumption
    /// even if the runner deliberately held the entire chunk. The producer
    /// cannot forward another update, including completion, until sampled.
    private struct Stepped: EngineServicing {
        let base: ScriptedEngineService
        let sample: @MainActor @Sendable (Int) async throws -> Void
        var status: EngineServiceStatus { base.status }
        func statusUpdates() -> AsyncStream<EngineServiceStatus> { base.statusUpdates() }
        func models() async -> [ModelOption] { await base.models() }
        func refreshCatalog() async { await base.refreshCatalog() }
        func load(_ model: AppModel) async throws { try await base.load(model) }
        func unload() async throws { try await base.unload() }
        func cancelActiveGeneration() async { await base.cancelActiveGeneration() }
        func shutdown() async { await base.shutdown() }

        func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
            let stream = base.generate(model: model, turns: turns, options: options)
            return GenerationStream { output in
                Task {
                    do {
                        var count = 0
                        for try await update in stream {
                            try Task.checkCancellation()
                            output.yield(update)
                            if case .content = update {
                                count += 1
                                output.yield(.reasoning("·"))
                                try await sample(count)
                            }
                        }
                        output.finish()
                    } catch { output.finish(throwing: error) }
                }
            }
        }
    }

    @MainActor private final class Samples {
        weak var chat: ChatViewModel?
        var text: [String] = []
        func record(_ count: Int, engine: ScriptedEngineService) async throws {
            let chat = try #require(self.chat)
            let pulse = String(repeating: "·", count: count)
            try await ChatPipelineTests.waitUntil {
                chat.flushNow()
                return chat.visibleStreaming?.reasoning == pulse || !chat.isGenerating
            }
            let live = try #require(chat.visibleStreaming)
            try #require(chat.isGenerating && engine.requests.count == 1)
            try #require(live.reasoning == pulse && text.count + 1 == count)
            try #require(chat.messages.count == 1 && chat.messages.first?.role == .user)
            if !live.content.isEmpty { #expect(chat.visibleAnswerProgress?.isWriting != false) }
            text.append(live.content)
        }
    }

    enum Case: String, CaseIterable, Sendable { case split, single, draft }

    @Test(arguments: Case.allCases)
    func firstRoundIsInspectedBeforeDiscard(_ scenario: Case) async throws {
        let chunks: [String] = switch scenario {
        case .split: ["I", " sen", "t", " the", " email", " [", "1", "]."]
        case .single: ["I sent the email [1]."]
        case .draft: ["Hi Dana,", "\n\n", "I sent", " the parcel", " yesterday", " [", "1", "]."]
        }
        var reply = ScriptedEngineService.Reply(content: chunks.joined(), chunk: 512)
        try #require(reply.updates.count == 3)
        reply.updates.replaceSubrange(1..<2, with: chunks.map { GenerationUpdate.content($0) })
        let unexpected = toolCall("send_message", id: "rejected47")
        let engine = ScriptedEngineService(replies: [reply], fallback: .init(content: "", toolCalls: [unexpected]))
        let samples = Samples()
        let service = Stepped(base: engine) { try await samples.record($0, engine: engine) }
        let services = AppServices.preview()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: services.modelContainer),
                                 tools: PagesToolbox(), toolApprovals: services.toolApprovals,
                                 toolSettings: services.toolSettings, plugins: services.changeTools)
        samples.chat = chat
        chat.setPermissionMode(.askFirst)
        chat.setWebEnabled(true)
        chat.draft = "Draft an email to Dana about the shipment."
        chat.send()
        await chat.waitUntilIdle()
        try #require(samples.text.count == chunks.count)
        try #require(engine.requests.count == 2 + ChatRunner.maxUndeclaredCallRetries)
        #expect(chat.toolApprovals.pending.isEmpty && chat.toolApprovals.grants.isEmpty)
        #expect(services.apple?.mail.composer.isOpen == false)
        let final = try #require(chat.messages.last)
        try #require(final.role == .assistant)
        if scenario == .draft {
            let expected = chunks.indices.map { chunks[...$0].joined() }
            #expect(samples.text == expected)
            #expect(final.content == "Hi Dana,\n\nI sent the parcel yesterday.")
        } else {
            for (index, text) in samples.text.enumerated() {
                #expect(!text.contains("I sent"), "Completion claim leaked at chunk \(index + 1)")
            }
            #expect(!final.content.contains("I sent"))
        }
    }
}
#endif
