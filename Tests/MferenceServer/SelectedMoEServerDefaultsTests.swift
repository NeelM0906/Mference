import Foundation
import Testing
@testable import Mference
@testable import MferenceEngine
@testable import MferenceServerCore

@Suite struct SelectedMoEServerDefaultsTests {
    @Test(arguments: [EngineProductSlot.minicpm5_15b, .swiftQwen4])
    func nullSurvivesBothBridgeConversions(_ product: EngineProductSlot) async throws {
        let mini = product == .minicpm5_15b
        let id = mini ? "minicpm5-15b-a2.5b-q4_k_m" : "swift-qwen4-35b-a3b-iq2_s"
        try #require(product.modelID == id)
        let template = try LlamaChatTemplate(
            source: "{% if enable_thinking is defined %}{% if enable_thinking %}on{% else %}off{% endif %}{% else %}default{% endif %}"
                + (mini ? "" : "{% if reasoning_effort is defined %}-forced{% endif %}")
                + "{% if preserve_thinking %}-preserve{% endif %}{% if tools is defined %}-tools{% endif %}",
            bosToken: nil, eosToken: nil)
        for toggle in ["null", "false"] {
            // The second cap differs from the server fallback to detect an ignored field.
            let cap = toggle == "null" ? 4096 : 257
            let body = Data("""
                {"model":"\(id)","messages":[{"role":"system","content":"Use only excerpts."},
                {"role":"user","content":"Tray LX-42, 17 units. How many units?"}],
                "tools":[],"max_completion_tokens":\(cap),"reasoning_effort":null,
                "chat_template_kwargs":{"enable_thinking":\(toggle),"preserve_thinking":true}}
                """.utf8)
            let raw = try JSONSerialization.jsonObject(with: body)
            let object = try #require(raw as? [String: Any])
            let flags = try #require(object["chat_template_kwargs"] as? [String: Any])
            if toggle == "null" {
                #expect(flags["enable_thinking"] is NSNull)
                #expect(object["reasoning_effort"] is NSNull)
            }
            let decoded = try JSONDecoder().decode(OpenAIChatRequest.self, from: body)
            let actual = try #require(decoded.chatTemplateKwargs)
            let expectedSwitch: Bool? = toggle == "null" ? nil : false
            #expect(actual.enableThinking == expectedSwitch)
            #expect(decoded.maxCompletionTokens == cap)
            #expect(decoded.tools?.isEmpty == true)
            let model = Capture(product, template)
            let adapter = try serverLoadedModel(for: model)
            let validated = try OpenAIRequestValidator.validate(
                decoded, modelID: id, dialect: adapter.chatDialect,
                acceptsReasoningEffort: adapter.acceptsReasoningEffort,
                qwenReasoning: adapter.supportsQwenReasoningEffort,
                generationDefaults: adapter.generationDefaults)
            let prepared = try await adapter.prepare(validated)
            _ = try await adapter.generate(prepared) { _ in }
            let requests = await model.requests
            try #require(requests.count == 2)
            for request in requests {
                let expectedEffort: QwenReasoningEffort? = toggle == "null" ? nil : .off
                #expect(request.reasoningEffort == expectedEffort)
                #expect(!request.effortFromThinkingSwitch && request.preserveThinking)
                #expect(request.maximumCompletionTokens == cap && request.generationConfig.maxNewTokens == cap)
                #expect(request.generationConfig.seed == nil)
                #expect(request.tools.isEmpty && !request.needsToolTemplate)
                #expect(request.messages.map(\.role) == [.system, .user])
                let kwargs = LlamaChatTemplate.keywordArguments(
                    reasoningEffort: request.reasoningEffort, preserveThinking: request.preserveThinking,
                    readsEnableThinking: template.readsEnableThinking, readsReasoningEffort: template.readsReasoningEffort,
                    effortFromThinkingSwitch: request.effortFromThinkingSwitch)
                let rendered = try template.render(messages: request.messages, tools: request.tools,
                                                   keywordArguments: kwargs)
                #expect(rendered == (toggle == "null" ? "default-preserve" : "off-preserve"))
            }
        }
    }

    // Only replace the backend. The server converts the request twice.
    private actor Capture: EngineModel {
        nonisolated let descriptor: EngineModelDescriptor
        nonisolated let traits: EngineModelTraits
        private(set) var requests: [EngineRequest] = []

        init(_ product: EngineProductSlot, _ template: LlamaChatTemplate) {
            descriptor = FakeEngineBackend.descriptor(id: product.modelID, engine: .llamaCpp,
                                                      contextLength: 32_768, product: product)
            traits = EngineModelTraits(chatDialect: product == .minicpm5_15b ? .minicpm : .chatml,
                                       maxContext: 32_768,
                                       acceptsReasoningEffort: template.readsEnableThinking || template.readsReasoningEffort,
                                       supportsQwenReasoningEffort: template.readsReasoningEffort)
        }

        func prepare(_ request: EngineRequest) async throws -> EnginePreparedPrompt {
            requests.append(request)
            return .init(request: request, promptTokens: [1], needsToolTemplate: request.needsToolTemplate)
        }

        func generate(_ prepared: EnginePreparedPrompt,
                      onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineCompletion {
            requests.append(prepared.request)
            onEvent(.content("fixture"))
            return .init(content: "fixture", finishReason: .stop, usage: .init(promptTokens: 1, completionTokens: 1))
        }

        func unload() async {}
    }
}
