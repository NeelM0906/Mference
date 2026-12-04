import CryptoKit
import Foundation
import Testing
import Mference
@testable import MferenceEngine

/// Qwen4's GGUF chat template through the engine's renderer, against renders
/// made independently by Hugging Face transformers' template compiler
/// (`Scripts/qwen4_template_oracle.py`). Covers the parser's block-keyword
/// names (`for call in ...`), its `{% generation %}` block, the namespace-based
/// tool-result reordering, and the engine's effort kwargs (`medium` as the
/// template's `high`, `enable_thinking: true` alone as its default).
@Suite struct Qwen4TemplateTests {
    @Test(arguments: Qwen4TemplateFixtures.cases.map(\.name))
    func rendersLikeTransformers(_ name: String) throws {
        let fixture = try #require(Qwen4TemplateFixtures.cases.first { $0.name == name })
        let template = try LlamaChatTemplate(source: Qwen4TemplateFixtures.template,
                                             bosToken: nil, eosToken: "<|im_end|>")
        let rendered = try template.render(
            messages: try LlamaBackendTests.messages(fixture.messagesJSON),
            tools: try fixture.toolsJSON.map(LlamaBackendTests.tools) ?? [],
            keywordArguments: LlamaChatTemplate.keywordArguments(
                reasoningEffort: fixture.effort, preserveThinking: false,
                readsEnableThinking: template.readsEnableThinking,
                readsReasoningEffort: template.readsReasoningEffort,
                mediumEffortName: template.mediumEffortName,
                effortFromThinkingSwitch: fixture.effortFromThinkingSwitch))
        #expect(rendered == fixture.expected, "rendered:\n\(rendered)")
    }

    @Test func fixtureTemplateIsTheQwen4GGUFTemplate() {
        let digest = SHA256.hash(data: Data(Qwen4TemplateFixtures.template.utf8))
            .map { String(format: "%02x", $0) }.joined()
        #expect(digest == Qwen4TemplateFixtures.templateSHA256)
        #expect(Qwen4TemplateFixtures.cases.count == 11)
    }
}
