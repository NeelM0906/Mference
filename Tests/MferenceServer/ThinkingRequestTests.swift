import Foundation
import Testing
@testable import Mference
@testable import MferenceServerCore

@Suite("Opt-in thinking requests")
struct ThinkingRequestTests {
    private func decoded(effort: String?) throws -> OpenAIChatRequest {
        let field = effort.map { "\"reasoning_effort\":\"\($0)\"," } ?? ""
        let data = Data("""
        {"model":"swift-qwen4-35b-a3b-iq2_s",\(field)"messages":[
          {"role":"user","content":"A"},
          {"role":"assistant","content":"B","reasoning_content":"Check A"},
          {"role":"user","content":"C"}]}
        """.utf8)
        return try JSONDecoder().decode(OpenAIChatRequest.self, from: data)
    }

    @Test func effortIsAcceptedWhenTheBackendSupportsIt() throws {
        for effort in ["xhigh", "medium", "low", "none"] {
            let request = try decoded(effort: effort)
            let validated = try OpenAIRequestValidator.validate(
                request, modelID: request.model, dialect: .chatml,
                acceptsReasoningEffort: true)
            #expect(validated.reasoningEffort?.rawValue == effort)
            #expect(validated.messages[1].reasoningContent == "Check A")
        }
    }

    @Test func effortIsStillRejectedForBackendsWithoutIt() throws {
        let request = try decoded(effort: "medium")
        #expect(throws: ServerRequestError.self) {
            try OpenAIRequestValidator.validate(
                request, modelID: request.model, dialect: .chatml,
                acceptsReasoningEffort: false)
        }
        #expect(throws: ServerRequestError.self) {
            try OpenAIRequestValidator.validate(
                request, modelID: request.model, dialect: .chatml)
        }
    }

    private func decoded(kwargs: String, effort: String? = nil) throws -> OpenAIChatRequest {
        let field = effort.map { "\"reasoning_effort\":\"\($0)\"," } ?? ""
        let data = Data("""
        {"model":"swift-qwen4-35b-a3b-iq2_s",\(field)"chat_template_kwargs":\(kwargs),
         "messages":[{"role":"user","content":"A"}]}
        """.utf8)
        return try JSONDecoder().decode(OpenAIChatRequest.self, from: data)
    }

    /// The model card's own switch, as vLLM and SGLang clients send it.
    @Test func chatTemplateKwargsSelectThinking() throws {
        for (kwargs, expected) in [
            ("{\"enable_thinking\":true,\"preserve_thinking\":true}", QwenReasoningEffort.xhigh),
            ("{\"enable_thinking\":false}", .off),
        ] {
            let request = try decoded(kwargs: kwargs)
            let validated = try OpenAIRequestValidator.validate(
                request, modelID: request.model, dialect: .chatml,
                acceptsReasoningEffort: true)
            #expect(validated.reasoningEffort == expected, "\(kwargs)")
        }
        let untouched = try decoded(kwargs: "{\"preserve_thinking\":true}")
        #expect(try OpenAIRequestValidator.validate(
            untouched, modelID: untouched.model, dialect: .chatml,
            acceptsReasoningEffort: true).reasoningEffort == nil)
    }

    /// The model card asks for a 32,768-token output budget in thinking mode;
    /// the 4,096 default would cut a long thought off before any answer.
    @Test func thinkingRaisesTheDefaultCompletionBudget() throws {
        func budget(_ kwargs: String, extra: String = "") throws -> Int {
            let data = Data("""
            {"model":"swift-qwen4-35b-a3b-iq2_s",\(extra)"chat_template_kwargs":\(kwargs),
             "messages":[{"role":"user","content":"A"}]}
            """.utf8)
            let request = try JSONDecoder().decode(OpenAIChatRequest.self, from: data)
            return try OpenAIRequestValidator.validate(
                request, modelID: request.model, dialect: .chatml,
                acceptsReasoningEffort: true).maximumCompletionTokens
        }
        #expect(try budget("{\"enable_thinking\":true}") == 32_768)
        #expect(try budget("{\"enable_thinking\":false}") == 4_096)
        #expect(try budget("{}") == 4_096)
        #expect(try budget("{\"enable_thinking\":true}", extra: "\"max_tokens\":900,") == 900)
    }

    @Test func explicitEffortWinsOverChatTemplateKwargs() throws {
        let request = try decoded(kwargs: "{\"enable_thinking\":false}", effort: "low")
        let validated = try OpenAIRequestValidator.validate(
            request, modelID: request.model, dialect: .chatml,
            acceptsReasoningEffort: true)
        #expect(validated.reasoningEffort == .low)
    }

    @Test func chatTemplateKwargsAreRejectedForBackendsWithoutThinkingControl() throws {
        let request = try decoded(kwargs: "{\"enable_thinking\":true}")
        #expect(throws: ServerRequestError.self) {
            try OpenAIRequestValidator.validate(
                request, modelID: request.model, dialect: .chatml,
                acceptsReasoningEffort: false)
        }
    }
}
