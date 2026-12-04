import Foundation
import Testing
@testable import Mference
@testable import MferenceEngine
@testable import MferenceServerCore

/// Native MiniCPM5 reasoning through the HTTP server in library mode,
/// model-free: the MiniCPM5 2B tokenizer fixture (the family's real special
/// ids) behind `NativeEngineModel`, with the scripted runner of
/// `Inkling2ServerTests` generating the text. MiniCPM5 thinks by default, so
/// its thought is reported as `reasoning_content`, the answer carries no
/// framing newlines, and a replayed `reasoning_content` reaches the prompt.
@Suite("MiniCPM5 reasoning through the server", .serialized)
struct MiniCPM5ReasoningServerTests {
    static let modelID = "minicpm5-2b-int4g64"

    static func withHarness(_ body: (Inkling2ServerTests.Harness) async throws -> Void) async throws {
        try await Inkling2ServerTests.withHarness(fixture: "MiniCPM5Tokenizer", family: .minicpm5,
                                                  modelID: modelID, product: .minicpm5,
                                                  eosText: "<|im_end|>", body)
    }

    static func body(_ messages: [[String: Any]], stream: Bool,
                     tools: [[String: Any]]? = nil) -> [String: Any] {
        var body: [String: Any] = ["model": modelID, "stream": stream, "max_completion_tokens": 256,
                                   "temperature": 0, "messages": messages]
        if let tools { body["tools"] = tools }
        return body
    }

    @Test func reasoningIsReportedAndTheAnswerHasNoFraming() async throws {
        try await Self.withHarness { h in
            #expect(h.tokenizer.dialect == .minicpm)
            let generates = "The capital is well known.\n</think>\n\nParis<|im_end|>"
            let messages: [[String: Any]] = [["role": "user", "content": "Capital of France?"]]

            let (status, text, prompt) = try await h.run(Self.body(messages, stream: false), generates: generates)
            #expect(status == 200, "\(text)")
            #expect(h.tokenizer.decode(prompt, skipSpecialTokens: false).hasSuffix("<|im_start|>assistant\n<think>\n"))
            let json = try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
            let choice = try #require((json["choices"] as? [[String: Any]])?.first)
            let message = try #require(choice["message"] as? [String: Any])
            #expect(message["reasoning_content"] as? String == "The capital is well known.\n")
            #expect(message["content"] as? String == "Paris")
            #expect(choice["finish_reason"] as? String == "stop")

            let (streamStatus, streamed, _) = try await h.run(Self.body(messages, stream: true),
                                                              generates: generates)
            #expect(streamStatus == 200)
            let s = Inkling2ServerTests.Stream(streamed)
            #expect(s.errors == 0)
            #expect(s.reasoning == "The capital is well known.\n")
            #expect(s.content == "Paris")
            #expect(s.deltaKeysInOrder == ["role", "reasoning", "content"], "\(s.deltaKeysInOrder)")
        }
    }

    @Test func reasoningBeforeAToolCallIsReported() async throws {
        try await Self.withHarness { h in
            let generates = "Need the weather.\n</think>\n\n"
                + "<function name=\"get_weather\"><param name=\"city\">Paris</param></function><|im_end|>"
            let messages: [[String: Any]] = [["role": "user", "content": "Weather in Paris?"]]
            let tools = [Inkling2ServerTests.tool("get_weather", "Current weather for a city.")]
            let (status, text, _) = try await h.run(Self.body(messages, stream: false, tools: tools),
                                                    generates: generates)
            #expect(status == 200, "\(text)")
            let json = try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
            let choice = try #require((json["choices"] as? [[String: Any]])?.first)
            let message = try #require(choice["message"] as? [String: Any])
            #expect(message["reasoning_content"] as? String == "Need the weather.\n")
            #expect(((message["content"] as? String) ?? "").isEmpty, "\(message)")
            let calls = try #require(message["tool_calls"] as? [[String: Any]])
            #expect(calls.count == 1)
            #expect((calls.first?["function"] as? [String: Any])?["name"] as? String == "get_weather")
            #expect(choice["finish_reason"] as? String == "tool_calls")
        }
    }

    @Test func replayedReasoningReachesThePrompt() async throws {
        try await Self.withHarness { h in
            let messages: [[String: Any]] = [
                ["role": "user", "content": "Capital of France?"],
                ["role": "assistant", "content": "Paris", "reasoning_content": "The capital is well known.\n"],
                ["role": "user", "content": "And of Italy?"],
            ]
            let (status, text, prompt) = try await h.run(Self.body(messages, stream: false),
                                                          generates: "Rome is.\n</think>\n\nRome<|im_end|>")
            #expect(status == 200, "\(text)")
            let rendered = h.tokenizer.decode(prompt, skipSpecialTokens: false)
            #expect(rendered.contains(
                "<|im_start|>assistant\n<think>\nThe capital is well known.\n</think>\n\nParis<|im_end|>"),
                "\(rendered)")
        }
    }
}
