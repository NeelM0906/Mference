import Foundation
import Testing
@testable import Mference
import MferenceEngine
@testable import MferenceServerCore

/// Answers as Muse does: private reasoning, a progress message, then a call.
private actor MuseModel: ServerLoadedModel {
    nonisolated let chatDialect: ChatDialect = .museGlimmer
    nonisolated let acceptsReasoningEffort = true
    private(set) var received: [ValidatedChatRequest] = []

    func generate(
        _ prepared: PreparedGeneration,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        received.append(prepared.request)
        let call = ParsedToolCall(
            id: "call_000000000000000000000001",
            name: "find_files",
            arguments: .object(["query": .string("budget")]),
            argumentsJSON: #"{"query":"budget"}"#)
        onEvent(.reasoning("Search first."))
        onEvent(.content("Looking."))
        onEvent(.toolCall(call))
        var completion = ServerCompletion(
            content: "Looking.", toolCalls: [call], finishReason: "tool_calls",
            usage: OpenAIUsage(promptTokens: 3, completionTokens: 5, totalTokens: 8))
        completion.reasoningContent = "Search first."
        return completion
    }
}

/// Muse Glimmer through the server: four reasoning efforts, no off level, and
/// a developer role its own template renders. Loads no model.
@Suite("Muse Glimmer requests")
struct MuseGlimmerServerTests {
    private static let id = EngineProductSlot.museGlimmer30B.modelID
    private static let hello = #"[{"role":"user","content":"Hi"}]"#
    private static let guided = """
    [{"role":"system","content":"S"},{"role":"developer","content":"D1"},
     {"role":"developer","content":"D2"},{"role":"user","content":"Hi"}]
    """

    private func validate(_ fields: String = "", messages: String = Self.hello,
                          dialect: ChatDialect = .museGlimmer, qwen: Bool = false) throws -> ValidatedChatRequest {
        let extra = fields.isEmpty ? "" : "," + fields
        let body = "{\"model\":\"\(Self.id)\",\"messages\":\(messages)\(extra)}"
        let decoded = try JSONDecoder().decode(OpenAIChatRequest.self, from: Data(body.utf8))
        return try OpenAIRequestValidator.validate(decoded, modelID: Self.id, dialect: dialect,
                                                   acceptsReasoningEffort: true, qwenReasoning: qwen)
    }

    private func refusal(_ fields: String, messages: String = Self.hello, dialect: ChatDialect = .museGlimmer,
                         qwen: Bool = false) -> OpenAIErrorEnvelope.Detail? {
        do {
            _ = try validate(fields, messages: messages, dialect: dialect, qwen: qwen)
            return nil
        } catch {
            return (error as? ServerRequestError)?.envelope.error
        }
    }

    @Test func takesFourEffortsAndNoOther() throws {
        for effort in ["xhigh", "high", "medium", "low"] {
            let request = try validate("\"reasoning_effort\":\"\(effort)\"")
            #expect(request.reasoningEffort?.rawValue == effort)
            #expect(EngineRequest(request).reasoningEffort == request.reasoningEffort)
        }
        for effort in ["none", "max", "HIGH", ""] {
            let error = try #require(refusal("\"reasoning_effort\":\"\(effort)\""))
            #expect(error.param == "reasoning_effort" && error.code == "unsupported_value")
            #expect(error.message
                    == "reasoning_effort must be xhigh, high, medium, or low; this model always reasons")
        }
    }

    @Test func thinkingCannotBeSwitchedOff() throws {
        let off = #""chat_template_kwargs":{"enable_thinking":false}"#
        let error = try #require(refusal(off))
        #expect(error.param == "chat_template_kwargs" && error.code == "unsupported_value")
        let on = try validate(#""chat_template_kwargs":{"enable_thinking":true}"#)
        #expect(on.reasoningEffort == .xhigh && on.effortFromThinkingSwitch)
        // As on every model, an explicit effort wins over the switch.
        let low = try validate(#""reasoning_effort":"low","# + off)
        #expect(low.reasoningEffort == .low && !low.effortFromThinkingSwitch)
    }

    /// Without an effort the template reasons at its default, so the 4,096
    /// default would end many answers inside the thought.
    @Test func alwaysHasRoomToReason() throws {
        let plain = try validate()
        #expect(plain.reasoningEffort == nil && plain.maximumCompletionTokens == 32_768)
        #expect(try validate(#""reasoning_effort":"low""#).maximumCompletionTokens == 32_768)
        #expect(try validate(#""max_tokens":900"#).maximumCompletionTokens == 900)
        #expect(try validate(dialect: .chatml).maximumCompletionTokens == 4_096)
    }

    @Test func otherModelsKeepTheirEfforts() throws {
        for dialect: ChatDialect in [.chatml, .minicpm, .gemma, .k2Horizon] {
            let error = try #require(refusal(#""reasoning_effort":"high""#, dialect: dialect))
            #expect(error.param == "reasoning_effort" && error.code == "unsupported_value")
            #expect(error.message == "reasoning_effort must be xhigh, medium, low, or none")
            for off in [#""reasoning_effort":"none""#, #""chat_template_kwargs":{"enable_thinking":false}"#] {
                #expect(try validate(off, dialect: dialect).reasoningEffort == .off)
            }
        }
    }

    @Test func developerGuidanceKeepsItsRole() throws {
        for fields in ["", #""reasoning_effort":"high""#, #""chat_template_kwargs":{"enable_thinking":true}"#] {
            let request = try validate(fields, messages: Self.guided)
            #expect(request.messages.map(\.role) == [.system, .developer, .user])
            #expect(request.messages.map(\.content) == ["S", "D1\n\nD2", "Hi"])
        }
        let late = refusal("", messages: #"[{"role":"user","content":"Hi"},{"role":"developer","content":"D"}]"#)
        #expect(late?.message == "system or developer guidance must precede the conversation")
        // Elsewhere it is another name for system guidance, which a Qwen
        // template with a set effort refuses.
        let folded = try validate(messages: Self.guided, dialect: .chatml)
        #expect(folded.messages.map(\.role) == [.system, .user])
        #expect(folded.messages.first?.content == "S\n\nD1\n\nD2")
        let refused = refusal(#""reasoning_effort":"low""#, messages: Self.guided, dialect: .chatml, qwen: true)
        #expect(refused?.code == "unsupported_role")
    }

    @Test(arguments: [false, true])
    func servesReasoningToolsAndGuidanceOverHTTP(stream: Bool) async throws {
        let model = MuseModel()
        let library = ServerModelLibrary(ids: [Self.id]) { _ in model }
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)
        func post(_ effort: String) async throws -> (status: Int, body: String) {
            var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = Data("""
            {"model":"\(Self.id)","reasoning_effort":"\(effort)","stream":\(stream),"messages":\(Self.guided),
             "tools":[{"type":"function","function":{"name":"find_files","description":"Find files",
               "parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}]}
            """.utf8)
            let (data, response) = try await URLSession.shared.data(for: request)
            return ((response as? HTTPURLResponse)?.statusCode ?? 0, String(decoding: data, as: UTF8.self))
        }
        let served = try await post("high")
        #expect(served.status == 200, "\(served.body)")
        for part in [#""reasoning_content":"Search first.""#, #""content":"Looking.""#,
                     #""name":"find_files""#, #""finish_reason":"tool_calls""#] {
            #expect(served.body.contains(part), "\(served.body)")
        }
        // The refusal keeps its status code even for a stream.
        let refused = try await post("none")
        #expect(refused.status == 400, "\(refused.body)")
        #expect(refused.body.contains("this model always reasons"))

        let received = await model.received
        try await server.shutdown()
        #expect(received.count == 1)
        let request = try #require(received.first)
        #expect(request.reasoningEffort == .high && request.tools.map(\.name) == ["find_files"])
        #expect(request.messages.map(\.role) == [.system, .developer, .user])
    }

    @Test func reservedAssistantDestinationToolNamesAreRejectedForMuseOnly() throws {
        func toolField(_ name: String) -> String {
            """
            "tools":[{"type":"function","function":{"name":"\(name)","description":"desc",\
            "parameters":{"type":"object","properties":{}}}}]
            """
        }
        func historyMessages(_ name: String) -> String {
            """
            [{"role":"user","content":"Hi"},\
            {"role":"assistant","content":null,"tool_calls":[\
            {"id":"c1","type":"function","function":{"name":"\(name)","arguments":"{}"}}]},\
            {"role":"tool","tool_call_id":"c1","content":"ok"}]
            """
        }

        for reserved in ["self", "user", "commentary"] {
            let expectedMessage =
                "tool name '\(reserved)' is reserved for this model's assistant destinations (self, user, commentary)"
            let toolRefusal = try #require(refusal(toolField(reserved)))
            #expect(toolRefusal.param == "tools" && toolRefusal.code == "invalid_tool_name")
            #expect(toolRefusal.message == expectedMessage)

            let callRefusal = try #require(refusal("", messages: historyMessages(reserved)))
            #expect(callRefusal.param == "messages" && callRefusal.code == "invalid_tool_call")
            #expect(callRefusal.message == expectedMessage)

            // Other dialects stay unchanged.
            for dialect: ChatDialect in [.chatml, .minicpm, .gemma, .k2Horizon] {
                let valid = try validate(toolField(reserved), messages: historyMessages(reserved), dialect: dialect)
                #expect(valid.tools.map(\.name) == [reserved])
                let assistantMessage = try #require(valid.messages.dropFirst().first)
                #expect(assistantMessage.toolCalls.map(\.name) == [reserved])
            }
        }

        // Literal `tool`, case variants, compound names, quoted prose, and history
        // value strings remain allowed on Muse.
        for allowed in ["tool", "Self", "USER", "Commentary", "self_check"] {
            let valid = try validate(toolField(allowed), messages: historyMessages(allowed))
            #expect(valid.tools.map(\.name) == [allowed])
            let assistantMessage = try #require(valid.messages.dropFirst().first)
            #expect(assistantMessage.toolCalls.map(\.name) == [allowed])
        }
        let proseMessages = """
        [{"role":"user","content":"Discuss self, user, and commentary"},\
        {"role":"assistant","content":"Calling tool with self/user/commentary",\
        "reasoning_content":"Think about self, user, commentary",\
        "tool_calls":[{"id":"c1","type":"function","function":{"name":"tool",\
        "arguments":"{\\"self\\":\\"user\\",\\"commentary\\":\\"self\\"}"}}]},\
        {"role":"tool","tool_call_id":"c1","content":"self user commentary"}]
        """
        let prose = try validate(toolField("tool"), messages: proseMessages)
        #expect(prose.tools.map(\.name) == ["tool"])
        let assistantMessage = try #require(prose.messages.dropFirst().first)
        #expect(assistantMessage.toolCalls.map(\.name) == ["tool"])
    }

    @Test(arguments: [false, true])
    func reservedAssistantDestinationToolNamesReturnHTTP400(stream: Bool) async throws {
        let model = MuseModel()
        let library = ServerModelLibrary(ids: [Self.id]) { _ in model }
        let server = MferenceHTTPServer(library: library, queueLimit: 1)
        let channel = try await server.start(port: 0)
        let port = try #require(channel.localAddress?.port)

        func post(_ body: String) async throws -> (status: Int, body: String) {
            var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = Data(body.utf8)
            let (data, response) = try await URLSession.shared.data(for: request)
            return ((response as? HTTPURLResponse)?.statusCode ?? 0, String(decoding: data, as: UTF8.self))
        }

        for reserved in ["self", "user", "commentary"] {
            let offered = try await post("""
            {"model":"\(Self.id)","stream":\(stream),"messages":\(Self.hello),\
            "tools":[{"type":"function","function":{"name":"\(reserved)","description":"d",\
            "parameters":{"type":"object","properties":{}}}}]}
            """)
            #expect(offered.status == 400, "\(reserved) offered: \(offered.body)")
            #expect(offered.body.contains("invalid_tool_name"), "\(offered.body)")
            #expect(offered.body.contains("'\(reserved)'"), "\(offered.body)")

            let historical = try await post("""
            {"model":"\(Self.id)","stream":\(stream),"messages":[\
            {"role":"user","content":"Hi"},\
            {"role":"assistant","content":null,"tool_calls":[\
            {"id":"c1","type":"function","function":{"name":"\(reserved)","arguments":"{}"}}]},\
            {"role":"tool","tool_call_id":"c1","content":"ok"}]}
            """)
            #expect(historical.status == 400, "\(reserved) historical: \(historical.body)")
            #expect(historical.body.contains("invalid_tool_call"), "\(historical.body)")
            #expect(historical.body.contains("'\(reserved)'"), "\(historical.body)")
        }

        // Literal `tool` is accepted over HTTP.
        let allowed = try await post("""
        {"model":"\(Self.id)","stream":\(stream),"messages":[\
        {"role":"user","content":"Hi"},\
        {"role":"assistant","content":null,"tool_calls":[\
        {"id":"c1","type":"function","function":{"name":"tool","arguments":"{}"}}]},\
        {"role":"tool","tool_call_id":"c1","content":"ok"}],\
        "tools":[{"type":"function","function":{"name":"tool","description":"d",\
        "parameters":{"type":"object","properties":{}}}}]}
        """)
        #expect(allowed.status == 200, "\(allowed.body)")

        let received = await model.received
        try await server.shutdown()
        try #require(received.count == 1)
        let request = try #require(received.first)
        #expect(request.tools.map(\.name) == ["tool"])
        let assistantMessage = try #require(request.messages.dropFirst().first)
        #expect(assistantMessage.toolCalls.map(\.name) == ["tool"])
    }
}
