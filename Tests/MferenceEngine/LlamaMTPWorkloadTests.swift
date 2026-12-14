import Foundation
import Mference
import Testing
@testable import MferenceEngine

/// Real two-turn support task. No mock model replies, replayed calls or network.
@Suite(.serialized)
struct LlamaMTPWorkloadTests {
    private static let path = ProcessInfo.processInfo.environment["MFERENCE_MTP_WORKLOAD_GGUF"]
    private static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    private static let questions = [
        "Read the update feed. In one line give Mference's latest version, build, minimum macOS and CPU architecture.",
        "Now check the Mac app package too. Write a two-sentence support reply to an M2 owner on macOS 15.7. Can they run this release? Mention both sources and the required OS."
    ]
    private static let tools = [
        ("read_feed", "Read the latest Mference update feed entry"),
        ("read_package", "Read the Mac app package deployment target")
    ].map { MFTokenizer.FunctionDefinition(name: $0.0, description: $0.1,
            parameters: .object(["type": .string("object"), "properties": .object([:])])) }

    // The only permitted input is an empty object. Paths are fixed by the harness.
    private static func read(_ call: ParsedToolCall) throws -> String {
        try #require(call.arguments == .object([:]))
        switch call.name {
        case "read_feed":
            let xml = try String(contentsOf: root.appending(path: "site/appcast.xml"), encoding: .utf8)
            return try ["shortVersionString", "version", "minimumSystemVersion", "hardwareRequirements"].map { tag in
                let start = try #require(xml.range(of: "<sparkle:\(tag)>"))
                let value = xml[start.upperBound...].prefix { $0 != "<" }
                return "\(tag)=\(value)"
            }.joined(separator: " ")
        case "read_package":
            let manifest = try String(contentsOf: root.appending(path: "App/Package.swift"), encoding: .utf8)
            return "App/Package.swift " + (try #require(manifest.split(separator: "\n")
                .first { $0.contains(".macOS(") })).trimmingCharacters(in: .whitespaces)
        default:
            throw CocoaError(.fileReadNoPermission)
        }
    }

    private static func workload(_ model: LlamaModel, reuse: Bool) async throws -> [[Int32]] {
        var history: [MFTokenizer.Message] = []
        var sampled: [[Int32]] = []
        await model.discardCachedPrompt()
        let key = "mode=\(reuse ? "reuse" : "cold")"
        for (turn, text) in questions.enumerated() {
            history.append(.init(role: .user, content: text))
            var calls: [String] = []
            for step in 0...2 {
                if !reuse { await model.discardCachedPrompt() }
                let request = EngineRequest(messages: history, tools: tools,
                    generationConfig: GenerationConfig(temperature: 0, seed: 20260721),
                    maximumCompletionTokens: 96, reasoningEffort: .off, preserveThinking: true)
                let prepared = try await model.prepare(request)
                try #require(prepared.promptTokens.count <= 512, "Short-input limit")
                let answer = try await model.generate(prepared) { _ in }
                let ids = await model.lastSampledTokens
                sampled.append(ids)
                let cached = try #require(answer.usage.cachedPromptTokens)
                print("WORK step \(key) turn=\(turn) round=\(step) input=\(prepared.promptTokens.count) cached=\(cached) output=\(ids.count)")
                if !reuse || sampled.count == 1 { #expect(cached == 0) }
                else { #expect(cached > 0) }
                history.append(.init(role: .assistant, content: answer.content,
                    toolCalls: answer.toolCalls.map { .init(id: $0.id, name: $0.name, arguments: $0.arguments) },
                    reasoningContent: answer.reasoningContent))
                if answer.toolCalls.isEmpty {
                    let reply = answer.content.replacingOccurrences(of: "\n", with: " ")
                    print("WORK reply \(key) turn=\(turn) text=\(reply)")
                    #expect(answer.finishReason == .stop)
                    #expect(!reply.isEmpty)
                    break
                }
                try #require(step < 2 && answer.toolCalls.count <= 2)
                for call in answer.toolCalls {
                    let result = try read(call)
                    calls.append(call.name)
                    history.append(.init(role: .tool, content: result, toolCallID: call.id))
                    print("WORK tool \(key) turn=\(turn) name=\(call.name) result=\(result)")
                }
            }
            #expect(calls == [turn == 0 ? "read_feed" : "read_package"])
        }
        return sampled
    }

    @Test(.enabled(if: path?.hasPrefix("/") == true, "set MFERENCE_MTP_WORKLOAD_GGUF"))
    func releaseSupport() async throws {
        let url = URL(fileURLWithPath: try #require(Self.path))
        let metadata = try EngineGGUFReader.read(url: url)
        try #require(metadata.hasMTP)
        let descriptor = EngineModelDescriptor(id: url.lastPathComponent, displayName: url.lastPathComponent,
            engine: .llamaCpp, format: .gguf(metadata), location: url, sizeBytes: 0,
            contextLength: metadata.contextLength ?? 4096, product: nil)
        let loaded = try await LlamaBackend().load(descriptor, options: .init())
        do {
            let model = try #require(loaded as? LlamaModel)
            try #require(model.traits.maxContext == 32_768)
            try #require(model.traits.usesDraftDecoding && model.traits.reusesPromptPrefixes)
            let cold = try await Self.workload(model, reuse: false)
            let warm = try await Self.workload(model, reuse: true)
            #expect(cold == warm)
        } catch {
            await loaded.unload()
            throw error
        }
        await loaded.unload()
    }
}
