import CryptoKit
import Foundation
import Testing
@testable import MferenceAppCore
@testable import MferenceAppUI

/// Captures SelectedReview's actual post-render request. Only generated
/// fixtures in the isolated verification directory enter the opt-in pilot.
/// Inference belongs to the separate headless harness.
@MainActor @Suite struct SelectedPilotTests {
    enum Invalid: Error { case source, request, stream, replay, mode }
    struct Message: Codable { let role: String; let content: String }
    struct Request: Codable {
        let model: String
        let messages: [Message]
        let tools: [String]
        let thinking: Bool
        let maximumCompletionTokens: Int
        let reservedAnswerTokens: Int
        let revisions: [String]
        let ids: [UUID]
    }
    struct Event: Codable {
        let kind: String
        let elapsedSeconds: Double
        var text: String?
        var promptTokens: Int?
        var window: Int?
        var content: String?
        var reasoning: String?
        var completionTokens: Int?
        var finish: GenerationFinish?
        var toolCall: ToolCall?
        var toolCalls: [ToolCall]?
    }
    struct Response: Codable {
        let requestSHA256: String
        let events: [Event]
        var syntheticPrepared: Bool?
    }

    private func digest(_ bytes: Data) -> String {
        SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }

    private func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(value)
    }

    private func reply(_ response: Response, request: Data) throws -> ScriptedEngineService.Reply {
        guard response.requestSHA256 == digest(request), let terminal = response.events.last?.kind,
              ["completed", "failed", "cancelled"].contains(terminal),
              response.events.first?.kind == "prepared" || (terminal != "completed" && response.events.count == 1),
              response.events.allSatisfy({ $0.elapsedSeconds.isFinite && $0.elapsedSeconds >= 0 }),
              zip(response.events, response.events.dropFirst()).allSatisfy({ $0.elapsedSeconds <= $1.elapsedSeconds }),
              response.syntheticPrepared != true || response.events.first?.elapsedSeconds == 0 else { throw Invalid.stream }
        var value = ScriptedEngineService.Reply(content: "")
        if terminal == "failed" { value.error = .generationFailed("Recorded failure") }
        value.updates = try response.events.enumerated().compactMap { index, event -> GenerationUpdate? in
            if index == response.events.count - 1 && terminal != "completed" { return nil }
            switch event.kind {
            case "prepared" where index == 0:
                guard let count = event.promptTokens else { throw Invalid.stream }
                return .prepared(promptTokens: count, window: event.window)
            case "content", "reasoning":
                guard let text = event.text else { throw Invalid.stream }
                return event.kind == "content" ? .content(text) : .reasoning(text)
            case "toolCall":
                guard let call = event.toolCall else { throw Invalid.stream }
                return .toolCall(call)
            case "completed" where index == response.events.count - 1:
                guard let content = event.content, let finish = event.finish, let prompt = event.promptTokens,
                      let completion = event.completionTokens else { throw Invalid.stream }
                return .completed(.init(content: content, reasoning: event.reasoning,
                    toolCalls: event.toolCalls ?? [], finish: finish, promptTokens: prompt, completionTokens: completion))
            default: throw Invalid.stream
            }
        }
        return value
    }

    private func rendered(_ engine: ScriptedEngineService, _ sources: [SelectedSource],
                          originalIDs: [UUID]?) throws -> Data {
        guard engine.requests.count == 1, let request = engine.requests.first,
              request.model == .gemma4_12b, request.turns.map(\.role) == [.system, .user],
              request.options == GenerationOptions(thinking: false) else { throw Invalid.request }
        let messages = try request.turns.map { turn -> Message in
            guard let content = turn.content, turn.reasoning == nil, turn.toolCalls.isEmpty,
                  turn.images.isEmpty, turn.toolCallID == nil, turn.toolName == nil else { throw Invalid.request }
            return Message(role: turn.role.rawValue, content: content)
        }
        let ids = originalIDs ?? sources.map(\.id)
        guard ids.count == sources.count, Set(ids).count == ids.count else { throw Invalid.source }
        return try encode(Request(model: request.model.modelID, messages: messages, tools: [],
            thinking: false, maximumCompletionTokens: request.options.maximumCompletionTokens,
            reservedAnswerTokens: request.options.reservedAnswerTokens,
            revisions: sources.map(\.revision), ids: ids))
    }

    private func exercise(_ folder: URL, mode: String, capture: String? = nil) async throws {
        let url = folder.appending(path: "request.json")
        let files = ["a.txt", "b.csv"].map { folder.appending(path: $0) }
        let question = try String(contentsOf: folder.appending(path: "question.txt"), encoding: .utf8)
        let engine = ScriptedEngineService(fallback: .init(content: "", finish: .length))
        let review = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        defer { review.close() }
        await review.addFiles(files)
        guard review.sources.count == 2, !review.excerpts.contains(where: \.isPartial) else { throw Invalid.source }
        review.question = question
        if mode == "freeze" {
            await review.ask()
            let bytes = try rendered(engine, review.excerpts, originalIDs: nil)
            try bytes.write(to: url, options: .withoutOverwriting)
            return
        }

        let bytes = try Data(contentsOf: url)
        let request = try JSONDecoder().decode(Request.self, from: bytes)
        guard request.revisions == review.excerpts.map(\.revision) else { throw Invalid.source }
        let stream = try Data(contentsOf: folder.appending(path: "first-stream.json"))
        let response = try JSONDecoder().decode(Response.self, from: stream)
        engine.enqueue(try reply(response, request: bytes))
        await review.ask()
        // Re-add creates fresh window IDs. Match the original ordered
        // revisions and exact rendered request before accepting any outcome.
        guard try rendered(engine, review.excerpts, originalIDs: request.ids) == bytes,
              let final = response.events.last else { throw Invalid.request }
        let text = final.content ?? ""
        let eligible = final.kind == "completed" && final.finish == .stop && (final.toolCalls ?? []).isEmpty &&
            !response.events.contains(where: { $0.kind == "toolCall" }) &&
            !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let size = CGSize(width: 1060, height: 920)
        if let capture {
            try HarnessSnapshotTests.render(SelectedReviewView(flow: review, services: .preview()),
                                            name: capture + "-answer", size: size)
        }
        review.editAnswer()
        guard review.editing == eligible, !review.hasSavedDraft,
              review.answer.utf8.elementsEqual((eligible ? text : "").utf8),
              review.draft.utf8.elementsEqual(review.answer.utf8) else { throw Invalid.replay }
        if eligible {
            review.draft += "\nCould you confirm?"
            if let capture {
                try HarnessSnapshotTests.render(SelectedReviewView(flow: review, services: .preview()),
                                                name: capture + "-draft", size: size, colorScheme: .dark)
            }
        }
        let displayed = SelectedAnswerText.render(review.answer, sourceCount: review.sources.count)
        let receipt = ["terminal": final.kind, "requestSHA256": digest(bytes), "eligible": String(eligible),
                       "streamSHA256": digest(stream), "rawAnswerSHA256": digest(Data(review.answer.utf8)),
                       "displaySHA256": digest(Data(String(displayed.characters).utf8)),
                       "warningCount": String(review.warnings.count)]
        review.close()
        guard review.sources.isEmpty, review.answer.isEmpty, review.draft.isEmpty else { throw Invalid.replay }
        let destination = capture.map { Snapshot.outputDirectory.appending(path: $0 + "-receipt.json") }
            ?? folder.appending(path: "replay.json")
        try encode(receipt).write(to: destination, options: .withoutOverwriting)
    }

    @Test func transportRoundTripAndOptionalIsolatedPilot() async throws {
        let directory = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let tag = UUID().uuidString
        for (filename, text) in ["a.txt": tag, "b.csv": "Tag,Qty\n\(tag),10", "question.txt": "Which tag?"] {
            try Data(text.utf8).write(to: directory.appending(path: filename))
        }
        try await exercise(directory, mode: "freeze")
        let bytes = try Data(contentsOf: directory.appending(path: "request.json"))
        let response = Response(requestSHA256: digest(bytes), events: [
            Event(kind: "prepared", elapsedSeconds: 0, promptTokens: 8, window: 4096),
            Event(kind: "content", elapsedSeconds: 0, text: tag), Event(kind: "content", elapsedSeconds: 0, text: " [1]"),
            Event(kind: "completed", elapsedSeconds: 0, promptTokens: 8, content: tag + " [1]", completionTokens: 2, finish: .stop)
        ])
        #expect(throws: Invalid.stream) { _ = try reply(response, request: Data()) }
        for kind in ["failed", "cancelled"] {
            let failure = Response(requestSHA256: digest(bytes), events: [Event(kind: kind, elapsedSeconds: 0)])
            let recorded = try reply(failure, request: bytes)
            #expect(recorded.updates.isEmpty)
        }
        try encode(response).write(to: directory.appending(path: "first-stream.json"))
        try await exercise(directory, mode: "replay")

        guard let mode = ProcessInfo.processInfo.environment["MFERENCE_SELECTED_PILOT"] else { return }
        guard ["freeze", "replay"].contains(mode) else { throw Invalid.mode }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appending(path: "scratch/selected-pilot")
        for number in 1...3 {
            try await exercise(root.appending(path: String(number)), mode: mode, capture: "Pilot-\(number)")
        }
    }
}
