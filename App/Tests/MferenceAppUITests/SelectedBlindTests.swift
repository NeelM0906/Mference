import CryptoKit
import Foundation
import Testing
@testable import MferenceAppCore

/// Export only the two production turns. No inference, reference values,
/// prior streams, saved drafts or pilot directories enter this test.
@MainActor @Suite struct SelectedBlindTests {
    private enum Invalid: Error { case plan, inputs, request }

    private func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["MFERENCE_SELECTED_BLIND"] != nil))
    func freeze() async throws {
        guard let run = ProcessInfo.processInfo.environment["MFERENCE_SELECTED_BLIND"] else { return }
        guard run.wholeMatch(of: /[A-Za-z0-9_-]{1,48}/) != nil else { throw Invalid.plan }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appending(path: "scratch/SelectedBlind/\(run)")
        let plan = try Data(contentsOf: root.appending(path: "plan.json"))
        let cases = try JSONDecoder().decode([String: [String: String]].self, from: plan)
        guard Set(cases.keys) == Set((1...8).map { "0\($0)" }) else { throw Invalid.plan }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var hashes = [String: String]()
        for id in cases.keys.sorted() {
            let folder = root.appending(path: "inputs/\(id)")
            let files = ["a.txt", "b.csv"].map { folder.appending(path: $0) }
            let question = folder.appending(path: "question.txt")
            for file in files + [question] {
                guard try digest(Data(contentsOf: file)) == cases[id]?[file.lastPathComponent] else {
                    throw Invalid.inputs
                }
            }
            guard !FileManager.default.fileExists(atPath: folder.appending(path: "first-stream.json").path) else {
                throw Invalid.inputs
            }
            let engine = ScriptedEngineService(fallback: .init(content: "", finish: .length))
            let review = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
            defer { review.close() }
            await review.addFiles(files)
            let excerpts = review.excerpts
            guard excerpts.map(\.title) == files.map(\.lastPathComponent),
                  !excerpts.contains(where: \.isPartial) else { throw Invalid.inputs }
            review.question = try String(contentsOf: question, encoding: .utf8)
            await review.ask()
            guard engine.requests.count == 1, let request = engine.requests.first,
                  request.model == .gemma4_12b, request.turns.map(\.role) == [.system, .user],
                  request.options == GenerationOptions(thinking: false),
                  review.excerpts == excerpts else { throw Invalid.request }
            let turns = try request.turns.map { turn -> SelectedPilotTests.Message in
                guard let content = turn.content, turn.reasoning == nil, turn.toolCalls.isEmpty,
                      turn.images.isEmpty, turn.toolCallID == nil, turn.toolName == nil else { throw Invalid.request }
                return .init(role: turn.role.rawValue, content: content)
            }
            let bytes = try encoder.encode(SelectedPilotTests.Request(
                model: request.model.modelID, messages: turns, tools: [], thinking: false,
                maximumCompletionTokens: request.options.maximumCompletionTokens,
                reservedAnswerTokens: request.options.reservedAnswerTokens,
                revisions: excerpts.map(\.revision), ids: excerpts.map(\.id)))
            try bytes.write(to: folder.appending(path: "request.json"), options: .withoutOverwriting)
            hashes[id] = digest(bytes)
        }
        hashes["plan"] = digest(plan)
        try encoder.encode(hashes).write(to: root.appending(path: "frozen.json"), options: .withoutOverwriting)
    }
}
