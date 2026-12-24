#if DEBUG
import Foundation
import MferenceAppCore

/// Written answers that stand in for a model, to prove a scenario's checks:
/// `relai/tests/<id>/replies/<name>.json`. A good one passes every check; a
/// bad one fails exactly the checks it names. Debug builds only, like the
/// scripted engine that plays it.
public struct EvalScript: Decodable, Sendable {
    public struct Call: Decodable, Sendable {
        public var name: String
        public var arguments: [String: String]
    }

    public struct Reply: Decodable, Sendable {
        public var text: String?
        public var calls: [Call]?
    }

    /// What this script stands for.
    public var about: String
    /// The checks it must fail; empty for a good one.
    public var fails: [String]
    /// One per request the chat makes; the last repeats.
    public var replies: [Reply]

    public static func all(for evalCase: EvalCase) throws -> [(name: String, script: EvalScript)] {
        let folder = evalCase.directory.appending(path: "replies", directoryHint: .isDirectory)
        return try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "json" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
            .map { url in
                let script = try JSONDecoder().decode(EvalScript.self, from: Data(contentsOf: url))
                guard !script.replies.isEmpty else { throw EvalError.badScenario("\(url.path) has no replies") }
                return (url.deletingPathExtension().lastPathComponent, script)
            }
    }

    public func engine() -> ScriptedEngineService {
        var count = 0
        let written = replies.map { reply in
            ScriptedEngineService.Reply(content: reply.text ?? "", toolCalls: (reply.calls ?? []).map { call in
                count += 1
                let json = (try? JSONSerialization.data(withJSONObject: call.arguments, options: .sortedKeys)) ?? Data()
                return ToolCall(id: "call-\(count)", name: call.name,
                                arguments: .object(call.arguments.mapValues(ToolJSON.string)),
                                argumentsJSON: String(decoding: json, as: UTF8.self))
            })
        }
        return ScriptedEngineService(replies: written, fallback: written[written.count - 1])
    }
}
#endif
