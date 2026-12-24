import Foundation

/// A run with its verdicts, and the files a run folder holds: `run.json`
/// (all the evidence), and RELAI's native trial layout (`agent/`,
/// `verifier/`; see that plugin's docs/native.md).
public struct EvalReport: Codable, Sendable {
    public var behavior: String
    public var run: EvalRun
    public var verdicts: [EvalCheck.Verdict]

    public init(_ scenario: EvalScenario, run: EvalRun) {
        behavior = scenario.behavior
        self.run = run
        verdicts = scenario.checks.map { $0.grade(run) }
    }

    public var passed: Bool { verdicts.allSatisfy(\.passed) }

    /// One line for the scenario, then one per check.
    public var text: String {
        let good = verdicts.filter(\.passed).count
        // What the app, not the model, is to thank for.
        let rewritten = run.turns.enumerated().filter { !$0.element.answer.isEmpty && !$0.element.modelText.isEmpty }
            .filter { $0.element.answer != $0.element.modelText }
            .map { "  note turn \($0.offset + 1): the app changed what the model wrote" }
        return (["\(passed ? "PASS" : "FAIL") \(run.scenario) (\(good)/\(verdicts.count)) \(behavior)"]
            + verdicts.map { "  \($0.passed ? "ok  " : "FAIL") \($0.id): \($0.detail)" } + rewritten).joined(separator: "\n")
    }

    public func write(to folder: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        func write(_ value: some Encodable, _ path: String) throws {
            let url = folder.appending(path: path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoder.encode(value).write(to: url)
        }
        try write(self, "run.json")
        try write(Trajectory(run), "agent/trajectory.json")
        try write(["n_input_tokens": run.turns.map(\.promptTokens).reduce(0, +),
                   "n_output_tokens": run.turns.map(\.completionTokens).reduce(0, +)], "agent/usage.json")
        try write(Dictionary(uniqueKeysWithValues: verdicts.map { ($0.id, $0.passed ? 1.0 : 0.0) }), "verifier/reward.json")
        try write(Dictionary(uniqueKeysWithValues: verdicts.map { ($0.id, $0.detail) }), "verifier/feedback.json")
        try write([String: String](), "verifier/errors.json")
    }
}

/// The run as an ATIF trajectory: the person's message, each tool call with
/// its result, then the answer they saw.
private struct Trajectory: Encodable {
    struct Agent: Encodable {
        var name = "mference-app"
        var version = "chat"
        var model_name: String
    }
    struct ToolCall: Encodable {
        var tool_call_id: String
        var function_name: String
        var arguments: [String: String]
    }
    struct Result: Encodable {
        var source_call_id: String
        var content: String
    }
    struct Observation: Encodable { var results: [Result] }
    struct Step: Encodable {
        var step_id: Int
        var source: String
        var message: String
        var tool_calls: [ToolCall]?
        var observation: Observation?
    }

    var schema_version = "ATIF-v1.7"
    var session_id: String
    var agent: Agent
    var steps: [Step] = []

    init(_ run: EvalRun) {
        session_id = run.scenario
        agent = Agent(model_name: run.model)
        for turn in run.turns {
            steps.append(Step(step_id: steps.count + 1, source: "user", message: turn.user))
            for call in turn.calls {
                let step = steps.count + 1
                // A model can reuse an id within a run; the step makes it unique.
                let id = "\(step)-\(call.id)"
                steps.append(Step(
                    step_id: step, source: "agent", message: "",
                    tool_calls: [ToolCall(tool_call_id: id, function_name: call.name,
                                          arguments: Self.arguments(call.arguments))],
                    observation: Observation(results: [Result(
                        source_call_id: id, content: call.result ?? "(the app did not run this call)")])))
            }
            steps.append(Step(step_id: steps.count + 1, source: "agent", message: turn.answer))
        }
    }

    private static func arguments(_ json: String) -> [String: String] {
        guard let object = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any] else {
            return ["raw": json]
        }
        return object.mapValues { "\($0)" }
    }
}
