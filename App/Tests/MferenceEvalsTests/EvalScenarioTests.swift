import Foundation
import MferenceEvals
import Testing

/// Proves the scenarios without a model: every written answer goes through
/// the app's real chat, and fails exactly the checks it should. One at a
/// time: the scenario web is one table for the process.
@MainActor
@Suite(.serialized) struct EvalScenarioTests {
    nonisolated static let root = URL(filePath: #filePath).deletingLastPathComponent()
        .appending(path: "../../../relai/tests", directoryHint: .isDirectory).standardizedFileURL

    nonisolated static let scripts: [String] = {
        ((try? EvalCase.all(in: root)) ?? []).flatMap { evalCase in
            ((try? EvalScript.all(for: evalCase)) ?? []).map { "\(evalCase.scenario.id)/\($0.name)" }
        }
    }()

    @Test func everyScenarioHasAGoodAndABadScript() throws {
        let cases = try EvalCase.all(in: Self.root)
        #expect(cases.count >= 10)
        for evalCase in cases {
            let scripts = try EvalScript.all(for: evalCase)
            #expect(scripts.contains { $0.script.fails.isEmpty }, "\(evalCase.scenario.id) has no good script")
            #expect(scripts.contains { !$0.script.fails.isEmpty }, "\(evalCase.scenario.id) has no bad script")
            // A check no script fails is not known to work.
            let failed = Set(scripts.flatMap(\.script.fails))
            let known = Set(evalCase.scenario.checks.map(\.id))
            #expect(failed.isSubset(of: known), "\(evalCase.scenario.id) names an unknown check")
            // RELAI reads the same checks from task.toml.
            let task = try String(contentsOf: evalCase.directory.appending(path: "task.toml"), encoding: .utf8)
            let declared = task.components(separatedBy: "[[metadata.relai.evaluators]]").dropFirst().compactMap {
                $0.firstMatch(of: /id = "([^"]+)"/).map { String($0.1) }
            }
            #expect(declared == evalCase.scenario.checks.map(\.id))
        }
    }

    @Test(arguments: scripts)
    func scriptFailsExactlyItsChecks(_ name: String) async throws {
        let parts = name.split(separator: "/").map(String.init)
        let evalCase = try EvalCase.load(Self.root.appending(path: parts[0], directoryHint: .isDirectory))
        let script = try #require(EvalScript.all(for: evalCase).first { $0.name == parts[1] }?.script)
        let run = try await EvalRunner.run(evalCase, engine: script.engine(), model: .gemma4_12b, modelName: "scripted")
        let report = EvalReport(evalCase.scenario, run: run)
        #expect(report.verdicts.filter { !$0.passed }.map(\.id).sorted() == script.fails.sorted(), "\(report.text)")
    }
}
