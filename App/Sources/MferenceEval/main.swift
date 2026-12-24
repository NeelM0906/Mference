import Foundation
import MferenceAppCore
import MferenceEvals

// Behavior evals: plays scenarios (`relai/tests/<id>/`) through the app's own
// chat and grades what the person ends up with. App/docs/EVALS.md.
//
//   MferenceEval --replies good relai/tests/*                (debug build, no model)
//   MferenceEval --model gemma4_12b [--out DIR] relai/tests/*          (loads a model)
//
// `--replies NAME` plays that script instead of a model. `--model` loads one
// through `EngineService.live()`: only under `lock.sh run`, with
// MFERENCE_APP_SMOKE=1, one at a time. `--out DIR` writes the evidence: into
// DIR for one scenario, into DIR/<id> for several.
//
// Exit 0 every scenario was graded, pass or fail (`--strict`: and passed),
// 1 `--strict` and a check failed, 2 bad arguments, 3 a scenario could not
// run, 6 MFERENCE_APP_SMOKE=1 not set (nothing loaded).

func fail(_ message: String, code: Int32) -> Never {
    FileHandle.standardError.write(Data("MferenceEval: \(message)\n".utf8))
    exit(code)
}

var arguments = CommandLine.arguments.dropFirst()
var modelName: String?
var repliesName: String?
var out: URL?
var strict = false
var folders: [URL] = []
while let argument = arguments.popFirst() {
    switch argument {
    case "--model": modelName = arguments.popFirst()
    case "--replies": repliesName = arguments.popFirst()
    case "--out": out = arguments.popFirst().map { URL(filePath: $0, directoryHint: .isDirectory) }
    case "--strict": strict = true
    case _ where argument.hasPrefix("--"): fail("unknown argument \(argument)", code: 2)
    default: folders.append(URL(filePath: argument, directoryHint: .isDirectory))
    }
}
guard !folders.isEmpty else { fail("name at least one scenario folder", code: 2) }
guard (modelName == nil) != (repliesName == nil) else { fail("give either --model or --replies", code: 2) }

let cases: [EvalCase]
do { cases = try folders.map(EvalCase.load) } catch { fail("\(error)", code: 2) }

var live: EngineService?
var model = AppModel.gemma4_12b
if let modelName {
    guard let named = AppModel(rawValue: modelName), named.isCurrent else {
        fail("--model must be one of \(AppModel.engineModels.map(\.rawValue).joined(separator: ", "))", code: 2)
    }
    guard ProcessInfo.processInfo.environment["MFERENCE_APP_SMOKE"] == "1" else {
        fail("--model loads a model; run it only under lock.sh run with MFERENCE_APP_SMOKE=1", code: 6)
    }
    // Must run before anything creates a Metal device (spec 4.3.2).
    setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1", 1)
    model = named
    live = EngineService.live()
}

@MainActor func engine(for evalCase: EvalCase) throws -> any EngineServicing {
    if let live { return live }
    #if DEBUG
    guard let script = try EvalScript.all(for: evalCase).first(where: { $0.name == repliesName })?.script else {
        throw EvalError.badScenario("\(evalCase.scenario.id) has no replies named \(repliesName ?? "")")
    }
    return script.engine()
    #else
    throw EvalError.badScenario("--replies needs a debug build")
    #endif
}

var passed = 0
var broken = false
for evalCase in cases {
    do {
        let run = try await EvalRunner.run(evalCase, engine: engine(for: evalCase), model: model,
                                           modelName: modelName == nil ? "scripted" : model.modelID)
        let report = EvalReport(evalCase.scenario, run: run)
        print(report.text)
        if report.passed { passed += 1 }
        if let out {
            try report.write(to: cases.count == 1 ? out : out.appending(path: evalCase.scenario.id))
        }
    } catch {
        broken = true
        print("ERROR \(evalCase.scenario.id): \(error)")
    }
}
await live?.shutdown()
print("\(passed) of \(cases.count) scenarios passed")
exit(broken ? 3 : strict && passed < cases.count ? 1 : 0)
