import Foundation
import Synchronization

/// The answer's repeat and progress guard (`ToolRoundGuard`) on the tool
/// pipeline: it counts each call that gets as far as the hooks (its
/// arguments fit and it may run) and what its result brought. It never
/// answers for a tool; the runner reads its reminders after each round and
/// asks it whether the session has stopped making progress. One per answer.
final class RepeatGuardHook: ToolCallHook {
    private struct State {
        var guardState: ToolRoundGuard
        /// Calls counted in `willRun` whose result is not counted yet: a
        /// result is counted once (a still-running write reports twice).
        var pending: Set<String> = []
        var reminders: [(tool: String, count: Int)] = []
    }

    private let state: Mutex<State>

    init(steps: [ChatStep], citations: [ChatCitation]) {
        state = Mutex(State(guardState: ToolRoundGuard(steps: steps, citations: citations)))
    }

    func willRun(_ call: ToolCall, spec: ToolSpec, in answer: ToolAnswer) async -> ToolOutcome? {
        state.withLock { state in
            if let count = state.guardState.record(call) { state.reminders.append((call.name, count)) }
            state.pending.insert(call.id)
        }
        return nil
    }

    func didRun(_ result: ToolCallResult, in answer: ToolAnswer) async {
        state.withLock { state in
            guard state.pending.remove(result.call.id) != nil else { return }
            state.guardState.record(result.outcome, tool: result.call.name)
        }
    }

    /// The reminders of the round so far (the tool and its count of
    /// identical calls in a row), handed over once.
    func takeReminders() -> [(tool: String, count: Int)] {
        state.withLock { state in
            defer { state.reminders = [] }
            return state.reminders
        }
    }

    /// Ends a round of calls.
    func endRound() {
        state.withLock { $0.guardState.endRound() }
    }

    /// The session is a runaway: tool use ends and the model answers.
    var shouldEndToolUse: Bool {
        state.withLock { $0.guardState.shouldEndToolUse }
    }

    /// The person wrote again (Steer): the guard starts over from what the
    /// answer has gathered.
    func reset(steps: [ChatStep], citations: [ChatCitation]) {
        state.withLock { $0 = State(guardState: ToolRoundGuard(steps: steps, citations: citations)) }
    }
}
