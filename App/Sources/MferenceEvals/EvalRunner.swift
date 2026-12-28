import Foundation
import MferenceAppCore

/// Plays a scenario through the app's chat, one at a time.
@MainActor
public enum EvalRunner {
    /// `engine` writes the answers: a scripted one in tests, the app's own in
    /// a model run. It is left running for the next scenario.
    public static func run(_ evalCase: EvalCase, engine: any EngineServicing, model: AppModel,
                           modelName: String) async throws -> EvalRun {
        let scenario = evalCase.scenario
        let world = try await EvalWorld(evalCase, engine: engine, model: model)
        var run = EvalRun(scenario: scenario.id, model: modelName, expectedTurns: scenario.turns.count)
        do {
            for text in scenario.turns {
                let turn = try await play(text, scenario: scenario, in: world)
                run.turns.append(turn)
                // The next message would not make sense after a failed turn.
                if turn.timedOut || turn.error != nil { break }
            }
        } catch {
            await world.close()
            throw error
        }
        run.calendar = await world.calendar.storedEvents.sorted { $0.start < $1.start }.map {
            EvalScenario.Event(id: $0.id, title: $0.title, start: EvalTime.text($0.start), end: EvalTime.text($0.end))
        }
        if let composer = world.services.apple?.mail.composer, composer.isOpen { run.draft = composer.to }
        run.webRequests = EvalWebTransport.requests
        run.contacted = world.contacted
        await world.close()
        return run
    }

    private static func play(_ text: String, scenario: EvalScenario, in world: EvalWorld) async throws -> EvalRun.Turn {
        let chat = world.chat
        var turn = EvalRun.Turn(user: text)
        let before = chat.selectedConversation?.orderedMessages.count ?? 0
        _ = world.engine.takeLog()
        let started = ContinuousClock.now
        chat.draft = text
        chat.send()
        guard chat.isGenerating else { throw EvalError.notSent(chat.errorMessage ?? "no reason given") }
        while chat.isGenerating {
            if let card = chat.toolApprovals.current(for: chat.selectedID) {
                let decision = scenario.approvals[card.toolName] ?? .decline
                turn.approvals.append(.init(tool: card.toolName, summary: card.presentation.summary,
                                            decision: decision))
                // The person ticks the senders they want; with none of them on
                // the card there is nothing to approve.
                for box in card.presentation.choices ?? [] {
                    let wanted = (scenario.ticks ?? []).contains { box.title.localizedCaseInsensitiveContains($0) }
                    chat.toolApprovals.tick(box.id, isOn: wanted, in: card.id)
                }
                if !chat.toolApprovals.answer(card.id, with: decision == .approve ? .approveOnce : .decline) {
                    chat.toolApprovals.answer(card.id, with: .decline)
                }
            }
            if ContinuousClock.now - started > .seconds(scenario.timeoutSeconds) {
                turn.timedOut = true
                chat.stop()
                break
            }
            try? await Task.sleep(for: .milliseconds(5))
        }
        await chat.waitUntilIdle()
        let log = world.engine.takeLog()
        turn.seconds = seconds(ContinuousClock.now - started)
        turn.secondsToFirstText = log.firstText.map { seconds($0 - started) }
        turn.promptTokens = log.promptTokens
        turn.completionTokens = log.completionTokens
        turn.modelText = log.text
        turn.error = chat.errorMessage

        let stored = (chat.selectedConversation?.orderedMessages ?? []).dropFirst(before)
        var results = stored.filter { $0.role == .tool }
        turn.calls = log.calls.map { call in
            let index = results.firstIndex { $0.toolCallID == call.id && $0.toolName == call.name }
            return EvalRun.Call(id: call.id, name: call.name, arguments: sorted(call.argumentsJSON),
                                result: index.map { results.remove(at: $0).content })
        }
        if let answer = stored.last, answer.role == .assistant, answer.toolCalls.isEmpty {
            turn.answer = answer.content
            turn.finish = answer.finishRawValue
        }
        if let shown = chat.messages.last, shown.role == .assistant {
            turn.sources = shown.citations.map { .init(number: $0.number, url: $0.url.absoluteString) }
        }
        return turn
    }

    private static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    /// The arguments with sorted keys; as written when they are not JSON.
    private static func sorted(_ json: String) -> String {
        guard let value = try? JSONSerialization.jsonObject(with: Data(json.utf8)),
              let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes])
        else { return json }
        return String(decoding: data, as: UTF8.self)
    }
}
