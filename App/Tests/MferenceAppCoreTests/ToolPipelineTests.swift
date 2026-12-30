import Foundation
@testable import MferenceAppCore
import Synchronization
import Testing

/// Answers approval requests from a script and remembers what was asked.
final class ScriptedApprover: ToolApprovalAsking {
    private let state: Mutex<(answers: [ToolApprovalAnswer], asked: [ToolApprovalRequest], granted: Set<ToolGrant>)>

    private let whileAsked: @Sendable () -> Void

    init(_ answers: [ToolApprovalAnswer] = [], granted: Set<ToolGrant> = [],
         whileAsked: @escaping @Sendable () -> Void = {}) {
        state = Mutex((answers, [], granted))
        self.whileAsked = whileAsked
    }

    var asked: [ToolApprovalRequest] { state.withLock { $0.asked } }

    func approvalGranted(_ grant: ToolGrant, conversation: UUID?) async -> Bool {
        state.withLock { $0.granted.contains(grant) }
    }

    func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
        whileAsked()
        return state.withLock { state in
            state.asked.append(request)
            let answer = state.answers.isEmpty ? .decline : state.answers.removeFirst()
            if answer == .allowForChat { state.granted.insert(request.grant) }
            return answer
        }
    }
}

/// Collects pipeline events.
final class EventLog: Sendable {
    private let events = Mutex<[ToolPipelineEvent]>([])
    var all: [ToolPipelineEvent] { events.withLock { $0 } }
    func append(_ event: ToolPipelineEvent) { events.withLock { $0.append(event) } }

    /// "call", "asked", "answered", "result" in order.
    var kinds: [String] {
        all.map {
            switch $0 {
            case .call: "call"
            case .permissionAsked: "asked"
            case .permissionAnswered: "answered"
            case .permissionCancelled: "cancelled"
            case .result: "result"
            case .finishedLater: "late"
            }
        }
    }

    /// The true outcome of a call that was still running when the answer stopped.
    var late: ToolCallResult? {
        all.lazy.compactMap { if case .finishedLater(let result) = $0 { result } else { nil } }.first
    }
}

@MainActor
@Suite struct ToolPipelineTests {
    static let calendar = FakeToolPlugin(id: "calendar", tools: [
        FakeToolPlugin.spec("read_events", .reads),
        FakeToolPlugin.spec("create_event", .changes, required: ["title"]),
        FakeToolPlugin.spec("send_invite", .sends),
    ])

    func answer(_ plugins: [any ToolPlugin], mode: ToolPermissionMode = .askFirst, chips: Set<ToolChip> = [],
                settings: [String: ToolSetting] = [:], conversation: UUID? = UUID(),
                sources: [ChatCitation] = [],
                mayLeaveMac: @escaping @Sendable () async -> WebAccess = { .open }) throws -> ToolAnswer {
        let registry = ToolRegistry()
        for plugin in plugins { _ = try registry.register(plugin) }
        return try #require(registry.makeAnswer(for: ToolRequest(conversation: conversation, mode: mode, chips: chips,
                                                                 settings: settings, sources: sources),
                                                mayLeaveMac: mayLeaveMac))
    }

    @Test func readsRunAndAreRecorded() async throws {
        let log = EventLog()
        let pipeline = ToolPipeline(record: log.append)
        let result = await pipeline.run(toolCall("read_events"), in: try answer([Self.calendar]))
        #expect(result.status == .ran)
        #expect(result.outcome.content == "ran read_events")
        #expect(result.pluginID == "calendar")
        #expect(result.effect == .reads)
        #expect(log.kinds == ["call", "result"])
    }

    @Test func badArgumentsComeBackAsAnErrorAndDoNotRun() async throws {
        let ran = Mutex(false)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 = true }; return ToolOutcome(content: "ran") }
        let approver = ScriptedApprover([.approveOnce])
        let result = await ToolPipeline(approvals: approver).run(toolCall("create_event"), in: try answer([plugin]))
        #expect(result.status == .badArguments)
        #expect(result.outcome.content == "create_event was not run: \"title\" is required. Fix the arguments and "
                + "call it again.")
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(!ran.withLock { $0 })
        #expect(approver.asked.isEmpty, "nothing is asked for a call that cannot run")
    }

    @Test func unknownToolIsAnErrorResult() async throws {
        let result = await ToolPipeline().run(toolCall("teleport"), in: try answer([Self.calendar]))
        #expect(result.status == .unknownTool)
        #expect(result.outcome.content == "There is no tool named teleport.")
    }

    @Test func readOnlyRefusesChangesWithAReason() async throws {
        let approver = ScriptedApprover([.approveOnce])
        let result = await ToolPipeline(approvals: approver)
            .run(toolCall("create_event", ["title": "Dentist"]), in: try answer([Self.calendar], mode: .readOnly))
        #expect(result.status == .refused)
        #expect(result.outcome.content.contains("Read only"))
        #expect(approver.asked.isEmpty)
    }

    @Test func turnedOffToolIsRefusedByName() async throws {
        let result = await ToolPipeline().run(toolCall("read_events"),
                                              in: try answer([Self.calendar], settings: ["read_events": .off]))
        #expect(result.status == .refused)
        #expect(result.outcome.content == "Read events is turned off in Settings, so it was not run. Answer without it.")
    }

    @Test func askFirstAsksThenRuns() async throws {
        let log = EventLog()
        let approver = ScriptedApprover([.approveOnce])
        let conversation = UUID()
        let result = await ToolPipeline(approvals: approver, record: log.append)
            .run(toolCall("create_event", ["title": "Dentist"]),
                 in: try answer([Self.calendar], conversation: conversation))
        #expect(result.status == .ran)
        #expect(log.kinds == ["call", "asked", "answered", "result"])
        let request = try #require(approver.asked.first)
        #expect(request.toolName == "create_event")
        #expect(request.conversation == conversation)
        #expect(request.effect == .changes)
        #expect(request.mayAllowForChat)
        #expect(request.presentation.summary == "Dentist")
    }

    @Test func declinedIsNotRun() async throws {
        let ran = Mutex(false)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 = true }; return ToolOutcome(content: "ran") }
        let result = await ToolPipeline(approvals: ScriptedApprover([.decline]))
            .run(toolCall("create_event", ["title": "Dentist"]), in: try answer([plugin]))
        #expect(result.status == .declined)
        #expect(result.outcome.content.hasPrefix("The person declined, so create event was not run."))
        #expect(!ran.withLock { $0 })
    }

    @Test func noApproverMeansNoChange() async throws {
        let result = await ToolPipeline().run(toolCall("create_event", ["title": "x"]), in: try answer([Self.calendar]))
        #expect(result.status == .refused)
    }

    @Test func allowForChatStopsAskingForThatTool() async throws {
        let approver = ScriptedApprover([.allowForChat])
        let pipeline = ToolPipeline(approvals: approver)
        let answer = try answer([Self.calendar])
        #expect(await pipeline.run(toolCall("create_event", ["title": "a"]), in: answer).status == .ran)
        #expect(await pipeline.run(toolCall("create_event", ["title": "b"], id: "c2"), in: answer).status == .ran)
        #expect(approver.asked.count == 1)
        // Sends ask every time and never offer "allow for this chat".
        _ = await pipeline.run(toolCall("send_invite"), in: answer)
        #expect(approver.asked.last?.mayAllowForChat == false)
    }

    @Test func allowChangesRunsChangesAndStillAsksToSend() async throws {
        let approver = ScriptedApprover([.approveOnce])
        let pipeline = ToolPipeline(approvals: approver)
        let answer = try answer([Self.calendar], mode: .allowChanges)
        #expect(await pipeline.run(toolCall("create_event", ["title": "a"]), in: answer).status == .ran)
        #expect(approver.asked.isEmpty)
        #expect(await pipeline.run(toolCall("send_invite"), in: answer).status == .ran)
        #expect(approver.asked.map(\.toolName) == ["send_invite"])
    }

    @Test func longResultsKeepHeadAndTailAndTheWholeText() async throws {
        let text = (1...400).map { "line \($0) " + String(repeating: "x", count: 40) }.joined(separator: "\n")
        var plugin = Self.calendar
        plugin.handler = { _ in ToolOutcome(content: text) }
        let limits = ToolPipelineLimits(maxResultCharacters: 2_000)
        let result = await ToolPipeline(limits: limits).run(toolCall("read_events"), in: try answer([plugin]))
        #expect(result.fullContent == text)
        #expect(result.charactersLeftOut > 0)
        #expect(result.outcome.content.hasPrefix("line 1 "))
        #expect(result.outcome.content.hasSuffix(String(text.suffix(30))))
        #expect(result.outcome.content.contains("characters left out"))
        #expect(result.outcome.content.count < 2_100)
        let count = result.charactersLeftOut.formatted(.number.locale(Locale(identifier: "en_US")))
        #expect(result.outcome.content.contains("\n… \(count) characters left out …\n"))
    }

    @Test func shortenLeavesShortTextAlone() {
        let (text, leftOut) = ToolPipeline.shorten("short", limits: ToolPipelineLimits(maxResultCharacters: 500))
        #expect(text == "short")
        #expect(leftOut == 0)
        // Just over the budget: cutting would only add the marker.
        let barely = String(repeating: "a", count: 520)
        #expect(ToolPipeline.shorten(barely, limits: ToolPipelineLimits(maxResultCharacters: 500)).text == barely)
        // Out-of-range limits set after init are clamped, not trapped on.
        var wild = ToolPipelineLimits(maxResultCharacters: 500)
        wild.headShare = 1.5
        wild.maxResultCharacters = -10
        let clamped = ToolPipeline.shorten(String(repeating: "b", count: 2_000), limits: wild)
        #expect(clamped.leftOut == 1_800)
        wild.headShare = .nan
        #expect(ToolPipeline.shorten(String(repeating: "b", count: 2_000), limits: wild).leftOut == 1_800)
        wild.maxResultCharacters = .max
        #expect(ToolPipeline.shorten(String(repeating: "b", count: 2_000), limits: wild).leftOut == 0)
        let long = String(repeating: "a", count: 1_000)
        let (cut, cutOut) = ToolPipeline.shorten(long, limits: ToolPipelineLimits(maxResultCharacters: 500))
        #expect(cutOut == 500)
        #expect(cut == String(repeating: "a", count: 350) + "\n… 500 characters left out …\n"
                + String(repeating: "a", count: 150))
    }

    @Test func timeoutCancelsAndKeepsWhatTheToolHad() async throws {
        var plugin = Self.calendar
        plugin.handler = { _ in
            try? await Task.sleep(for: .seconds(30))
            return ToolOutcome(content: Task.isCancelled ? "partial" : "full")
        }
        let limits = ToolPipelineLimits(callTimeout: .milliseconds(50), cancelGrace: .seconds(5))
        let started = ContinuousClock.now
        let result = await ToolPipeline(limits: limits).run(toolCall("read_events"), in: try answer([plugin]))
        #expect(result.status == .timedOut)
        #expect(result.outcome.content == "partial")
        #expect(ContinuousClock.now - started < .seconds(5))
    }

    @Test func aToolThatIgnoresCancellationIsLeftBehind() async throws {
        var plugin = Self.calendar
        plugin.handler = { _ in
            // Ignores cancellation for far longer than the test's bound (a
            // detached sleep is not cancelled with it), so a busy machine
            // cannot blur "left behind" with "waited for".
            await Task.detached { try? await Task.sleep(for: .seconds(30)) }.value
            return ToolOutcome(content: "late")
        }
        let limits = ToolPipelineLimits(callTimeout: .milliseconds(50), cancelGrace: .milliseconds(50))
        let started = ContinuousClock.now
        let result = await ToolPipeline(limits: limits).run(toolCall("read_events"), in: try answer([plugin]))
        #expect(result.status == .timedOut)
        #expect(result.outcome.content.hasPrefix("Read events took longer than 1 second and was stopped."))
        #expect(result.outcome.steps.first?.kind == .failed)
        #expect(ContinuousClock.now - started < .seconds(10))
    }

    @Test func noTimeoutWaitsForTheTool() async throws {
        var plugin = Self.calendar
        plugin.handler = { _ in
            await Task.detached { try? await Task.sleep(for: .milliseconds(200)) }.value
            return ToolOutcome(content: "done")
        }
        // The same tool is given up on with a short timeout...
        let short = ToolPipelineLimits(callTimeout: .milliseconds(20), cancelGrace: .milliseconds(20))
        #expect(await ToolPipeline(limits: short).run(toolCall("read_events"), in: try answer([plugin])).status
                == .timedOut)
        // ...and waited for without one.
        let none = ToolPipelineLimits(callTimeout: nil, cancelGrace: .milliseconds(20))
        let result = await ToolPipeline(limits: none).run(toolCall("read_events"), in: try answer([plugin]))
        #expect(result.status == .ran)
        #expect(result.outcome.content == "done")
    }

    @Test func cancellingTheAnswerStopsTheCall() async throws {
        let started = Mutex(false)
        var plugin = Self.calendar
        plugin.handler = { _ in
            started.withLock { $0 = true }
            try? await Task.sleep(for: .seconds(30))
            return ToolOutcome(content: Task.isCancelled ? "what it had" : "full")
        }
        let answer = try answer([plugin])
        let task = Task { await ToolPipeline(limits: ToolPipelineLimits(callTimeout: nil)).run(toolCall("read_events"), in: answer) }
        await waitUntil("the call starts") { started.withLock { $0 } }
        task.cancel()
        let result = await task.value
        #expect(result.status == .cancelled)
        #expect(result.outcome.content == "what it had")
    }

    @Test func hooksCanAnswerAndSeeResults() async throws {
        final class Guard: ToolCallHook {
            let seen = Mutex<[ToolCallStatus]>([])
            func willRun(_ call: ToolCall, spec: ToolSpec, in answer: ToolAnswer) async -> ToolOutcome? {
                call.id == "blocked" ? ToolOutcome(content: "You already did this.") : nil
            }
            func didRun(_ result: ToolCallResult, in answer: ToolAnswer) async {
                seen.withLock { $0.append(result.status) }
            }
        }
        let hook = Guard()
        let pipeline = ToolPipeline(hooks: [hook])
        let answer = try answer([Self.calendar])
        let blocked = await pipeline.run(toolCall("read_events", id: "blocked"), in: answer)
        #expect(blocked.status == .answeredByHook)
        #expect(blocked.outcome.content == "You already did this.")
        _ = await pipeline.run(toolCall("read_events"), in: answer)
        #expect(hook.seen.withLock { $0 } == [.answeredByHook, .ran])
    }

    @Test func sourcesAreNumberedAcrossPlugins() async throws {
        let citation: @Sendable (Int, String) -> ChatCitation = { n, host in
            ChatCitation(number: n, url: URL(string: "https://\(host).example")!, title: host)
        }
        var web = FakeToolPlugin(id: "web", tools: [FakeToolPlugin.spec("web_search", .leavesMac)], chip: .web)
        web.handler = { _ in ToolOutcome(content: "[1] A\n[2] B", citations: [citation(1, "a"), citation(2, "b")]) }
        var files = FakeToolPlugin(id: "files", tools: [FakeToolPlugin.spec("search_files", .reads)], chip: .files)
        files.handler = { _ in ToolOutcome(content: "[1] Lease.pdf", citations: [citation(1, "lease")]) }
        let pipeline = ToolPipeline()
        let both = try answer([web, files], chips: [.web, .files])
        #expect(await pipeline.run(toolCall("web_search"), in: both).outcome.citations.map(\.number) == [1, 2])
        let file = await pipeline.run(toolCall("search_files"), in: both).outcome
        #expect(file.citations.map(\.number) == [3])
        #expect(file.content == "[3] Lease.pdf")
        // A new chat with one plugin starts at 1.
        let alone = try answer([files], chips: [.files])
        #expect(await pipeline.run(toolCall("search_files"), in: alone).outcome.content == "[1] Lease.pdf")
    }

    nonisolated static func source(_ number: Int, _ url: String) -> ChatCitation {
        ChatCitation(number: number, url: URL(string: url)!, title: url)
    }

    nonisolated static func web(_ results: [(Int, String)]) -> FakeToolPlugin {
        var web = FakeToolPlugin(id: "web", tools: [FakeToolPlugin.spec("web_search", .leavesMac)], chip: .web)
        web.handler = { _ in
            ToolOutcome(content: results.map { "[\($0.0)] \($0.1)" }.joined(separator: "\n"),
                        citations: results.map { source($0.0, $0.1) })
        }
        return web
    }

    @Test func aLaterAnswerContinuesTheChatsNumbers() async throws {
        let earlier = [Self.source(1, "https://a.example/x"), Self.source(2, "https://b.example/")]
        let answer = try answer([Self.web([(1, "https://c.example/"), (2, "https://d.example/")])],
                                chips: [.web], sources: earlier)
        let outcome = await ToolPipeline().run(toolCall("web_search"), in: answer).outcome
        #expect(outcome.citations.map(\.number) == [3, 4])
        #expect(outcome.content == "[3] https://c.example/\n[4] https://d.example/")
        #expect(earlier.map(\.number) == [1, 2], "earlier answers' sources are not rewritten")
    }

    @Test func aPageFoundAgainKeepsItsNumber() async throws {
        let earlier = [Self.source(1, "https://a.example/x"), Self.source(2, "https://b.example/")]
        // The same pages, spelled differently (case, fragment, trailing slash).
        let answer = try answer([Self.web([(1, "https://new.example/"), (2, "HTTPS://B.Example"),
                                           (3, "https://A.example/x#part")])],
                                chips: [.web], sources: earlier)
        let outcome = await ToolPipeline().run(toolCall("web_search"), in: answer).outcome
        #expect(outcome.citations.map(\.number) == [3, 2, 1])
        #expect(outcome.content == "[3] https://new.example/\n[2] HTTPS://B.Example\n[1] https://A.example/x#part")
    }

    @Test func oneURLFromTwoPluginsGetsOneNumber() async throws {
        var files = FakeToolPlugin(id: "files", tools: [FakeToolPlugin.spec("search_files", .reads)], chip: .files)
        files.handler = { _ in
            ToolOutcome(content: "[1] same", citations: [Self.source(1, "https://shared.example/page")])
        }
        let answer = try answer([Self.web([(1, "https://shared.example/page"), (2, "https://other.example/")]), files],
                                chips: [.web, .files])
        let pipeline = ToolPipeline()
        #expect(await pipeline.run(toolCall("web_search"), in: answer).outcome.citations.map(\.number) == [1, 2])
        let file = await pipeline.run(toolCall("search_files"), in: answer).outcome
        #expect(file.citations.map(\.number) == [1])
        #expect(file.content == "[1] same")
    }

    @Test func numbersAreNeverReusedEvenFromOlderChats() async throws {
        // Before chat-wide numbering every answer started at [1], so one
        // number can name two pages. New sources start above every used one.
        let earlier = [Self.source(1, "https://a.example/"), Self.source(1, "https://b.example/"),
                       Self.source(5, "https://c.example/")]
        let answer = try answer([Self.web([(1, "https://b.example/"), (2, "https://new.example/")])],
                                chips: [.web], sources: earlier)
        let outcome = await ToolPipeline().run(toolCall("web_search"), in: answer).outcome
        #expect(outcome.citations.map(\.number) == [1, 6])
    }

    @Test func filesAreKeyedByTheirPath() {
        #expect(ToolAnswer.sourceKey(URL(filePath: "/tmp/a/../a/Lease.pdf"))
                == ToolAnswer.sourceKey(URL(filePath: "/tmp/a/Lease.pdf")))
        #expect(ToolAnswer.sourceKey(URL(string: "https://x.example/A")!)
                != ToolAnswer.sourceKey(URL(string: "https://x.example/a")!), "paths keep their case")
    }

    @Test func aToolThatCannotRunIsRefusedBeforeAnyQuestion() async throws {
        let approver = ScriptedApprover([.allowForChat])
        let files = FakeToolPlugin(id: "files", tools: [FakeToolPlugin.spec("search_files", .reads)], chip: .files)
        // Files chip off, the tool set to Ask: a call must not show an approval.
        let off = try answer([Self.calendar, files], settings: ["search_files": .ask])
        let result = await ToolPipeline(approvals: approver).run(toolCall("search_files"), in: off)
        #expect(result.status == .refused)
        #expect(approver.asked.isEmpty)
        // A plugin that cannot run now: no question either.
        var down = FakeToolPlugin(id: "notes", tools: [FakeToolPlugin.spec("create_note", .changes)])
        down.available = false
        let unavailable = try answer([Self.calendar, down])
        #expect(await ToolPipeline(approvals: approver).run(toolCall("create_note"), in: unavailable).status == .refused)
        #expect(approver.asked.isEmpty)
    }

    @Test func refusalsComeBeforeArgumentErrors() async throws {
        let result = await ToolPipeline().run(toolCall("create_event"),
                                              in: try answer([Self.calendar], mode: .readOnly))
        #expect(result.status == .refused, "a call that cannot run is not invited to fix its arguments")
    }

    @Test func changeToolsAreNeverAbandonedMidRun() async throws {
        var plugin = Self.calendar
        plugin.handler = { _ in
            // Slower than the timeout: a change is never timed out.
            await Task.detached { try? await Task.sleep(for: .milliseconds(400)) }.value
            return ToolOutcome(content: "created")
        }
        let limits = ToolPipelineLimits(callTimeout: .milliseconds(50), cancelGrace: .milliseconds(50))
        let result = await ToolPipeline(limits: limits, approvals: ScriptedApprover([.approveOnce]))
            .run(toolCall("create_event", ["title": "Dentist"]), in: try answer([plugin]))
        #expect(result.status == .ran)
        #expect(result.outcome.content == "created")
    }

    @Test func stopThroughTheApprovalsServiceIsNotADecline() async throws {
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([Self.calendar], conversation: conversation)
        let log = EventLog()
        let task = Task {
            await ToolPipeline(approvals: approvals, record: log.append)
                .run(toolCall("create_event", ["title": "x"]), in: answer)
        }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        // The chat's Stop clears the chat's questions, then cancels the answer.
        approvals.cancelAll(in: conversation)
        let result = await task.value
        task.cancel()
        #expect(result.status == .cancelled)
        #expect(!result.outcome.content.contains("declined"))
        #expect(log.all.contains { if case .permissionCancelled = $0 { true } else { false } })
    }

    @Test func anAnswerJustBeforeStopIsLoggedAndNothingStarts() async throws {
        let ran = Mutex(0)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "ran") }
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([plugin], conversation: conversation)
        let log = EventLog()
        let task = Task {
            await ToolPipeline(approvals: approvals, record: log.append)
                .run(toolCall("create_event", ["title": "x"]), in: answer)
        }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        let request = try #require(approvals.current(for: conversation))
        // The person approves, and Stop lands before the call resumes.
        #expect(approvals.answer(request.id, with: .approveOnce))
        task.cancel()
        let result = await task.value
        #expect(result.status == .cancelled)
        #expect(ran.withLock { $0 } == 0)
        #expect(log.all.contains { if case .permissionAnswered(_, .approveOnce) = $0 { true } else { false } })
        #expect(!log.all.contains { if case .permissionCancelled = $0 { true } else { false } })
    }

    @Test func aStoppedAnswerStartsNoChange() async throws {
        let ran = Mutex(0)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "created") }
        let answer = try answer([plugin], mode: .allowChanges)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return await ToolPipeline().run(toolCall("create_event", ["title": "Dentist"]), in: answer)
        }
        let result = await task.value
        #expect(result.status == .cancelled)
        #expect(ran.withLock { $0 } == 0)
    }

    @Test func closingWhileAQuestionWaitsStopsTheChange() async throws {
        let ran = Mutex(0)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "created") }
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([plugin], conversation: conversation)
        let task = Task { await ToolPipeline(approvals: approvals).run(toolCall("create_event", ["title": "x"]), in: answer) }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        answer.closeTools()
        let request = try #require(approvals.current(for: conversation))
        approvals.answer(request.id, with: .approveOnce)
        #expect(await task.value.status == .closed)
        #expect(ran.withLock { $0 } == 0)
    }

    @Test func narrowingTheModeMidAnswerApplies() async throws {
        let ran = Mutex(0)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "created") }
        let answer = try answer([plugin], mode: .allowChanges)
        let before = answer.toolsSignature
        answer.updatePermissions(mode: .readOnly, settings: [:])
        let refused = await ToolPipeline().run(toolCall("create_event", ["title": "x"]), in: answer)
        #expect(refused.status == .refused)
        answer.updatePermissions(mode: .allowChanges, settings: ["read_events": .off])
        #expect(await ToolPipeline().run(toolCall("read_events"), in: answer).status == .refused)
        #expect(ran.withLock { $0 } == 0)
        #expect(answer.toolsSignature == before, "the list the model sees does not change")
    }

    /// A tool that sends: Web and Offline mode bind it like a web search.
    private static func sending(_ ran: @escaping @Sendable () -> Void) -> FakeToolPlugin {
        FakeToolPlugin(id: "mail", tools: [
            ToolSpec(definition: FakeToolPlugin.spec("send", .sends).definition, effect: .sends, title: "Send",
                     leavesMac: true),
        ], handler: { _ in ran(); return ToolOutcome(content: "sent") })
    }

    @Test func offlineModeStopsASendAfterItWasApproved() async throws {
        let ran = Mutex(0), online = Mutex(true)
        let conversation = UUID()
        let answer = try answer([Self.sending { ran.withLock { $0 += 1 } }], chips: [.web], conversation: conversation,
                                mayLeaveMac: { online.withLock { $0 } ? .open : .offline })
        let approvals = ToolApprovals()
        let task = Task { await ToolPipeline(approvals: approvals).run(toolCall("send"), in: answer) }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        online.withLock { $0 = false }
        approvals.answer(try #require(approvals.current(for: conversation)).id, with: .approveOnce)
        #expect(await task.value.status == .refused)
        // Offline from the start: refused without a question.
        #expect(await ToolPipeline(approvals: approvals).run(toolCall("send"), in: answer).status == .refused)
        #expect(ran.withLock { $0 } == 0)
        online.withLock { $0 = true }
        #expect(await ToolPipeline(approvals: ScriptedApprover([.approveOnce])).run(toolCall("send"), in: answer)
            .status == .ran)
        #expect(ran.withLock { $0 } == 1)
    }

    /// The model and the person hear which switch it was, also when the
    /// answer started with the web blocked and so has no Web chip.
    @Test(arguments: [
        (WebAccess.offline, true, "Offline mode is on"),
        (.offline, false, "Offline mode is on"),
        (.offInSettings, true, "web search is turned off in Settings"),
        (.offInSettings, false, "web search is turned off in Settings"),
        (.open, false, "web search is off in this chat"),
    ])
    func aRefusalNamesTheSwitchThatStoppedIt(access: WebAccess, chip: Bool, reason: String) async throws {
        let answer = try answer([Self.sending {}, Self.calendar], chips: chip ? [.web] : [], mayLeaveMac: { access })
        let refused = await ToolPipeline().run(toolCall("send"), in: answer)
        #expect(refused.status == .refused)
        for other in ["Offline mode is on", "web search is turned off in Settings", "web search is off in this chat"] {
            #expect(refused.fullContent.contains(other) == (other == reason), "\(refused.fullContent)")
        }
        #expect(refused.outcome.steps.map(\.detail) == [refused.fullContent])
    }

    @Test func turningWebOffMidAnswerStopsASend() async throws {
        let ran = Mutex(0)
        let plugin = Self.sending { ran.withLock { $0 += 1 } }
        let web = try answer([plugin], chips: [.web])
        let before = web.toolsSignature
        web.updateWeb(enabled: false)
        let approver = ScriptedApprover([.approveOnce])
        #expect(await ToolPipeline(approvals: approver).run(toolCall("send"), in: web).status == .refused)
        #expect(approver.asked.isEmpty && ran.withLock { $0 } == 0)
        #expect(web.toolsSignature == before)
        // An answer that started without Web never gains it.
        let local = try answer([plugin, Self.calendar])
        local.updateWeb(enabled: true)
        #expect(await ToolPipeline(approvals: approver).run(toolCall("send"), in: local).status == .refused)
    }

    enum Meanwhile: CaseIterable, Sendable { case nothing, stop, webOff, offline, permission }

    /// A send that looks something up first asks, right before it acts,
    /// whether it still may. Stop does not cancel a send, so its own task
    /// would not tell.
    @Test(arguments: Meanwhile.allCases)
    func aSendThatWaitedAsksWhetherItMayStillStart(meanwhile: Meanwhile) async throws {
        let online = Mutex(true), mayStart = Mutex<(@Sendable () async -> Bool)?>(nil)
        let isWaiting = Mutex(false), goesOn = Mutex(false), said = Mutex<Bool?>(nil)
        var plugin = Self.sending {}
        plugin.onRun = { context in mayStart.withLock { $0 = context.mayStillStart } }
        plugin.handler = { _ in
            isWaiting.withLock { $0 = true }
            while !goesOn.withLock({ $0 }) { try? await Task.sleep(for: .milliseconds(5)) }
            let ask = mayStart.withLock { $0 }
            let may = await ask?()
            said.withLock { $0 = may }
            return ToolOutcome(content: "sent")
        }
        let answer = try answer([plugin], chips: [.web], mayLeaveMac: { online.withLock { $0 } ? .open : .offline })
        let task = Task {
            await ToolPipeline(approvals: ScriptedApprover([.approveOnce])).run(toolCall("send"), in: answer)
        }
        await waitUntil("the send waits") { isWaiting.withLock { $0 } }
        switch meanwhile {
        case .nothing: break
        case .stop:
            // The answer ends at once; the send goes on by itself.
            task.cancel()
            _ = await task.value
        case .webOff: answer.updateWeb(enabled: false)
        case .offline: online.withLock { $0 = false }
        case .permission: answer.updatePermissions(mode: .readOnly, settings: [:])
        }
        goesOn.withLock { $0 = true }
        await waitUntil("the send asked") { said.withLock { $0 } != nil }
        #expect(said.withLock { $0 } == (meanwhile == .nothing))
        _ = await task.value
    }

    /// Web off stops what leaves the Mac, not an approved change that stays.
    @Test(arguments: [false, true])
    func turningWebOffWhileACardWaitsStopsOnlyWhatLeaves(leavesMac: Bool) async throws {
        let ran = Mutex(0)
        let plugin = FakeToolPlugin(id: "notes", tools: [
            ToolSpec(definition: FakeToolPlugin.spec("save", .changes).definition, effect: .changes, title: "Save",
                     leavesMac: leavesMac),
        ], handler: { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "saved") })
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([plugin], chips: [.web], conversation: conversation)
        let task = Task { await ToolPipeline(approvals: approvals).run(toolCall("save"), in: answer) }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        answer.updateWeb(enabled: false)
        approvals.answer(try #require(approvals.current(for: conversation)).id, with: .approveOnce)
        #expect(await task.value.status == (leavesMac ? .refused : .ran))
        #expect(ran.withLock { $0 } == (leavesMac ? 0 : 1))
    }

    /// Some calls of one tool name a site and some do not: allowing one kind
    /// never covers the other.
    @Test(arguments: [true, false])
    func aGrantForASiteAndOneForTheToolStayApart(siteFirst: Bool) async throws {
        let plugin = FakeToolPlugin(id: "browser", tools: [FakeToolPlugin.spec("look", .reads, defaultSetting: .ask)],
                                    scopeArgument: "site")
        let approver = ScriptedApprover([.allowForChat, .decline])
        let pipeline = ToolPipeline(approvals: approver)
        let answer = try answer([plugin])
        let calls = [toolCall("look", ["site": "a.example"]), toolCall("look")]
        let allowed = siteFirst ? calls[0] : calls[1], other = siteFirst ? calls[1] : calls[0]
        #expect(await pipeline.run(allowed, in: answer).status == .ran)
        #expect(await pipeline.run(allowed, in: answer).status == .ran)
        #expect(approver.asked.count == 1, "the same kind is covered")
        #expect(await pipeline.run(other, in: answer).status == .declined)
        let site = ToolGrant.scope(plugin: "browser", "a.example"), tool = ToolGrant.tool("look")
        #expect(approver.asked.map(\.grant) == (siteFirst ? [site, tool] : [tool, site]))
    }

    /// Allowing one site covers looking at it with any of the plugin's
    /// tools. A tool that changes something there still asks for itself.
    @Test func aSiteGrantCoversLookingButNeverChanges() async throws {
        let plugin = FakeToolPlugin(id: "browser", tools: [
            FakeToolPlugin.spec("open", .leavesMac, defaultSetting: .ask),
            FakeToolPlugin.spec("read", .leavesMac, defaultSetting: .ask),
            FakeToolPlugin.spec("rename", .changes),
        ], scopeArgument: "site")
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([plugin], chips: [.web], conversation: conversation)
        let pipeline = ToolPipeline(approvals: approvals)
        let open = Task { await pipeline.run(toolCall("open", ["site": "a.example"]), in: answer) }
        await waitUntil("the site's card shows") { approvals.current(for: conversation) != nil }
        let card = try #require(approvals.current(for: conversation))
        #expect(card.grant == .scope(plugin: "browser", "a.example"))
        approvals.answer(card.id, with: .allowForChat)
        #expect(await open.value.status == .ran)
        #expect(await pipeline.run(toolCall("read", ["site": "a.example"]), in: answer).status == .ran)

        for call in [toolCall("read", ["site": "b.example"]), toolCall("rename", ["site": "a.example"])] {
            let task = Task { await pipeline.run(call, in: answer) }
            for _ in 0..<200 where approvals.current(for: conversation) == nil {
                try await Task.sleep(for: .milliseconds(5))
            }
            let next = approvals.current(for: conversation)
            #expect(next?.toolName == call.name, "\(call.name) must ask")
            if let next { approvals.answer(next.id, with: .decline) }
            #expect(await task.value.status == .declined)
        }
    }

    /// A change inside a site asks every time. Its card offers no chat-wide
    /// answer, so one click can never cover another site or a waiting card.
    @Test func aChangeInsideASiteIsNeverAllowedForTheWholeChat() async throws {
        let plugin = FakeToolPlugin(id: "browser", tools: [FakeToolPlugin.spec("rename", .changes)],
                                    scopeArgument: "site")
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([plugin], conversation: conversation)
        let pipeline = ToolPipeline(approvals: approvals)
        let first = Task { await pipeline.run(toolCall("rename", ["site": "a.example"]), in: answer) }
        await waitUntil("the first card shows") { approvals.pending.count == 1 }
        let waiting = Task { await pipeline.run(toolCall("rename", ["site": "b.example"]), in: answer) }
        await waitUntil("the second card waits") { approvals.pending.count == 2 }
        #expect(approvals.pending.map(\.mayAllowForChat) == [false, false])

        approvals.answer(try #require(approvals.pending.first).id, with: .allowForChat)
        #expect(await first.value.status == .ran)
        #expect(approvals.pending.count == 1, "the other site's card must still wait")
        #expect(approvals.grants[conversation, default: []].isEmpty)
        if let next = approvals.pending.first { approvals.answer(next.id, with: .decline) }
        #expect(await waiting.value.status == .declined)

        let again = Task { await pipeline.run(toolCall("rename", ["site": "a.example"]), in: answer) }
        for _ in 0..<200 where approvals.pending.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        #expect(approvals.pending.count == 1, "the same site must ask again")
        if let next = approvals.pending.first { approvals.answer(next.id, with: .decline) }
        #expect(await again.value.status == .declined)
    }

    @Test func aQuestionShowsEveryArgument() async throws {
        let approver = ScriptedApprover([.decline])
        let call = ToolCall(id: "c1", name: "pay", arguments: .object([
            "to": .string("Shop"), "amount": .number(42), "items": .array([.object(["sku": .string("A1")])]),
        ]), argumentsJSON: "{}")
        let plugin = FakeToolPlugin(id: "shop", tools: [FakeToolPlugin.spec("pay", .buys)])
        _ = await ToolPipeline(approvals: approver).run(call, in: try answer([plugin]))
        let shown = try #require(approver.asked.first)
        #expect(shown.presentation.preview == "amount: 42\nitems: [{\"sku\":\"A1\"}]\nto: Shop")
        #expect(!shown.mayAllowForChat)
    }

    private static let shop = FakeToolPlugin(id: "shop", tools: [FakeToolPlugin.spec("pay", .buys)])

    /// A value from outside cannot pass for another argument, and what
    /// nobody could see is not there.
    @Test(arguments: [
        ("Shop\nto: Mom", "Shop ⏎ to: Mom"),
        ("Shop\r\nto: Mom", "Shop ⏎ to: Mom"),
        ("Shop\u{2028}to: Mom", "Shop ⏎ to: Mom"),
        ("Shop" + String(repeating: " ", count: 200) + "to: Mom", "Shop to: Mom"),
        ("Shop\u{202E}moM", "ShopmoM"),
        ("Sh\u{200B}op", "Shop"),
        ("Shop\u{1B}[2J", "Shop[2J"),
    ])
    func aValueStaysOnItsOwnLineOfTheQuestion(value: String, shown: String) async throws {
        let approver = ScriptedApprover([.decline])
        let call = toolCall("pay", ["amount": "5", "to": value])
        _ = await ToolPipeline(approvals: approver).run(call, in: try answer([Self.shop]))
        let card = try #require(approver.asked.first).presentation
        #expect(card.preview == "amount: 5\nto: \(shown)")
        #expect(card.summary == "5 · \(shown)")
    }

    @Test func namesAndNestedValuesStayOnOneLineToo() async throws {
        let approver = ScriptedApprover([.decline])
        let call = ToolCall(id: "c1", name: "pay", arguments: .object([
            "note\nto": .string("Mom"), "items": .array([.string("a\u{2028}to: Mom\u{202E}")]),
        ]), argumentsJSON: "{}")
        _ = await ToolPipeline(approvals: approver).run(call, in: try answer([Self.shop]))
        #expect(approver.asked.first?.presentation.preview == "items: [\"a ⏎ to: Mom\"]\nnote ⏎ to: Mom")
    }

    /// The middle of a long value can be the part that matters.
    @Test func aQuestionShowsALongValueWhole() async throws {
        let approver = ScriptedApprover([.decline, .decline])
        let long = String(repeating: "x", count: 1_000)
        let body = "start \(long) to: Mom \(long) end"
        for arguments in [["body": body, "to": "Shop"], ["body": body]] {
            _ = await ToolPipeline(approvals: approver).run(toolCall("pay", arguments), in: try answer([Self.shop]))
        }
        let shown = approver.asked.map(\.presentation)
        #expect(shown.map(\.preview) == ["body: \(body)\nto: Shop", "body: \(body)"])
        // The line above it is only a summary, and says that it is cut.
        #expect(shown.allSatisfy { $0.summary.count < 400 && $0.summary.contains(" characters left out … ") })
    }

    @Test func narrowingWhileAQuestionWaitsRefusesTheApprovedCall() async throws {
        let ran = Mutex(0)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "created") }
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([plugin], conversation: conversation)
        let task = Task { await ToolPipeline(approvals: approvals).run(toolCall("create_event", ["title": "x"]), in: answer) }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        answer.updatePermissions(mode: .readOnly, settings: [:])
        let request = try #require(approvals.current(for: conversation))
        approvals.answer(request.id, with: .approveOnce)
        #expect(await task.value.status == .refused)
        #expect(ran.withLock { $0 } == 0)
    }

    @Test func aStopReturnsAtOnceAndTheWriteGoesOnUncancelled() async throws {
        let started = Mutex(false)
        let release = Mutex(false)
        var plugin = Self.calendar
        plugin.handler = { _ in
            started.withLock { $0 = true }
            while !release.withLock({ $0 }) {
                await Task.detached { try? await Task.sleep(for: .milliseconds(5)) }.value
            }
            // A multi-step write checks between steps.
            return ToolOutcome(content: Task.isCancelled ? "half made" : "event and alarms created")
        }
        let log = EventLog()
        let answer = try answer([plugin], mode: .allowChanges)
        let task = Task {
            await ToolPipeline(record: log.append).run(toolCall("create_event", ["title": "x"], id: "c1"), in: answer)
        }
        await waitUntil("the write starts") { started.withLock { $0 } }
        task.cancel()
        // Stop returns while the write is still held up.
        let result = await task.value
        #expect(result.status == .stillRunning)
        #expect(result.outcome.content.contains("outcome is not known yet"))
        #expect(!log.all.contains { if case .finishedLater = $0 { true } else { false } })
        release.withLock { $0 = true }
        await waitUntil("the true outcome arrives") { log.late != nil }
        let late = try #require(log.late)
        #expect(late.status == .ran)
        #expect(late.call.id == "c1")
        #expect(late.outcome.content == "event and alarms created", "the write was not cancelled")
        #expect(ToolPipeline.lateNote(for: late).hasSuffix("What it returned:\nevent and alarms created"))
    }

    @Test func aWriteThatFinishesFirstIsReportedAsRun() async throws {
        var plugin = Self.calendar
        plugin.handler = { _ in ToolOutcome(content: "created") }
        let log = EventLog()
        let result = await ToolPipeline(record: log.append)
            .run(toolCall("create_event", ["title": "x"]), in: try answer([plugin], mode: .allowChanges))
        #expect(result.status == .ran)
        #expect(!log.all.contains { if case .finishedLater = $0 { true } else { false } })
    }

    @Test func wideningMidAnswerApplies() async throws {
        let answer = try answer([Self.calendar], mode: .readOnly)
        #expect(await ToolPipeline().run(toolCall("create_event", ["title": "x"]), in: answer).status == .refused)
        answer.updatePermissions(mode: .allowChanges, settings: [:])
        #expect(await ToolPipeline().run(toolCall("create_event", ["title": "x"]), in: answer).status == .ran)
        #expect(answer.request.mode == .readOnly, "the request keeps the values the answer started with")
    }

    @Test func aStopNeverWaitsOnAHungWrite() async throws {
        let started = Mutex(false)
        var plugin = Self.calendar
        plugin.handler = { _ in
            started.withLock { $0 = true }
            // A write that hangs (a consent sheet nobody answers).
            await Task.detached { try? await Task.sleep(for: .seconds(30)) }.value
            return ToolOutcome(content: "created")
        }
        let answer = try answer([plugin], mode: .allowChanges)
        let task = Task { await ToolPipeline().run(toolCall("create_event", ["title": "x"]), in: answer) }
        await waitUntil("the write starts") { started.withLock { $0 } }
        let stopped = ContinuousClock.now
        task.cancel()
        let result = await task.value
        #expect(result.status == .stillRunning)
        #expect(ContinuousClock.now - stopped < .seconds(10), "Stop returns without waiting for the write")
    }

    @Test func stoppingDuringAQuestionIsNotADecline() async throws {
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([Self.calendar], conversation: conversation)
        let log = EventLog()
        let task = Task {
            await ToolPipeline(approvals: approvals, record: log.append)
                .run(toolCall("create_event", ["title": "x"]), in: answer)
        }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        task.cancel()
        let result = await task.value
        #expect(result.status == .cancelled)
        #expect(!result.outcome.content.contains("declined"))
        #expect(log.all.contains { if case .permissionCancelled = $0 { true } else { false } })
        #expect(!log.all.contains { if case .permissionAnswered = $0 { true } else { false } },
                "the log does not say the person declined")
    }

    @Test func closedToolsAnswerWithoutRunningAndKeepTheList() async throws {
        let ran = Mutex(0)
        var plugin = Self.calendar
        plugin.handler = { _ in ran.withLock { $0 += 1 }; return ToolOutcome(content: "ran") }
        let approver = ScriptedApprover([.approveOnce])
        let answer = try answer([plugin])
        let before = answer.toolsSignature
        answer.closeTools()
        #expect(answer.toolsClosed)
        for name in ["read_events", "create_event", "teleport"] {
            let result = await ToolPipeline(approvals: approver).run(toolCall(name, ["title": "x"]), in: answer)
            #expect(result.status == .closed)
            #expect(result.outcome.content == ToolPipeline.closedMessage)
        }
        #expect(ran.withLock { $0 } == 0)
        #expect(approver.asked.isEmpty)
        #expect(answer.toolsSignature == before)
        #expect(answer.definitions.count == 3)
    }

    @Test func withdrawnToolsStayListedAndAreAnsweredWithoutRunning() async throws {
        let ran = Mutex(0)
        var plugin = Self.calendar
        plugin.handler = { call in
            ran.withLock { $0 += 1 }
            return ToolOutcome(content: "nothing to read", withdrawnTools: ["read_events"])
        }
        let answer = try answer([plugin])
        let before = answer.toolsSignature
        let first = await ToolPipeline().run(toolCall("read_events"), in: answer)
        #expect(first.status == .ran)
        #expect(first.outcome.withdrawnTools == ["read_events"])
        #expect(answer.withdrawnTools == ["read_events"])
        let second = await ToolPipeline().run(toolCall("read_events", id: "c2"), in: answer)
        #expect(second.status == .withdrawn)
        #expect(second.outcome.content.hasPrefix("Read events cannot help any more in this answer"))
        #expect(ran.withLock { $0 } == 1)
        #expect(answer.toolsSignature == before)
    }

    @Test func approvalsServiceDrivesThePipeline() async throws {
        let approvals = ToolApprovals()
        let conversation = UUID()
        let answer = try answer([Self.calendar], conversation: conversation)
        let task = Task { await ToolPipeline(approvals: approvals).run(toolCall("create_event", ["title": "x"]), in: answer) }
        await waitUntil("the request shows") { approvals.current(for: conversation) != nil }
        let request = try #require(approvals.current(for: conversation))
        #expect(approvals.answer(request.id, with: .allowForChat))
        #expect(!approvals.answer(request.id, with: .decline), "a second answer is ignored")
        #expect(await task.value.status == .ran)
        #expect(approvals.isAllowedForChat("create_event", in: conversation))
        // Granted: the next call does not ask.
        let next = await ToolPipeline(approvals: approvals).run(toolCall("create_event", ["title": "y"]), in: answer)
        #expect(next.status == .ran)
        #expect(approvals.pending.isEmpty)
    }
}
