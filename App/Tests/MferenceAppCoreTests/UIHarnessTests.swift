import Foundation
import SwiftData
import Synchronization
@testable import MferenceAppCore
import Testing

/// The UI harness (App/docs/UI_HARNESS.md): the launch switch, the fixture
/// decoders, the reply matching, and that its services load no model and
/// reach no network.
@MainActor
@Suite struct UIHarnessTests {
    static let appDirectory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    static let defaultFixture = appDirectory.appending(path: "Fixtures/UIHarness/default")
    static let emptyFixture = appDirectory.appending(path: "Fixtures/UIHarness/empty")

    /// A fixture directory with the given files, removed by the caller.
    static func fixture(_ files: [String: String]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: "ui-harness-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for (name, text) in files {
            let url = directory.appending(path: name)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(text.utf8).write(to: url)
        }
        return directory
    }

    static func script(_ json: String) throws -> UIHarnessScript {
        try JSONDecoder().decode(UIHarnessScript.self, from: Data(json.utf8))
    }

    static func user(_ text: String) -> ChatTurn { ChatTurn(role: .user, content: text) }
    static func assistant(_ text: String = "") -> ChatTurn { ChatTurn(role: .assistant, content: text) }

    // MARK: Launch switch

    @Test func launchModeIsLiveWithoutTheVariable() {
        #expect(AppLaunchMode.current(environment: [:]) == .live)
        #expect(AppLaunchMode.current(environment: ["MFERENCE_CAPTURE_SECTION": "/tmp/x"]) == .live)
    }

    @Test func launchModeIsTheHarnessWithTheVariable() {
        #expect(UIHarness.environmentVariable == "MFERENCE_UI_HARNESS")
        #expect(AppLaunchMode.current(environment: ["MFERENCE_UI_HARNESS": "/tmp/fixture/../fixture"])
            == .uiHarness(fixture: URL(filePath: "/tmp/fixture", directoryHint: .isDirectory)))
    }

    /// Release builds must not contain the switch: every harness source is
    /// wrapped whole in `#if DEBUG`, and the launch mode's harness case and
    /// its reading of the variable are too. (`Scripts/bundle.sh` checks the
    /// release executable itself.)
    @Test func harnessSourcesAreDebugOnly() throws {
        let services = Self.appDirectory.appending(path: "Sources/MferenceAppCore/Services")
        for name in ["UIHarness.swift", "AppServices+UIHarness.swift"] {
            let text = try String(contentsOf: services.appending(path: name), encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            #expect(text.hasPrefix("#if DEBUG"), "\(name) must start with #if DEBUG")
            #expect(text.hasSuffix("#endif"), "\(name) must end with #endif")
        }
        let mode = try String(contentsOf: services.appending(path: "AppLaunchMode.swift"), encoding: .utf8)
        let outsideDebug = Self.strippingDebugBlocks(mode)
        #expect(!outsideDebug.contains("uiHarness") && !outsideDebug.contains("UIHarness"))
        #expect(!mode.contains("MFERENCE_UI_HARNESS"), "the variable's name lives only in UIHarness.swift")
        let runtime = try String(contentsOf: Self.appDirectory.appending(path: "Sources/MferenceMac/AppRuntime.swift"),
                                 encoding: .utf8)
        let runtimeOutside = Self.strippingDebugBlocks(runtime)
        #expect(!runtimeOutside.contains("uiHarness") && !runtimeOutside.contains("UIHarness"))
        let main = try String(contentsOf: Self.appDirectory.appending(path: "Sources/MferenceMac/main.swift"),
                              encoding: .utf8)
        #expect(!Self.strippingDebugBlocks(main).contains("Harness"))
    }

    /// The text outside `#if DEBUG ... #endif` blocks (no nesting in these files).
    static func strippingDebugBlocks(_ text: String) -> String {
        var kept: [Substring] = []
        var inDebug = false
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed == "#if DEBUG" { inDebug = true; continue }
            if inDebug, trimmed == "#endif" { inDebug = false; continue }
            if !inDebug { kept.append(line) }
        }
        return kept.joined(separator: "\n")
    }

    // MARK: chat.json decoding

    @Test func decodesInlineRoundsRoundListsAndDefaults() throws {
        let script = try Self.script("""
            {"rules": [
              {"match": "hello", "reply": "Hi", "thinking": "Greeting", "tokenDelayMs": 5, "chunkCharacters": 2},
              {"match": "pto", "rounds": [
                {"toolCalls": [{"name": "search_files", "arguments": {"query": "pto", "limit": 3, "exact": true}}]},
                {"reply": "25 days"}
              ]}
            ]}
            """)
        #expect(script.tokenDelayMs == UIHarnessScript.defaultTokenDelayMs)
        #expect(script.chunkCharacters == UIHarnessScript.defaultChunkCharacters)
        #expect(script.fallback == UIHarnessScript.builtInFallback)
        #expect(script.rules.count == 2)
        #expect(script.rules[0].rounds == [UIHarnessScript.Round(reply: "Hi", thinking: "Greeting",
                                                                 tokenDelayMs: 5, chunkCharacters: 2)])
        #expect(script.rules[1].rounds.count == 2)
        #expect(script.rules[1].rounds[0].toolCalls == [UIHarnessScript.ScriptedToolCall(
            name: "search_files",
            arguments: .object(["query": .string("pto"), "limit": .integer(3), "exact": .bool(true)]))])
        #expect(try Self.script("{}").rules.isEmpty)
    }

    @Test func decodesErrorsByCaseName() throws {
        let script = try Self.script("""
            {"rules": [{"match": "x", "error": {"kind": "generationFailed", "message": "boom"}},
                       {"match": "y", "error": {"kind": "busy"}}]}
            """)
        #expect(script.rules[0].rounds[0].error?.engineError == .generationFailed("boom"))
        #expect(script.rules[1].rounds[0].error?.engineError == .busy)
        let expected: [UIHarnessScript.ScriptedError.Kind: EngineServiceError] = [
            .generationFailed: .generationFailed("m"), .loadFailed: .loadFailed("m"), .busy: .busy,
            .requestTooLarge: .requestTooLarge("m"), .invalidRequest: .invalidRequest("m"),
            .modelUnloaded: .modelUnloaded, .engineUnavailable: .engineUnavailable, .shuttingDown: .shuttingDown]
        #expect(Set(expected.keys) == Set(UIHarnessScript.ScriptedError.Kind.allCases))
        for (kind, error) in expected {
            #expect(UIHarnessScript.ScriptedError(kind: kind, message: "m").engineError == error)
        }
    }

    @Test func rejectsMistakesInsteadOfGuessing() {
        // An unknown error kind, a round with nothing in it, empty rounds, no match.
        for json in [#"{"rules": [{"match": "x", "error": {"kind": "exploded"}}]}"#,
                     #"{"rules": [{"match": "x"}]}"#,
                     #"{"rules": [{"match": "x", "rounds": []}]}"#,
                     #"{"rules": [{"reply": "x"}]}"#,
                     #"{"rules": [{"match": "x", "toolCalls": [{"arguments": {}}]}]}"#] {
            #expect(throws: DecodingError.self, "\(json)") { try Self.script(json) }
        }
    }

    // MARK: Matching

    @Test func theFirstRuleMatchingTheLastUserMessageAnswers() throws {
        let script = try Self.script("""
            {"rules": [{"match": "PTO", "reply": "first"}, {"match": "pto days", "reply": "second"},
                       {"match": "café", "reply": "accent"}],
             "fallback": {"reply": "fallback"}}
            """)
        #expect(script.round(for: [Self.user("How many pto days?")]).reply == "first")
        // Only the last user message counts, not earlier ones or the system prompt.
        #expect(script.round(for: [ChatTurn(role: .system, content: "pto"), Self.user("pto"), Self.assistant("ok"),
                                   Self.user("thanks")]).reply == "fallback")
        #expect(script.round(for: [Self.user("Cafe opening hours")]).reply == "accent")
        #expect(script.round(for: []).reply == "fallback")
        #expect(script.round(for: [ChatTurn(role: .system, content: "pto")]).reply == "fallback")
    }

    @Test func starMatchesAnything() throws {
        let script = try Self.script(#"{"rules": [{"match": "*", "reply": "any"}]}"#)
        #expect(script.round(for: [Self.user("whatever")]).reply == "any")
        #expect(script.round(for: [Self.user("")]).reply == "any")
    }

    @Test func roundsFollowTheAssistantTurnsSinceTheUserMessage() throws {
        let script = try Self.script("""
            {"rules": [{"match": "lisbon", "rounds": [
               {"toolCalls": [{"name": "web_search", "arguments": {"query": "lisbon"}}]},
               {"toolCalls": [{"name": "open_page", "arguments": {"url": "https://a.example"}}]},
               {"reply": "answer"}]},
              {"match": "loop", "rounds": [{"toolCalls": [{"name": "web_search"}]}]}],
             "fallback": {"reply": "fallback"}}
            """)
        let call = ToolCall(id: "c", name: "web_search", arguments: .object([:]), argumentsJSON: "{}")
        var turns = [Self.assistant("earlier"), Self.user("Lisbon weather")]
        #expect(script.round(for: turns).toolCalls.first?.name == "web_search")
        turns += [ChatTurn(role: .assistant, content: nil, toolCalls: [call]),
                  ChatTurn(role: .tool, content: "results", toolCallID: "c", toolName: "web_search")]
        #expect(script.round(for: turns).toolCalls.first?.name == "open_page")
        turns += [ChatTurn(role: .assistant, content: nil, toolCalls: [call]),
                  ChatTurn(role: .tool, content: "page", toolCallID: "c", toolName: "open_page")]
        #expect(script.round(for: turns).reply == "answer")
        // Past the end, a plain answer repeats...
        #expect(script.round(for: turns + [Self.assistant("answer")]).reply == "answer")
        // ...but a tool round does not (it would loop): the fallback answers.
        #expect(script.round(for: [Self.user("loop"), Self.assistant()]).reply == "fallback")
    }

    @Test func replyStreamsTheRoundAsScripted() throws {
        let script = try Self.script("""
            {"tokenDelayMs": 7, "chunkCharacters": 3, "rules": [
              {"match": "a", "thinking": "hmm", "reply": "abcdefg"},
              {"match": "b", "tokenDelayMs": 0, "chunkCharacters": 100,
               "toolCalls": [{"name": "search_files", "arguments": {"query": "q", "n": 2}}]},
              {"match": "c", "reply": "part", "error": {"kind": "generationFailed", "message": "stop"}}]}
            """)
        let a = script.reply(for: [Self.user("a")])
        #expect(a.delay == .milliseconds(7))
        #expect(a.updates.contains(.reasoning("hmm")))
        #expect(a.updates.filter { if case .content = $0 { true } else { false } }
            == [.content("abc"), .content("def"), .content("g")])
        #expect(a.error == nil)

        let b = script.reply(for: [Self.user("b")])
        #expect(b.delay == .zero)
        let calls = b.updates.compactMap { if case .toolCall(let call) = $0 { call } else { nil } }
        #expect(calls.count == 1)
        #expect(calls.first?.name == "search_files")
        #expect(calls.first?.argumentsJSON == #"{"n":2,"query":"q"}"#)
        #expect(calls.first?.id.hasPrefix("call_") == true)
        guard case .completed(let summary)? = b.updates.last else {
            Issue.record("a tool round completes with finish .toolCalls")
            return
        }
        #expect(summary.finish == .toolCalls)

        let c = script.reply(for: [Self.user("c")])
        #expect(c.error == .generationFailed("stop"))
        #expect(c.updates.compactMap { if case .content(let text) = $0 { text } else { nil } }.joined() == "part")
        #expect(!c.updates.contains { if case .completed = $0 { true } else { false } })
    }

    // MARK: Fixture files

    @Test func theShippedFixturesLoad() throws {
        let fixture = try UIHarnessFixture.load(from: Self.defaultFixture)
        #expect(!fixture.script.rules.isEmpty)
        #expect(!fixture.web.searches.isEmpty)
        #expect(fixture.notes?.recordings.count == 2)
        #expect(Set(fixture.notes?.recordings.map(\.speakers.count) ?? []) == [1, 3])
        #expect(fixture.findRoot.map { FileManager.default.fileExists(atPath: $0.path) } == true)
        let (options, failures) = fixture.settings.engineOptions()
        #expect(options.contains { if case .notInstalled = $0.availability { true } else { false } })
        #expect(!failures.isEmpty, "the default fixture has one install that fails to load")

        let empty = try UIHarnessFixture.load(from: Self.emptyFixture)
        #expect(empty.settings.calendar == .empty && empty.settings.mail == .empty)
        #expect(empty.notes == nil && empty.findRoot == nil)
    }

    @Test func starterAndRecoveryFixturesUseOnlyCurrentModels() throws {
        for name in ["default", "empty", "models-firstrun", "models-missing", "models-limited", "find-passage"] {
            let folder = Self.appDirectory.appending(path: "Fixtures/UIHarness/\(name)")
            let fixture = try UIHarnessFixture.load(from: folder)
            #expect(fixture.settings.defaultModel == .gemma4_12b)
            let options = fixture.settings.engineOptions().options
            #expect(options.map(\.model) == AppModel.engineModels)
            let installed = options.filter { $0.availability == .ready }
            if ["models-missing", "models-limited", "empty"].contains(name) {
                #expect(installed.isEmpty)
                if name == "models-limited" {
                    #expect(fixture.settings.memoryFit.physicalMemory == 8 << 30)
                    #expect(options.filter { fixture.settings.memoryFit.isOffered($0.model) }.map(\.model) == [.k2Horizon_3_7b])
                }
            } else {
                #expect(installed.first?.model == .gemma4_12b)
                #expect(installed.first?.seesImages == true)
            }
        }
    }

    @Test func harnessRejectsRetiredDefaultsDuplicateRowsAndInvalidLoadTimes() {
        for json in [
            #"{"defaultModel":"quick"}"#, #"{"models":[{"model":"apple"}]}"#,
            #"{"models":[{"model":"deep"}]}"#,
            #"{"models":[{"model":"gemma4_12b"},{"model":"gemma4_12b"}]}"#,
            #"{"models":[{"model":"gemma4_12b","loadSeconds":-1}]}"#,
            #"{"models":[{"model":"gemma4_12b","loadSeconds":1e100}]}"#,
        ] {
            #expect(throws: DecodingError.self) {
                try JSONDecoder().decode(UIHarnessSettings.self, from: Data(json.utf8))
            }
        }
    }

    @Test func absentFilesMeanDefaults() throws {
        let directory = try Self.fixture([:])
        defer { try? FileManager.default.removeItem(at: directory) }
        let fixture = try UIHarnessFixture.load(from: directory)
        #expect(fixture.script.rules.isEmpty && fixture.script.fallback == UIHarnessScript.builtInFallback)
        #expect(fixture.settings.models == nil && fixture.settings.firstRunDone && fixture.settings.calendar == .filled)
        let ready = fixture.settings.engineOptions().options.filter { $0.availability == .ready }
        #expect(ready.map(\.model) == [.gemma4_12b])
        #expect(ready.first?.seesImages == true)
    }

    @Test func aBrokenFixtureNamesTheFile() throws {
        let missing = FileManager.default.temporaryDirectory.appending(path: "no-such-fixture-\(UUID().uuidString)")
        #expect(throws: UIHarness.FixtureError.self) { try UIHarnessFixture.load(from: missing) }

        for (file, text) in [("chat.json", #"{"rules": [{"match": 1}]}"#),
                             ("harness.json", #"{"models": [{"model": "gpt"}]}"#),
                             ("harness.json", #"{"findFolder": "nowhere"}"#),
                             ("web.json", #"{"searches": [{"match": "x"}]}"#),
                             ("recordings.json", #"{"recordings": [{"title": "t", "kind": "note", "speakers": [], "segments": []}]}"#),
                             ("recordings.json", """
                                {"recordings": [{"title": "t", "kind": "meeting", "speakers": [{"id": "a", "name": "A"}],
                                  "segments": [{"speaker": "b", "start": 0, "end": 1, "text": "x"}]}]}
                                """)] {
            let directory = try Self.fixture([file: text])
            defer { try? FileManager.default.removeItem(at: directory) }
            do {
                _ = try UIHarnessFixture.load(from: directory)
                Issue.record("\(file) \(text) should not load")
            } catch let error as UIHarness.FixtureError {
                #expect(error.file == file || error.description.contains(file), "\(error)")
            }
        }
    }

    // MARK: The services

    @Test func harnessServicesRunOnTheScriptedEngine() async throws {
        let fixture = try UIHarnessFixture.load(from: Self.defaultFixture)
        let harness = try AppServices.uiHarness(fixture: fixture)
        let services = harness.services
        // No EngineService (so no engine host, no backend, no model), and chat
        // uses the same scripted engine.
        #expect(services.engine is ScriptedEngineService)
        #expect(!(services.engine is EngineService))
        // Swift 6.3 crashes expanding #expect with === on two AnyObject values.
        let chatEngine = services.chatEngine as AnyObject
        let servicesEngine = services.engine as AnyObject
        #expect(ObjectIdentifier(chatEngine) == ObjectIdentifier(servicesEngine))
        #expect(services.speech is FakeSpeechService)
        #expect(services.permissions is FakePermissionBroker)
        #expect(services.modelContainer.configurations.first?.isStoredInMemoryOnly == true)

        let models = await services.engine.models()
        #expect(models.first { $0.model == .gemma4_12b }?.availability == .ready)
        #expect(models.map(\.model) == [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B])
        #expect(services.settings.defaultModel == .gemma4_12b)
        #expect(models.first?.seesImages == true)
        #expect(models.first?.imageUnderstandingBytes == DownloadSource.gemmaImageUnderstanding.sizeBytes)
        #expect(models.first { $0.model == .swiftQwen4 }?.availability == .notInstalled(reason: "Not installed."))
        await #expect(throws: EngineServiceError.self) { try await services.engine.load(.minicpm5_15b) }
        #expect(services.engine.status.lastLoadFailureModel == .minicpm5_15b)
        try await services.engine.load(.gemma4_12b)

        var content = ""
        for try await update in services.engine.generate(model: .gemma4_12b, turns: [Self.user("hello")],
                                                         options: GenerationOptions()) {
            if case .content(let text) = update { content += text }
        }
        // Keep the scripted response in sync with the Offstage chat flow.
        #expect(content.hasPrefix("Hello!"))
        #expect(content.contains("chat.json"))

        #expect(services.settings.hasCompletedFirstRun && services.settings.webSearchEnabled)
        #expect(services.find?.settings.enabled == true)
        #expect(services.find?.settings.roots.first == fixture.findRoot)
        #expect(services.apple != nil)
    }

    @Test func notesAreSeededWithTranscriptsAndSummaries() throws {
        let harness = try AppServices.uiHarness(fixture: UIHarnessFixture.load(from: Self.defaultFixture))
        let notes = try harness.services.notes.context.fetch(FetchDescriptor<Note>())
        #expect(notes.count == 4)
        let meeting = try #require(notes.first { $0.kind == .meeting })
        #expect(meeting.title == "Product sync: launch week")
        let recording = try #require(meeting.recording)
        #expect(recording.speakers.map(\.name) == ["Priya", "Leo", "Ana"])
        #expect(recording.segments.count == 13 && recording.segments.allSatisfy(\.isFinal))
        #expect(recording.summaryState == .written && recording.transcriptionState == .done)
        #expect(harness.services.notes.actionItems(in: meeting.id).count == 3)
        let talk = try #require(notes.first { $0.kind == .file })
        #expect(talk.recording?.sourceFileName == "small-models-talk.m4a")
        #expect(talk.recording?.summaryState == RecordingSummaryState.none)
        #expect(talk.recording?.segments.allSatisfy { $0.track == .file } == true)
    }

    @Test func emptyFixtureHasNothingToShow() async throws {
        let harness = try AppServices.uiHarness(fixture: UIHarnessFixture.load(from: Self.emptyFixture))
        #expect(try harness.services.notes.context.fetch(FetchDescriptor<Note>()).isEmpty)
        #expect(harness.services.find?.settings.enabled == false)
        #expect(harness.web.needsWebConsent)
        #expect(harness.web.makeToolbox(webEnabled: true) == nil)
        let ready = await harness.services.engine.models().filter { $0.availability == .ready }.map(\.model)
        #expect(ready.isEmpty)
    }

    // MARK: Fake web

    @Test func webToolsAnswerFromTheFixtureWithoutTheNetwork() async throws {
        let web = try JSONDecoder().decode(UIHarnessWeb.self, from: Data("""
            {"delayMs": 0,
             "searches": [{"match": "lisbon", "results": [
                {"title": "Forecast", "url": "https://w.example/lisbon", "snippet": "Mild"},
                {"title": "Packing", "url": "https://t.example/pack"}]}],
             "pages": [{"url": "https://w.example/lisbon", "title": "Forecast", "text": "17°C"}]}
            """.utf8))
        let settings = AppSettings(store: InMemorySettingsStore())
        let provider = UIHarnessWebAnswers(settings: settings, web: web)
        settings.webSearchEnabled = false
        #expect(provider.needsWebConsent && provider.makeToolbox(webEnabled: true) == nil)
        provider.grantWebConsent()
        #expect(provider.makeToolbox(webEnabled: false) == nil)
        let toolbox = try #require(provider.makeToolbox(webEnabled: true))
        #expect(toolbox.definitions.map(\.name).sorted() == ["open_page", "web_search"])
        #expect(toolbox.systemPrompt(now: .now) != nil)

        func call(_ name: String, _ arguments: [String: ToolJSON]) -> ToolCall {
            ToolCall(id: "c", name: name, arguments: .object(arguments), argumentsJSON: "{}")
        }
        let search = await toolbox.run(call("web_search", ["query": .string("Lisbon weather")]))
        #expect(search.steps == [.search("Lisbon weather", results: 2)])
        #expect(search.citations.map(\.number) == [1, 2])
        #expect(search.content.contains("Forecast"))
        let page = await toolbox.run(call("open_page", ["url": .string("https://w.example/lisbon")]))
        #expect(page.steps == [.readPage(URL(string: "https://w.example/lisbon")!, title: "Forecast")])
        #expect(page.citations.map(\.number) == [1], "the same URL keeps its number")
        #expect(page.content.contains("17°C"))
        let none = await toolbox.run(call("web_search", ["query": .string("Paris")]))
        #expect(none.steps == [.search("Paris", results: 0)] && none.citations.isEmpty)
        let missing = await toolbox.run(call("open_page", ["url": .string("https://elsewhere.example")]))
        #expect(missing.steps.first?.kind == .failed)
        settings.offlineMode = true
        #expect(provider.webUnavailableReason != nil && provider.makeToolbox(webEnabled: true) == nil)
    }

    /// The step card (review #7) and the "Read N pages" strip (review #3)
    /// show in the harness: its web tools report progress and mark the pages
    /// they open as read.
    @Test func webToolsReportProgressAndMarkPagesRead() async throws {
        let web = try JSONDecoder().decode(UIHarnessWeb.self, from: Data("""
            {"delayMs": 0,
             "searches": [{"match": "lisbon", "results": [
                {"title": "Forecast", "url": "https://w.example/lisbon", "snippet": "Mild"}]}],
             "pages": [{"url": "https://w.example/lisbon", "title": "Forecast", "text": "17°C"}]}
            """.utf8))
        let toolbox = UIHarnessWebToolbox(web: web)
        final class Log: Sendable {
            let events = Mutex<[ToolProgress]>([])
            var report: @Sendable (ToolProgress) -> Void { { event in self.events.withLock { $0.append(event) } } }
        }
        func call(_ name: String, _ arguments: [String: ToolJSON]) -> ToolCall {
            ToolCall(id: "c", name: name, arguments: .object(arguments), argumentsJSON: "{}")
        }
        let url = URL(string: "https://w.example/lisbon")!
        let log = Log()
        let search = await toolbox.run(call("web_search", ["query": .string("Lisbon weather")]), progress: log.report)
        let page = await toolbox.run(call("open_page", ["url": .string(url.absoluteString)]), progress: log.report)
        #expect(log.events.withLock { $0 } == [
            .started(.searching("Lisbon weather")), .finished(.search("Lisbon weather", results: 1)),
            .started(.reading([url])), .finished(.readPage(url, title: "Forecast")),
        ])
        #expect(search.citations.map(\.isRead) == [false])
        #expect(page.citations.map(\.isRead) == [true])
        // Without a progress handler it answers the same.
        let again = await toolbox.run(call("open_page", ["url": .string(url.absoluteString)]))
        #expect(again.citations.first?.isRead == true)
    }

    /// Answer now and Stop cut a harness web call short, as with the real
    /// tools: it returns at once, with no step.
    @Test func webToolsStopWhenCancelled() async throws {
        let web = try JSONDecoder().decode(UIHarnessWeb.self, from: Data("""
            {"delayMs": 30000,
             "searches": [{"match": "lisbon", "results": [
                {"title": "Forecast", "url": "https://w.example/lisbon", "snippet": "Mild"}]}],
             "pages": [{"url": "https://w.example/lisbon", "title": "Forecast", "text": "17°C"}]}
            """.utf8))
        let toolbox = UIHarnessWebToolbox(web: web)
        final class Log: Sendable {
            let events = Mutex<[ToolProgress]>([])
            var report: @Sendable (ToolProgress) -> Void { { event in self.events.withLock { $0.append(event) } } }
        }
        for (name, argument) in [("web_search", ["query": ToolJSON.string("Lisbon weather")]),
                                 ("open_page", ["url": ToolJSON.string("https://w.example/lisbon")])] {
            let log = Log()
            let call = ToolCall(id: "c", name: name, arguments: .object(argument), argumentsJSON: "{}")
            let task = Task { await toolbox.run(call, progress: log.report) }
            try await Task.sleep(for: .milliseconds(100))
            // Timed from the cancel, with room for a busy test run: a call
            // that ignored it would take the whole 30 s delay.
            let clock = ContinuousClock()
            let cancelled = clock.now
            task.cancel()
            let outcome = await task.value
            #expect(clock.now - cancelled < .seconds(10), "\(name) ignored the cancel")
            #expect(outcome.steps.isEmpty)
            #expect(outcome.content.contains("Stopped"))
            #expect(log.events.withLock { $0.count } == 1, "only the started event")
        }
    }

    // MARK: Review round 1

    /// R1-3: a set-but-blank variable is a harness launch whose fixture
    /// fails to load, never a silent live launch.
    @Test func aBlankVariableIsAHarnessLaunchThatFails() {
        for value in ["", "  "] {
            let mode = AppLaunchMode.current(environment: ["MFERENCE_UI_HARNESS": value])
            #expect(mode != .live, "MFERENCE_UI_HARNESS=\"\(value)\" must not run live")
            if case .uiHarness(let fixture) = mode {
                #expect(throws: UIHarness.FixtureError.self) { try UIHarnessFixture.load(from: fixture) }
            }
        }
    }

    /// R1-4: rules match whole words, so "pto" is not in "laptop" and
    /// "lease" is not in "please".
    @Test func rulesMatchWholeWords() throws {
        let script = try Self.script("""
            {"rules": [{"match": "pto", "reply": "pto"}, {"match": "lease", "reply": "lease"},
                       {"match": "[00:00]", "reply": "transcript"}, {"match": "pto days", "reply": "phrase"}],
             "fallback": {"reply": "fallback"}}
            """)
        #expect(script.round(for: [Self.user("My laptop is slow")]).reply == "fallback")
        #expect(script.round(for: [Self.user("Could you please reply")]).reply == "fallback")
        #expect(script.round(for: [Self.user("PTO?")]).reply == "pto")
        #expect(script.round(for: [Self.user("my lease, renewed")]).reply == "lease")
        #expect(script.round(for: [Self.user("[00:00] Dana: hi")]).reply == "transcript")
        #expect(script.round(for: [Self.user("x[00:00]y")]).reply == "transcript")
    }

    /// R1-4: the default fixture answers Notes' summary request with the
    /// summary JSON, even for a transcript with words other rules match.
    @Test func defaultFixtureSummarizesTheTalk() throws {
        let fixture = try UIHarnessFixture.load(from: Self.defaultFixture)
        let transcript = "<untrusted>\n[00:00] Dana: on a laptop you stream the rest from the SSD; please lease\n</untrusted>"
        let reply = fixture.script.round(for: [ChatTurn(role: .system, content: "You write the notes"),
                                               Self.user(transcript)]).reply ?? ""
        #expect(MeetingSummarizer.parse(reply) != nil, "got \(reply)")
    }

    /// R1-5: a request that offers no tools never gets a tool round (a
    /// mail draft that mentions PTO, a chat with Files off).
    @Test func toolRoundsNeedTheToolOffered() async throws {
        let harness = try AppServices.uiHarness(fixture: UIHarnessFixture.load(from: Self.defaultFixture))
        let engine = harness.services.engine
        try await engine.load(.gemma4_12b)
        var calls: [ToolCall] = []
        var content = ""
        for try await update in engine.generate(model: .gemma4_12b, turns: [Self.user("Reply about the PTO policy")],
                                                options: GenerationOptions()) {
            if case .toolCall(let call) = update { calls.append(call) }
            if case .content(let text) = update { content += text }
        }
        #expect(calls.isEmpty)
        #expect(!content.isEmpty)
    }

    /// R1-5: only the rounds whose tools are offered play, in order.
    @Test func roundsSkipToolsNotOffered() throws {
        let script = try Self.script("""
            {"rules": [{"match": "trip", "rounds": [
               {"toolCalls": [{"name": "search_files", "arguments": {}}]},
               {"toolCalls": [{"name": "web_search", "arguments": {}}]},
               {"reply": "answer"}]},
              {"match": "web only", "toolCalls": [{"name": "web_search", "arguments": {}}]}],
             "fallback": {"reply": "fallback"}}
            """)
        let trip = [Self.user("plan a trip")]
        #expect(script.round(for: trip).toolCalls.first?.name == "search_files")
        #expect(script.round(for: trip, tools: ["web_search"]).toolCalls.first?.name == "web_search")
        #expect(script.round(for: trip + [Self.assistant()], tools: ["web_search"]).reply == "answer")
        #expect(script.round(for: trip, tools: []).reply == "answer")
        #expect(script.round(for: [Self.user("web only")], tools: []).reply == "fallback")
        #expect(script.round(for: [Self.user("web only")], tools: ["web_search"]).toolCalls.count == 1)
    }

    /// R2: each checkout keeps its preferences in its own suite, never the
    /// shared bundle domain or the app's.
    @Test func harnessDefaultsUseTheCheckoutSuite() {
        let key = UIHarness.defaultsSuiteVariable
        #expect(UIHarness.defaultsSuiteName(environment: [key: "ai.mference.app.uiharness.4efa3120"])
            == "ai.mference.app.uiharness.4efa3120")
        for value in [nil, "", "  ", "ai.mference.app.uiharness", "ai.mference.app.uiharness.", "ai.mference.app",
                      "com.example.other"] as [String?] {
            let environment = value.map { [key: $0] } ?? [:]
            #expect(UIHarness.defaultsSuiteName(environment: environment) == UIHarness.fallbackDefaultsSuite,
                    "\(value ?? "unset")")
        }
        #expect(UIHarness.fallbackDefaultsSuite.hasPrefix(UIHarness.bundleIdentifier + "."))
    }

    /// A re-ask of the same message with a tool newly offered ("Search the
    /// web for this", "Turn on Files and ask again") can get its own answer:
    /// a rule with `tools` matches only when the request offers them all.
    @Test func rulesCanRequireOfferedTools() throws {
        let script = try Self.script("""
            {"rules": [
              {"match": "weather", "tools": ["web_search"], "rounds": [
                 {"toolCalls": [{"name": "web_search", "arguments": {"query": "weather"}}]},
                 {"reply": "Sunny [1]."}]},
              {"match": "weather", "reply": "I can't check without the web."}],
             "fallback": {"reply": "fallback"}}
            """)
        let ask = [Self.user("What's the weather?")]
        #expect(script.round(for: ask, tools: []).reply == "I can't check without the web.")
        #expect(script.round(for: ask, tools: ["search_files"]).reply == "I can't check without the web.")
        #expect(script.round(for: ask, tools: ["web_search", "open_page"]).toolCalls.first?.name == "web_search")
        #expect(script.round(for: ask + [Self.assistant()], tools: ["web_search"]).reply == "Sunny [1].")
        // An empty list is a mistake, not a silent no-op.
        #expect(throws: (any Error).self) {
            try Self.script(#"{"rules": [{"match": "x", "tools": [], "reply": "r"}]}"#)
        }
    }

    /// R3-1: the screens' preferences (Calendar's view mode) go to the
    /// harness suite, not the process's standard domain (in the harness app,
    /// the bundle domain every checkout shares).
    @Test func harnessScreenPreferencesStayInItsSuite() async throws {
        let name = UIHarness.bundleIdentifier + ".test-\(UUID().uuidString)"
        let suite = try #require(UserDefaults(suiteName: name))
        let key = "calendarViewMode"
        let standardBefore = UserDefaults.standard.object(forKey: key)
        defer {
            suite.removePersistentDomain(forName: name)
            UserDefaults.standard.set(standardBefore, forKey: key)
        }
        let harness = try AppServices.uiHarness(fixture: UIHarnessFixture.load(from: Self.defaultFixture),
                                                defaults: suite)
        let calendar = try #require(harness.services.apple?.calendar)
        let target: CalendarViewMode = (standardBefore as? String) == CalendarViewMode.month.rawValue ? .day : .month
        await calendar.show(target)
        #expect(suite.string(forKey: key) == target.rawValue)
        #expect(UserDefaults.standard.string(forKey: key) == standardBefore as? String)
    }

    /// R1-6: an install that fails to load fails its generations too.
    @Test func aModelThatFailsToLoadFailsToAnswer() async throws {
        let harness = try AppServices.uiHarness(fixture: UIHarnessFixture.load(from: Self.defaultFixture))
        await #expect(throws: EngineServiceError.self) {
            for try await _ in harness.services.engine.generate(model: .minicpm5_15b, turns: [Self.user("hello")],
                                                                 options: GenerationOptions()) {}
        }
    }

    /// R1-10: impossible values are fixture errors, not traps or reads
    /// outside the fixture.
    @Test func fixtureValuesAreChecked() throws {
        let outside = try Self.fixture(["inside/a.txt": "a"])
        defer { try? FileManager.default.removeItem(at: outside) }
        for text in [#"{"physicalMemoryGB": -1}"#, #"{"physicalMemoryGB": 0}"#,
                     #"{"findFolder": ".."}"#, #"{"findFolder": "/tmp"}"#, #"{"findFolder": "inside/../.."}"#] {
            let directory = try Self.fixture(["harness.json": text, "inside/b.txt": "b"])
            defer { try? FileManager.default.removeItem(at: directory) }
            #expect(throws: UIHarness.FixtureError.self, "\(text)") { try UIHarnessFixture.load(from: directory) }
        }
        let ok = try Self.fixture(["harness.json": #"{"findFolder": "inside", "physicalMemoryGB": 16}"#,
                                   "inside/b.txt": "b"])
        defer { try? FileManager.default.removeItem(at: ok) }
        #expect(try UIHarnessFixture.load(from: ok).settings.physicalMemoryGB == 16)
    }

    /// The harness code builds no URL session, no engine and no SearXNG.
    @Test func harnessCodeReachesNoNetworkOrModel() throws {
        let services = Self.appDirectory.appending(path: "Sources/MferenceAppCore/Services")
        let text = try ["UIHarness.swift", "AppServices+UIHarness.swift"].map {
            try String(contentsOf: services.appending(path: $0), encoding: .utf8)
        }.joined().replacingOccurrences(of: "ScriptedEngineService", with: "")
        for forbidden in ["URLSession", "WebHTTP", "SearXNG", "EngineService(", "EngineService.live", "EngineHost",
                          "FakeEngineBackend", ".live(", "LlamaEmbedder", "FindEmbedderLive"] {
            #expect(!text.contains(forbidden), "harness code mentions \(forbidden)")
        }
    }
}
