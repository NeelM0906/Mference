import Foundation
@testable import MferenceAppCore
import Testing

/// The mode × effect table of canvas board 3, with per-tool settings and
/// "allow for this chat" on top.
@Suite struct ToolPermissionTests {
    typealias Rule = ToolPermissionPolicy.ModeRule

    static func decide(_ effect: ToolEffect, mode: ToolPermissionMode, setting: ToolSetting?, webEnabled: Bool,
                       grantedForChat: Bool = false, leavesMac: Bool = false, mayBeAllowed: Bool = true) -> ToolDecision {
        let definition = ToolDefinition(name: "tool", description: "", parameters: .object([:]))
        return ToolPermissionPolicy.decide(
            spec: ToolSpec(definition: definition, effect: effect, title: "Tool", leavesMac: leavesMac,
                           mayBeAllowed: mayBeAllowed),
            mode: mode, setting: setting, webEnabled: webEnabled, grantedForChat: grantedForChat)
    }

    @Test(arguments: [
        (ToolEffect.reads, ToolPermissionMode.readOnly, Rule.runs),
        (.reads, .askFirst, .runs),
        (.reads, .allowChanges, .runs),
        (.leavesMac, .readOnly, .runs),
        (.leavesMac, .askFirst, .runs),
        (.leavesMac, .allowChanges, .runs),
        (.changes, .readOnly, .never),
        (.changes, .askFirst, .asks),
        (.changes, .allowChanges, .runs),
        (.sends, .readOnly, .never),
        (.sends, .askFirst, .asks),
        (.sends, .allowChanges, .asks),
        (.deletes, .readOnly, .never),
        (.deletes, .askFirst, .asks),
        (.deletes, .allowChanges, .asks),
        (.buys, .readOnly, .never),
        (.buys, .askFirst, .asks),
        (.buys, .allowChanges, .asks),
    ])
    func modeTable(effect: ToolEffect, mode: ToolPermissionMode, rule: Rule) {
        #expect(ToolPermissionPolicy.rule(for: effect, in: mode) == rule)
        let decision = Self.decide(effect, mode: mode, setting: nil, webEnabled: true)
        switch rule {
        case .runs: #expect(decision == .run)
        case .asks: #expect(decision == .ask(mayAllowForChat: !effect.alwaysAsks))
        case .never: #expect(decision == .refuse(.readOnly))
        }
    }

    /// A look-up that acts on what it looks at: a Read only chat lists it, so
    /// the model can say why, and never runs it, whatever its setting.
    @Test(arguments: [nil, ToolSetting.ask, .allow])
    func aLookUpCanBeKeptOutOfReadOnly(setting: ToolSetting?) {
        let press = ToolSpec(definition: ToolDefinition(name: "press", description: "", parameters: .object([:])),
                             effect: .leavesMac, title: "Press", runsInReadOnly: false)
        func decide(_ mode: ToolPermissionMode) -> ToolDecision {
            ToolPermissionPolicy.decide(spec: press, mode: mode, setting: setting, webEnabled: true, grantedForChat: true)
        }
        #expect(decide(.readOnly) == .refuse(.readOnly))
        #expect(decide(.readOnly).isOffered)
        #expect(decide(.askFirst) == .run && decide(.allowChanges) == .run)
    }

    @Test(arguments: ToolPermissionMode.allCases)
    func leavingTheMacNeedsTheWebChip(mode: ToolPermissionMode) {
        let off = Self.decide(.leavesMac, mode: mode, setting: nil, webEnabled: false)
        #expect(off == .refuse(.webOff))
        #expect(!off.isOffered)
        #expect(Self.decide(.reads, mode: mode, setting: nil, webEnabled: false) == .run)
    }

    @Test(arguments: ToolEffect.allCases)
    func nothingThatLeavesTheMacIsOfferedWithWebOff(effect: ToolEffect) {
        for mode in ToolPermissionMode.allCases {
            #expect(Self.decide(effect, mode: mode, setting: .allow, webEnabled: false, grantedForChat: true,
                                leavesMac: true) == .refuse(.webOff))
        }
    }

    @Test func aToolThatCannotBeAllowedAsksUntilItsScopeIsGranted() {
        func decide(granted: Bool) -> ToolDecision {
            Self.decide(.leavesMac, mode: .allowChanges, setting: .allow, webEnabled: true, grantedForChat: granted,
                        mayBeAllowed: false)
        }
        #expect(decide(granted: false) == .ask(mayAllowForChat: true))
        #expect(decide(granted: true) == .run)
    }

    /// Also when the person chose nothing and the plugin gave no default.
    @Test(arguments: [ToolEffect.reads, .leavesMac, .changes])
    func aToolThatCannotBeAllowedAsksInEveryModeThatRunsIt(effect: ToolEffect) {
        for mode in ToolPermissionMode.allCases where ToolPermissionPolicy.rule(for: effect, in: mode) != .never {
            #expect(Self.decide(effect, mode: mode, setting: nil, webEnabled: true, mayBeAllowed: false)
                    == .ask(mayAllowForChat: true))
        }
    }

    @Test(arguments: ToolPermissionMode.allCases)
    func offIsNeverOffered(mode: ToolPermissionMode) {
        for effect in ToolEffect.allCases {
            let decision = Self.decide(effect, mode: mode, setting: .off, webEnabled: true)
            #expect(decision == .refuse(.turnedOff))
            #expect(!decision.isOffered)
        }
    }

    @Test func readOnlyRefusalsStayOfferedSoTheModelHearsWhy() {
        let decision = Self.decide(.changes, mode: .readOnly, setting: nil, webEnabled: true)
        #expect(decision.isOffered)
        #expect(ToolRefusal.readOnly.message(tool: "Add an event").contains("Read only"))
    }

    @Test func askSettingAsksEvenWhereTheModeRuns() {
        #expect(Self.decide(.reads, mode: .askFirst, setting: .ask, webEnabled: true)
                == .ask(mayAllowForChat: true))
        #expect(Self.decide(.changes, mode: .allowChanges, setting: .ask, webEnabled: true)
                == .ask(mayAllowForChat: true))
    }

    @Test func allowSettingRunsChangesButNeverWidensTheMode() {
        #expect(Self.decide(.changes, mode: .askFirst, setting: .allow, webEnabled: true)
                == .run)
        #expect(Self.decide(.changes, mode: .readOnly, setting: .allow, webEnabled: true)
                == .refuse(.readOnly))
        #expect(Self.decide(.sends, mode: .allowChanges, setting: .allow, webEnabled: true)
                == .ask(mayAllowForChat: false))
        #expect(Self.decide(.deletes, mode: .askFirst, setting: .allow, webEnabled: true)
                == .ask(mayAllowForChat: false))
    }

    @Test func chatGrantCoversChangesButNotSendsOrDeletes() {
        #expect(Self.decide(.changes, mode: .askFirst, setting: nil, webEnabled: true,
                                            grantedForChat: true) == .run)
        #expect(Self.decide(.reads, mode: .askFirst, setting: .ask, webEnabled: true,
                                            grantedForChat: true) == .run)
        #expect(Self.decide(.sends, mode: .allowChanges, setting: nil, webEnabled: true,
                                            grantedForChat: true) == .ask(mayAllowForChat: false))
        #expect(Self.decide(.changes, mode: .readOnly, setting: nil, webEnabled: true,
                                            grantedForChat: true) == .refuse(.readOnly))
    }

    @Test func modesHaveCopy() {
        #expect(ToolPermissionMode.default == .askFirst)
        #expect(ToolPermissionMode.allCases.map(\.title) == ["Read only", "Ask first", "Allow changes"])
        #expect(ToolPermissionMode.allowChanges.needsConfirmation)
        #expect(!ToolPermissionMode.askFirst.needsConfirmation)
        #expect(ToolEffect.allCases.map(\.label) == ["Reads", "Leaves the Mac", "Changes", "Sends", "Deletes",
                                                   "Buys"])
    }
}

@Suite struct ToolArgumentsTests {
    static let schema: ToolJSON = .object([
        "type": .string("object"),
        "properties": .object([
            "title": .object(["type": .string("string")]),
            "date": .object(["type": .string("string"), "format": .string("date")]),
            "start": .object(["type": .string("string"), "format": .string("date-time")]),
            "count": .object(["type": .string("integer")]),
            "kind": .object(["type": .string("string"), "enum": .array([.string("event"), .string("reminder")])]),
            "tags": .object(["type": .string("array"), "items": .object(["type": .string("string")])]),
        ]),
        "required": .array([.string("title"), .string("date")]),
    ])

    func problem(_ arguments: [String: ToolJSON]) -> String? {
        ToolArguments.problem(with: .object(arguments), schema: Self.schema)
    }

    @Test func validArgumentsPass() {
        #expect(problem(["title": .string("Dentist"), "date": .string("2026-12-10")]) == nil)
        #expect(problem(["title": .string("Dentist"), "date": .string("2026-12-10"), "count": .number(3),
                         "start": .string("2026-12-10T15:00"), "kind": .string("event"),
                         "tags": .array([.string("a")]), "extra": .bool(true)]) == nil)
        #expect(problem(["title": .string("x"), "date": .string("2026-12-10"),
                         "start": .string("2026-12-10T15:00:00Z")]) == nil)
    }

    @Test func missingRequiredIsNamed() {
        #expect(problem(["title": .string("Dentist")]) == "\"date\" is required.")
        #expect(problem(["title": .string("Dentist"), "date": .null]) == "\"date\" is required.")
        #expect(ToolArguments.problem(with: .null, schema: Self.schema) == "\"title\" is required.")
    }

    @Test func wrongTypesAndFormatsAreNamed() {
        #expect(problem(["title": .string("x"), "date": .string("10/12/2026")])
                == "\"date\" must be a date written YYYY-MM-DD.")
        #expect(problem(["title": .string("x"), "date": .string("2026-02-30")])
                == "\"date\" must be a date written YYYY-MM-DD.")
        #expect(problem(["title": .integer(4), "date": .string("2026-12-10")]) == "\"title\" must be a string.")
        #expect(problem(["title": .string("x"), "date": .string("2026-12-10"), "count": .number(2.5)])
                == "\"count\" must be a whole number.")
        #expect(problem(["title": .string("x"), "date": .string("2026-12-10"), "kind": .string("note")])
                == "\"kind\" must be one of: event, reminder.")
        #expect(problem(["title": .string("x"), "date": .string("2026-12-10"), "tags": .array([.integer(1)])])
                == "\"tags[0]\" must be a string.")
        #expect(problem(["title": .string("x"), "date": .string("2026-12-10"), "start": .string("tomorrow")])
                == "\"start\" must be a date and time written YYYY-MM-DDTHH:MM.")
        #expect(ToolArguments.problem(with: .string("x"), schema: Self.schema) == "The arguments must be an object.")
    }

    @Test func nonASCIIDigitsAreRejectedNotTrapped() {
        // Full-width and Arabic-Indic digits match Regex's \\d but not Int(_:).
        #expect(problem(["title": .string("x"), "date": .string("２０２６-１２-１０")])
                == "\"date\" must be a date written YYYY-MM-DD.")
        #expect(problem(["title": .string("x"), "date": .string("٢٠٢٦-١٢-١٠")])
                == "\"date\" must be a date written YYYY-MM-DD.")
        #expect(problem(["title": .string("x"), "date": .string("2026-12-10"), "start": .string("２０２６-１２-１０T15:00")])
                == "\"start\" must be a date and time written YYYY-MM-DDTHH:MM.")
    }

    @Test func dateTimesAreCheckedInFull() {
        func start(_ value: String) -> String? {
            problem(["title": .string("x"), "date": .string("2026-12-10"), "start": .string(value)])
        }
        for good in ["2026-12-09T15:00", "2026-12-09T15:00Z", "2026-12-09T15:00+01:00", "2026-12-09T15:00:30.5-0500"] {
            #expect(start(good) == nil, "\(good)")
        }
        for bad in ["2026-12-09T25:61", "2026-12-09T15:60", "2026-13-09T10:00", "2026-12-09 15:00"] {
            #expect(start(bad) == "\"start\" must be a date and time written YYYY-MM-DDTHH:MM.", "\(bad)")
        }
    }

    @Test func numericEnumsMatchByValue() {
        let schema: ToolJSON = .object(["type": .string("object"), "properties": .object([
            "count": .object(["type": .string("integer"), "enum": .array([.integer(1), .integer(2)])]),
        ])])
        #expect(ToolArguments.problem(with: .object(["count": .number(1)]), schema: schema) == nil)
        #expect(ToolArguments.problem(with: .object(["count": .integer(3)]), schema: schema)
                == "\"count\" must be one of: 1, 2.")
    }

    @Test func noSchemaAcceptsAnything() {
        #expect(ToolArguments.problem(with: .null, schema: .null) == nil)
        #expect(ToolArguments.problem(with: .string("x"), schema: .object([:])) == nil)
    }

    @Test func webAndFilesSchemasCheckTheirQuery() throws {
        let spec = try WebAnswersSpec.load()
        for definition in spec.tools + FilesToolbox.toolDefinitions {
            #expect(ToolArguments.problem(with: .object([:]), schema: definition.parameters) != nil,
                    "\(definition.name) has a required argument")
        }
        let search = try #require(spec.tools.first { $0.name == "web_search" })
        #expect(ToolArguments.problem(with: .object(["query": .string("weather")]), schema: search.parameters) == nil)
    }
}
