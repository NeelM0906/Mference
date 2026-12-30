import Foundation
@testable import MferenceAppCore
import Testing

/// The skills Mference brings (App/Resources/Skills), with the app's tools.
@MainActor
@Suite struct OwnSkillsTests {
    static let folder = SkillFolderTests.repository.appending(path: "App/Resources/Skills")

    /// A chat's tools with the person's mail, without a window or an account.
    static func library(with mail: Bool) async throws -> SkillLibrary {
        let nowhere = FileManager.default.temporaryDirectory.appending(path: "own-skills-" + UUID().uuidString)
        let library = try #require(SkillLibrary.offered(store: InMemorySettingsStore(), folder: nowhere, ownFolder: folder))
        library.knownTools = { mail ? MailToolsPlugin.allTools : [NoteChangePlugin.createNote] }
        await library.reload()
        return library
    }

    @Test func theyAreOnWhenTheAppHasTheirTools() async throws {
        let library = try await Self.library(with: true)
        #expect(library.skills.map(\.name) == ["leak-check", "unpay", "unsubscribe"])
        #expect(library.skills.allSatisfy { $0.isBuiltIn && $0.state == .on && $0.notes.isEmpty })
        let tools = library.skills.map { $0.document?.allowedTools ?? [] }
        #expect(tools == [["check_leaks"], ["list_recurring_charges"], ["list_newsletters", "unsubscribe"]])
        #expect(try await Self.library(with: false).skills.isEmpty)
    }

    /// What the card promises: the tools of each can do no more.
    @Test func whatTheyNeverDoIsTrueOfTheirTools() async throws {
        let library = try await Self.library(with: true)
        func specs(_ name: String) throws -> [ToolSpec] {
            let names = try #require(library.skill(named: name)?.document?.allowedTools)
            return MailToolsPlugin.allTools.filter { names.contains($0.name) }
        }
        #expect(try specs("unpay").map(\.effect) == [.reads])
        #expect(try specs("leak-check").map(\.effect) == [.leavesMac])
        // The one that sends asks each time, whatever the chat allows.
        let sends = try #require(try specs("unsubscribe").first { $0.effect != .reads })
        #expect(sends.effect == .sends && !sends.choices.contains(.allow))
    }

    /// Picked with "/", each brings its own tools into the first request, reads
    /// the mail it was given, and offers no other.
    @Test func aPickedSkillReachesTheMail() async throws {
        let receipts = [0.0, 30, 61].enumerated().map { index, ago in
            MailToolsTests.message(Int64(index + 1), "Skyline Music", "billing@skyline.example", "Your receipt", daysAgo: ago)
        }
        let mail = InMemoryMailSource(messages: receipts, bodies: Dictionary(uniqueKeysWithValues: receipts.map {
            ($0.messageID, MailChargesTests.body($0, "Monthly plan\nTotal US$9.99")) }))
        let library = try await Self.library(with: true)
        library.use("unpay", in: nil)
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [toolCall("list_recurring_charges")]), .init(content: "One subscription."),
        ])
        let settings = ToolSettings(store: InMemorySettingsStore())
        settings.setSetting(.allow, for: "list_recurring_charges")
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 toolSettings: settings,
                                 plugins: [MailToolsPlugin(source: mail, permissions: RecordingPermissionBroker(), errands: true,
                                                           now: { MailToolsTests.noon })],
                                 livePlugins: { [library.plugin].compactMap { $0 } },
                                 limits: library, asksBeforePrivateTextLeaves: true)
        await ChatPipelineTests.ask(chat, "What do I pay for?")
        let first = try #require(service.requests.first)
        #expect(first.turns.first?.content?.contains("Call `list_recurring_charges` once") == true)
        let mailTools = Set(MailToolsPlugin.allTools.map(\.name))
        #expect(first.options.tools.map(\.name).filter(mailTools.contains) == ["list_recurring_charges"])
        #expect(service.requests.last?.turns.contains { $0.role == .tool && $0.content?.contains("9.99") == true } == true)
    }

    /// With Web off the model reads why a tool is missing, or it offers it.
    @Test(arguments: [true, false]) func aSkillSaysThatWebIsOff(_ web: Bool) async throws {
        let library = try await Self.library(with: true)
        library.use("unsubscribe", in: nil)
        let registry = ToolRegistry()
        _ = try registry.register(MailToolsPlugin(source: InMemoryMailSource(), permissions: RecordingPermissionBroker(), errands: true))
        let made = registry.makeAnswer(for: ToolRequest(conversation: nil, chips: web ? [.web] : []),
                                       limit: { library.limit(for: nil) }, mayLeaveMac: { .open })
        let prompt = try #require(made?.systemPrompt(now: MailToolsTests.noon))
        #expect(prompt.contains("Web is off in this chat, so these tools cannot run now: unsubscribe.") != web)
    }

    @Test func theCheckerKnowsTheMailTools() throws {
        let checker = try String(contentsOf: SkillFolderTests.repository.appending(path: "Scripts/check_skill.py"), encoding: .utf8)
        let list = try #require(checker.firstMatch(of: /MAIL_TOOLS = \{\n((?:    .*\n)*)\}/)).output.1
        #expect(Set(list.matches(of: /(?m)^    "([^"]+)":/).map { String($0.output.1) }) == Set(MailToolsPlugin.allTools.map(\.name)))
    }
}
