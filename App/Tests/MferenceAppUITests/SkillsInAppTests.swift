import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import SwiftUI
import Testing

/// Skills in the app: nothing of them while they are off, and one library
/// for the page, the composer and the chat while they are on. Every library
/// here has a temporary folder.
@MainActor
@Suite(.serialized) final class SkillsInAppTests {
    let root = FileManager.default.temporaryDirectory.appending(path: "skills-in-app-" + UUID().uuidString)
    let store = InMemorySettingsStore()

    deinit { try? FileManager.default.removeItem(at: root) }

    private func library() -> SkillLibrary {
        let library = SkillLibrary(store: store, personalFolder: root.appending(path: "added"))
        library.trash = { try FileManager.default.removeItem(at: $0) }
        return library
    }

    /// A skill's folder as its author has it.
    private func write(_ name: String, tools: String = "find_events",
                       description: String = "Looks over your week.") throws -> URL {
        let folder = root.appending(path: "downloads").appending(path: name)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let text = """
            ---
            name: \(name)
            description: \(description)
            allowed-tools: \(tools)
            ---
            Look at the calendar, then list what is still open.

            """
        try Data(text.utf8).write(to: folder.appending(path: "SKILL.md"))
        return folder
    }

    /// The app over a scripted engine, with `weekly-review` on.
    private func app(_ replies: [ScriptedEngineService.Reply] = [])
        async throws -> (runtime: AppRuntime, engine: ScriptedEngineService, library: SkillLibrary) {
        let library = library(), engine = ScriptedEngineService(replies: replies)
        let container = try AppModelContainer.inMemory()
        let services = AppServices(engine: engine, settings: AppSettings(store: store), permissions: FakePermissionBroker(),
                                   modelContainer: container,
                                   apple: AppleServices.preview(engine: engine, container: container), skills: library)
        let runtime = AppRuntime(services: services, web: WebAnswers(settings: services.settings, runtime: nil,
                                                                     legacyStore: InMemorySettingsStore()))
        #expect(library.turnOn(try await library.add(write("weekly-review"))))
        return (runtime, engine, library)
    }

    private func ask(_ chat: ChatViewModel, _ question: String) async {
        chat.draft = question
        chat.send()
        await chat.waitUntilIdle()
    }

    // MARK: Availability

    /// Keep the shipping defaults independent of the explicit opt-out tests below.
    @Test func skillsAreAvailableByDefaultWithoutMovingExistingShortcuts() {
        #expect(SkillLibrary.offered(store: store, folder: root) != nil)
        let sections: [AppSection] = [.chat, .find, .mail, .calendar, .notes, .scan, .meetings, .errands]
        let sidebar: [AppSection] = [.mail, .meetings, .calendar, .notes, .errands, .find, .scan]
        #expect(ShellModel.sections == sections + [.skills])
        #expect(ChatSidebar.sections == sidebar + [.skills])
        #expect(AppSection.pills == [.chat, .find, .mail, .calendar, .notes, .errands, .scan, .meetings, .skills])
        #expect(ShellSearchPanel.matches("") == sections + [.skills, .settings])
        #expect(ShellSearchPanel.matches("skill") == [.skills])
        #expect(ShellModel.shortcut(for: .skills).character == "9")
        #expect(sections.map { ShellModel.shortcut(for: $0).character } == Array("12345678"))
        // The rule itself, for both values.
        #expect(AppSection.offered(sections + [.skills], skills: false) == sections)
        #expect(AppSection.offered(sections + [.skills], skills: true) == sections + [.skills])
    }

    @Test func aSelectionThatNamesHiddenSkillsOpensChat() {
        #expect(ShellModel.shown(.skills, skills: false) == .chat)
        #expect(ShellModel.shown(.skills, skills: true) == .skills)
        #expect(ShellModel.shown(.mail, skills: false) == .mail)
        let model = ShellModel(selection: .skills, defaults: nil)
        #expect(model.selection == .skills)
    }

    @Test func whileOffNothingOfThemExists() async throws {
        #expect(SkillLibrary.offered(store: store, folder: root, isOn: false) == nil)
        #expect(SkillLibrary.offered(store: store, folder: root, isOn: true) != nil)
        let services = AppServices.preview(settings: AppSettings(store: store))
        let runtime = AppRuntime(services: services, web: WebAnswers(settings: services.settings, runtime: nil,
                                                                     legacyStore: InMemorySettingsStore()))
        #expect(services.skills == nil && runtime.screenModels.skills == nil && runtime.screenModels.skillLibrary == nil)
        #expect(!runtime.chat.settingsRegistry().listing.flatMap(\.tools).contains { $0.name == "use_skill" })
        let composer = LiveChatHarness(chat: runtime.chat, skills: runtime.screenModels.skillLibrary)
        #expect(composer.skillChoices.isEmpty && composer.skillInUse == nil && !composer.useSkill("weekly-review"))
        await ask(runtime.chat, "Hello")
        #expect(store.object(forKey: SkillLibrary.Key.choices) == nil && store.object(forKey: SkillLibrary.Key.uses) == nil)
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }

    // MARK: On

    /// Picked with "/", the skill brings its instructions and leaves the chat
    /// its tools, also for a question that needs none by its words.
    @Test func theOneLibraryReachesThePageTheComposerAndTheChat() async throws {
        let (runtime, engine, library) = try await app([.init(content: "Three things."), .init(content: "Hi.")])
        #expect(runtime.screenModels.skillLibrary === library)
        #expect(runtime.screenModels.skills?.rows.map(\.title) == ["Weekly review"])
        #expect(Set(library.knownTools().map(\.name)).isSuperset(of: ["find_events", "create_event", "create_note"]))
        let composer = LiveChatHarness(chat: runtime.chat, skills: runtime.screenModels.skillLibrary)
        #expect(composer.useSkill("weekly-review"))
        await ask(runtime.chat, "What is still open?")
        await ask(runtime.chat, "Hello")
        try #require(engine.requests.count == 2)
        for request in engine.requests {
            #expect(request.options.tools.map(\.name) == ["find_events"])
            #expect(request.turns.first?.content?.contains("Look at the calendar, then list what is still open.") == true)
        }
        // Without the skill that question has no tool of the calendar.
        composer.useSkill(nil)
        runtime.chat.newChat()
        await ask(runtime.chat, "Hello")
        #expect(engine.requests.last?.options.tools.contains { $0.name == "find_events" } == false)
    }

    /// What was there at launch is found without opening the page.
    @Test func skillsAreReadAtLaunch() async throws {
        let first = try await app()
        #expect(first.library.skills.map(\.state) == [.on])
        let again = library()
        let services = AppServices.preview(skills: again)
        let runtime = AppRuntime(services: services, web: WebAnswers(settings: services.settings, runtime: nil,
                                                                     legacyStore: InMemorySettingsStore()))
        await waitUntil(timeout: .seconds(10)) { again.isLoaded }
        #expect(LiveChatHarness(chat: runtime.chat, skills: again).skillChoices.map(\.id) == ["weekly-review"])
    }

    @Test func theComposerOffersOnlySkillsThatAreOn() async throws {
        let (runtime, _, library) = try await app()
        try await library.add(write("trip-packing"))
        let off = try await library.add(write("home-repairs"))
        library.turnOn(off)
        library.turnOff(off)
        let composer = LiveChatHarness(chat: runtime.chat, skills: library)
        #expect(composer.skillChoices == [SkillChoice(id: "weekly-review", title: "Weekly review", detail: "Added by you",
                                                      systemImage: "doc.text")])
        #expect(!composer.useSkill("trip-packing") && !composer.useSkill("home-repairs"))
        #expect(composer.skillInUse == nil)
    }

    @Test func aPickedSkillGoesWithTheNewChatAndNotToTheNext() async throws {
        let (runtime, _, library) = try await app()
        let composer = LiveChatHarness(chat: runtime.chat, skills: library)
        runtime.chat.draft = "Check this"
        #expect(composer.useSkill("weekly-review"))
        #expect(runtime.chat.draft == "Check this")
        await ask(runtime.chat, "Look over my week.")
        let id = try #require(runtime.chat.selectedID)
        #expect(composer.skillInUse == SkillInUse(title: "Weekly review"))
        runtime.chat.newChat()
        #expect(composer.skillInUse == nil)
        runtime.chat.select(id)
        #expect(composer.skillInUse?.title == "Weekly review")
        #expect(composer.useSkill(nil) && composer.skillInUse == nil)
    }

    /// The answer's tools would change under it. Turning one off is safe.
    @Test func noSkillIsPickedWhileTheAnswerIsWritten() async throws {
        let (runtime, _, library) = try await app([
            .init(content: String(repeating: "Still looking. ", count: 40), delay: .milliseconds(50)),
        ])
        let composer = LiveChatHarness(chat: runtime.chat, skills: library)
        runtime.chat.draft = "Look over my week."
        runtime.chat.send()
        await waitUntil(timeout: .seconds(10)) { composer.isAnswering }
        #expect(!composer.useSkill("weekly-review") && composer.skillInUse == nil)
        #expect(composer.useSkill(nil))
        runtime.chat.stop()
        await runtime.chat.waitUntilIdle()
        #expect(composer.useSkill("weekly-review"))
    }

    /// Its answers have no tools and no skill, so the chip must not say so.
    @Test func appleModelFollowsNoSkill() async throws {
        let (runtime, _, library) = try await app()
        let composer = LiveChatHarness(chat: runtime.chat, skills: library)
        #expect(composer.useSkill("weekly-review"))
        let own = runtime.chat.model
        #expect(runtime.chat.selectModelWhileStopping(.apple) && runtime.chat.model == .apple)
        #expect(composer.skillChoices.isEmpty && composer.skillInUse == nil && !composer.useSkill("weekly-review"))
        #expect(runtime.chat.selectModelWhileStopping(own))
        #expect(composer.skillInUse?.title == "Weekly review")
    }

    @Test func aChangedSkillSaysSoOnItsChip() async throws {
        let (runtime, _, library) = try await app()
        let composer = LiveChatHarness(chat: runtime.chat, skills: library)
        #expect(composer.useSkill("weekly-review") && composer.skillInUse?.needsReview == false)
        try Data("Other.".utf8).write(to: root.appending(path: "added/weekly-review/notes.md"))
        await runtime.screenModels.skills?.refresh()
        #expect(composer.skillInUse == SkillInUse(title: "Weekly review", needsReview: true))
        #expect(composer.skillChoices.isEmpty)
    }

    // MARK: Pictures

    /// The section with its page, and a chat that follows a skill.
    @Test(arguments: [ColorScheme.light, .dark])
    func thePictures(scheme: ColorScheme) async throws {
        let suffix = scheme == .dark ? "-dark" : "", size = CGSize(width: 1074, height: 774)
        let (runtime, _, library) = try await app([
            .init(content: "Two things are still open this week:\n\n- Reply to the landlord about the heating\n"
                + "- Book the train for Friday"),
        ])
        _ = try HarnessSnapshotTests.render(SectionContent(section: .skills).environment(runtime.screenModels),
                                            name: "skills-section" + suffix, size: size, colorScheme: scheme)
        // Drawing the chat starts its look for the models. Nothing is sent until it has them.
        runtime.chat.start()
        await waitUntil { !runtime.chat.isReadingFirstModelList }
        let chat = ChatView(model: runtime.chat, skills: library)
        runtime.chat.draft = "/we"
        let menu = try HarnessSnapshotTests.render(chat, name: "skills-chat-menu" + suffix, size: size, colorScheme: scheme)
        LiveChatHarness(chat: runtime.chat, skills: library).useSkill("weekly-review")
        await ask(runtime.chat, "What is still open?")
        #expect(runtime.chat.messages.map(\.role) == [.user, .assistant])
        let inUse = try HarnessSnapshotTests.render(chat, name: "skills-chat" + suffix, size: size, colorScheme: scheme)
        #expect(try Data(contentsOf: menu) != Data(contentsOf: inUse))
        library.use(nil, in: runtime.chat.selectedID)
        let without = try HarnessSnapshotTests.render(chat, name: "skills-chat-without" + suffix, size: size, colorScheme: scheme)
        #expect(try Data(contentsOf: inUse) != Data(contentsOf: without))
    }
}
