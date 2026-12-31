import Foundation
@testable import MferenceAppCore
import Testing

/// Exercise the live registration order with synthetic stores and a loopback
/// service. Never launch WebKit, open Apple Mail or access a user's library.
@MainActor
@Suite struct FreeIntegrationTests {
    @Test func offlineModeRemovesNetworkPluginsAndPreservesLocalSkills() async throws {
        let service = try await FakeService.start(ConnectionLibraryTests.issues)
        defer { service.stop() }
        let connections = ConnectionLibraryTests.library()
        let browser = BrowserAgent(folder: FileManager.default.temporaryDirectory.appending(path: UUID().uuidString))
        let settings = AppSettings(store: InMemorySettingsStore())
        let engine = ScriptedEngineService(replies: [])
        let container = try AppModelContainer.inMemory()
        let skills = try await OwnSkillsTests.library(with: true)
        let services = AppServices(engine: engine, settings: settings, permissions: FakePermissionBroker(),
                                   modelContainer: container,
                                   apple: AppleServices.preview(engine: engine, container: container),
                                   noteAttachments: .temporary(), skills: skills,
                                   connections: connections, browser: browser)
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                 plugins: services.changeTools, livePlugins: { services.chatPlugins },
                                 limits: skills, browser: browser)
        skills.knownTools = { [weak chat] in chat?.settingsRegistry().listing.flatMap(\.tools) ?? [] }
        await skills.reload()
        #expect(skills.skills.map(\.name) == ["leak-check", "unpay", "unsubscribe"])
        #expect(!browser.allowsBrowsing())
        #expect(chat.settingsRegistry().lookup(tool: "browser_open") == nil)
        let id = try await connections.add(name: "Linear", address: service.address)
        let tool = try #require(connections.connection(id)?.tools.first)
        #expect(chat.settingsRegistry().lookup(tool: "linear_search_issues") == nil)
        #expect(connections.turnOn(tool, of: id))
        var changes = 0
        services.onWebAccessChange = { changes += 1 }
        settings.webSearchEnabled = true
        let online = chat.settingsRegistry()
        for name in ["use_skill", "read_skill_file", "find_mail", "read_mail", "list_newsletters",
                     "unsubscribe", "check_leaks", "list_recurring_charges", "browser_open", "linear_search_issues"] {
            #expect(online.lookup(tool: name) != nil, "Missing tool: \(name)")
        }
        #expect(browser.allowsBrowsing())
        settings.offlineMode = true
        #expect(connections.isOffline() && !browser.allowsBrowsing())
        let offline = chat.settingsRegistry()
        #expect(offline.lookup(tool: "linear_search_issues") == nil)
        #expect(offline.lookup(tool: "browser_open") == nil)
        #expect(offline.lookup(tool: "list_recurring_charges") != nil)
        #expect(offline.lookup(tool: "use_skill") != nil)
        settings.offlineMode = false
        #expect(changes == 3)
        #expect(chat.settingsRegistry().lookup(tool: "linear_search_issues") != nil)
        #expect(service.called.isEmpty)
    }
}
