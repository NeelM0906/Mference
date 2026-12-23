import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct LiveToolSettingsTests {
    private static func spec(_ name: String, _ effect: ToolEffect, note: String? = nil) -> ToolSpec {
        ToolSpec(definition: ToolDefinition(name: name, description: name,
                                            parameters: .object(["type": .string("object")])),
                 effect: effect, title: name, note: note)
    }

    private static func page() throws -> (LiveToolSettings, ToolSettings) {
        let registry = ToolRegistry()
        _ = try registry.register(ToolboxPlugin(
            id: "mail", title: "Mail", symbol: "envelope",
            tools: [spec("draft_mail", .changes, note: "Mail, never sent"), spec("send_mail", .sends)],
            chip: nil, makeToolbox: { _ in nil },
            presentation: { _, _ in ToolPresentation(title: "", summary: "") }))
        let settings = ToolSettings(store: InMemorySettingsStore())
        let model = ToolSettingsModel(registry: registry, settings: settings, footnotes: ["mail": "Chats never send mail."])
        return (LiveToolSettings(model: model), settings)
    }

    @Test func thePipelinesToolsFillThePage() throws {
        let (page, _) = try Self.page()
        let mail = try #require(page.plugins.first)
        #expect(page.plugins.count == 1)
        #expect(mail.id == "mail" && mail.title == "Mail" && mail.systemImage == "envelope")
        #expect(mail.footnote == "Chats never send mail.")
        #expect(mail.tools.map(\.id) == ["draft_mail", "send_mail"])
        let draft = mail.tools[0]
        #expect(draft.effect == .changes && draft.subtitle == "Changes · Mail, never sent")
        // Ask first asks before a change, so the row follows the mode with Ask.
        #expect(draft.access == .ask && draft.allowedAccess == [.ask, .allow, .off])
        #expect(mail.tools[1].subtitle == "Sends" && mail.tools[1].allowedAccess == [.ask, .off])
    }

    @Test func choicesAndTheDefaultModeAreSaved() throws {
        let (page, settings) = try Self.page()
        page.setAccess(.allow, for: "draft_mail")
        #expect(settings.toolSettings["draft_mail"] == .allow)
        #expect(page.plugins[0].tools[0].access == .allow)
        // Sends never take Allow.
        page.setAccess(.allow, for: "send_mail")
        #expect(settings.toolSettings["send_mail"] == nil)
        page.setAccess(.off, for: "send_mail")
        #expect(settings.toolSettings["send_mail"] == .off)
        page.setAccess(.off, for: "no_such_tool")
        #expect(settings.toolSettings["no_such_tool"] == nil)

        #expect(page.defaultPermissionMode == .askFirst)
        page.defaultPermissionMode = .readOnly
        #expect(settings.defaultMode == .readOnly && page.defaultPermissionMode == .readOnly)
    }

    @Test func inheritedAccessIsVisibleAndCanBeRestored() throws {
        let (page, settings) = try Self.page()
        #expect(page.plugins[0].tools[0].accessLabel == "Follows chat · Ask")
        page.setAccess(.allow, for: "draft_mail")
        #expect(page.plugins[0].tools[0].accessLabel == "Allow")
        page.resetAccess(for: "draft_mail")
        #expect(settings.toolSettings["draft_mail"] == nil)
        page.defaultPermissionMode = .readOnly
        #expect(page.plugins[0].tools[0].accessLabel == "Follows chat · Off")
        page.defaultPermissionMode = .allowChanges
        #expect(page.plugins[0].tools[0].accessLabel == "Follows chat · Allow")
    }

    @Test func aToolThatCannotBeAllowedOffersAskAndOffOnly() throws {
        let registry = ToolRegistry()
        let definition = ToolDefinition(name: "open_site", description: "", parameters: .object([:]))
        _ = try registry.register(ToolboxPlugin(
            id: "browser", title: "Browser", symbol: "globe",
            tools: [ToolSpec(definition: definition, effect: .leavesMac, title: "Open a site", defaultSetting: .ask,
                             mayBeAllowed: false)],
            chip: nil, makeToolbox: { _ in nil },
            presentation: { _, _ in ToolPresentation(title: "", summary: "") }))
        let settings = ToolSettings(store: InMemorySettingsStore())
        // A choice saved before the tool stopped offering Allow.
        settings.setSetting(.allow, for: "open_site")
        let page = LiveToolSettings(model: ToolSettingsModel(registry: registry, settings: settings))
        #expect(page.plugins[0].tools[0].allowedAccess == [.ask, .off])
        #expect(page.plugins[0].tools[0].access == .ask)
        page.setAccess(.allow, for: "open_site")
        #expect(page.plugins[0].tools[0].access == .ask)
    }

    @Test func aToolThatCannotBeAllowedNeverShowsAllowForTheChatsMode() throws {
        let registry = ToolRegistry()
        let definition = ToolDefinition(name: "open_site", description: "", parameters: .object([:]))
        _ = try registry.register(ToolboxPlugin(
            id: "browser", title: "Browser", symbol: "globe",
            tools: [ToolSpec(definition: definition, effect: .leavesMac, title: "Open a site", mayBeAllowed: false)],
            chip: nil, makeToolbox: { _ in nil },
            presentation: { _, _ in ToolPresentation(title: "", summary: "") }))
        let page = LiveToolSettings(model: ToolSettingsModel(registry: registry,
                                                             settings: ToolSettings(store: InMemorySettingsStore())))
        #expect(page.plugins[0].tools[0].accessLabel == "Follows chat · Ask")
    }

    @Test func everyEffectHasAKind() {
        for effect in ToolEffect.allCases {
            #expect(LiveToolSettings.effect(effect).title == effect.label)
            #expect(LiveToolSettings.effect(effect).allowedAccess.contains(.allow) == !effect.alwaysAsks)
        }
    }

    @Test func theChatsRegistryFillsThePage() throws {
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        let page = LiveToolSettings(chat: chat)
        // Files is listed whatever a chat's Files chip says.
        #expect(page.plugins.contains { $0.id == "files" })
        page.defaultPermissionMode = .readOnly
        #expect(chat.toolSettings.defaultMode == .readOnly)
    }
}
