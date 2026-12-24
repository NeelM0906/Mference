import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct ToolApprovalsTests {
    func request(_ tool: String = "create_note", in conversation: UUID?, effect: ToolEffect = .changes)
        -> ToolApprovalRequest {
        ToolApprovalRequest(conversation: conversation, toolName: tool, pluginID: "notes", effect: effect,
                            presentation: ToolPresentation(title: "Create a note", summary: "Groceries"),
                            mayAllowForChat: true)
    }

    @Test func requestsWaitInOrderPerChat() async {
        let approvals = ToolApprovals()
        let a = UUID(), b = UUID()
        let first = request(in: a), second = request("create_event", in: a), other = request(in: b)
        let tasks = [first, second, other].map { request in Task { await approvals.ask(request) } }
        await waitUntil { approvals.pending.count == 3 }
        #expect(approvals.current(for: a)?.id == first.id)
        #expect(approvals.current(for: b)?.id == other.id)
        #expect(approvals.answer(first.id, with: .approveOnce))
        #expect(approvals.current(for: a)?.id == second.id)
        #expect(approvals.answer(second.id, with: .decline))
        #expect(approvals.answer(other.id, with: .approveOnce))
        #expect(await values(tasks) == [.approveOnce, .decline, .approveOnce])
        #expect(approvals.pending.isEmpty)
    }

    @Test func answeringTwiceIsIgnored() async {
        let approvals = ToolApprovals()
        let asked = request(in: UUID())
        let task = Task { await approvals.ask(asked) }
        await waitUntil { !approvals.pending.isEmpty }
        #expect(approvals.answer(asked.id, with: .decline))
        #expect(!approvals.answer(asked.id, with: .approveOnce))
        #expect(!approvals.answer(UUID(), with: .approveOnce))
        #expect(await task.value == .decline)
    }

    /// An approval covers the ticked boxes, so with none ticked it does
    /// nothing, and it is never kept for the chat.
    @Test func anApprovalWithBoxesNeedsOneOfThem() async {
        let approvals = ToolApprovals()
        var shown = ToolPresentation(title: "Unsubscribe", summary: "Two senders")
        shown.choices = [ToolChoice(id: "a", title: "a@shop.example", detail: "https://shop.example/leave"),
                         ToolChoice(id: "b", title: "b@news.example", detail: "https://news.example/leave")]
        let asked = ToolApprovalRequest(conversation: UUID(), toolName: "unsubscribe", pluginID: "mail-tools",
                                        effect: .changes, presentation: shown, mayAllowForChat: true)
        #expect(!asked.mayAllowForChat)
        let task = Task { await approvals.askForReply(asked) }
        await waitUntil { !approvals.pending.isEmpty }
        approvals.tick("a", isOn: false, in: asked.id)
        approvals.tick("b", isOn: false, in: asked.id)
        approvals.tick("somebody else", isOn: true, in: asked.id)
        #expect(!approvals.answer(asked.id, with: .approveOnce))
        #expect(!approvals.answer(asked.id, with: .allowForChat))
        #expect(approvals.pending.count == 1, "the card stays")
        approvals.tick("b", isOn: true, in: asked.id)
        // Even "Allow for this chat" is this one answer and no more.
        #expect(approvals.answer(asked.id, with: .allowForChat))
        #expect(await task.value == ToolApprovalReply(.approveOnce, chosen: ["b"]))
        #expect(approvals.grants.isEmpty)
        // Declining needs no box.
        let again = Task { await approvals.askForReply(asked) }
        await waitUntil { !approvals.pending.isEmpty }
        #expect(approvals.answer(asked.id, with: .decline))
        #expect(await again.value == ToolApprovalReply(.decline))
    }

    @Test func cancellingTheAskIsNotADecline() async {
        let approvals = ToolApprovals()
        let task = Task { await approvals.ask(request(in: UUID())) }
        await waitUntil { !approvals.pending.isEmpty }
        task.cancel()
        #expect(await task.value == .cancelled)
        await waitUntil { approvals.pending.isEmpty }
        // Already cancelled: nothing is shown.
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return await approvals.ask(request(in: UUID()))
        }
        #expect(await cancelled.value == .cancelled)
        #expect(approvals.pending.isEmpty)
        #expect(!ToolApprovalAnswer.cancelled.approves && !ToolApprovalAnswer.decline.approves)
    }

    @Test func allowForChatGrantsAndCoversWaitingCallsOfTheSameTool() async {
        let approvals = ToolApprovals()
        let chat = UUID()
        let first = request(in: chat), second = request(in: chat), other = request("create_event", in: chat)
        let tasks = [first, second, other].map { request in Task { await approvals.ask(request) } }
        await waitUntil { approvals.pending.count == 3 }
        #expect(approvals.answer(first.id, with: .allowForChat))
        #expect(approvals.isAllowedForChat("create_note", in: chat))
        #expect(!approvals.isAllowedForChat("create_note", in: UUID()))
        #expect(approvals.pending.map(\.id) == [other.id], "the second note was covered by the grant")
        approvals.cancelAll(in: chat)
        #expect(await values(tasks) == [.allowForChat, .approveOnce, .cancelled])
        approvals.revokeGrants(in: chat)
        #expect(!approvals.isAllowedForChat("create_note", in: chat))
    }

    @Test func aScopeGrantCoversItsPluginsCallsUntilAnyToolSettingChanges() async {
        let approvals = ToolApprovals()
        let chat = UUID()
        func ask(_ tool: String, _ site: String, plugin: String = "browser") -> ToolApprovalRequest {
            ToolApprovalRequest(conversation: chat, toolName: tool, pluginID: plugin, effect: .leavesMac,
                                presentation: ToolPresentation(title: "Open", summary: site), mayAllowForChat: true,
                                grant: .scope(plugin: plugin, site))
        }
        let open = ask("open", "a.example"), click = ask("click", "a.example"), other = ask("open", "b.example")
        let tasks = [open, click, other].map { request in Task { await approvals.ask(request) } }
        await waitUntil { approvals.pending.count == 3 }
        #expect(approvals.answer(open.id, with: .allowForChat))
        #expect(approvals.pending.map(\.id) == [other.id], "one site's grant covers that site only")
        #expect(!approvals.isAllowedForChat(.scope(plugin: "other", "a.example"), in: chat))
        #expect(!approvals.isAllowedForChat("open", in: chat))
        approvals.invalidate(tool: "click")
        #expect(!approvals.isAllowedForChat(.scope(plugin: "browser", "a.example"), in: chat))
        approvals.cancelAll(in: chat)
        #expect(await values(tasks) == [.allowForChat, .approveOnce, .cancelled])
    }

    @Test func noChatMeansNoAllowForTheChat() {
        #expect(!request(in: nil).mayAllowForChat)
        #expect(request(in: UUID()).mayAllowForChat)
    }

    @Test func sendsCannotBeAllowedForTheChat() async {
        let approvals = ToolApprovals()
        let chat = UUID()
        let send = ToolApprovalRequest(conversation: chat, toolName: "send_mail", pluginID: "mail", effect: .sends,
                                       presentation: ToolPresentation(title: "Send", summary: ""),
                                       mayAllowForChat: true)
        #expect(!send.mayAllowForChat)
        let task = Task { await approvals.ask(send) }
        await waitUntil { !approvals.pending.isEmpty }
        #expect(approvals.answer(send.id, with: .allowForChat))
        #expect(await task.value == .approveOnce)
        #expect(!approvals.isAllowedForChat("send_mail", in: chat))
    }
}

/// The values of tasks, in order.
func values(_ tasks: [Task<ToolApprovalAnswer, Never>]) async -> [ToolApprovalAnswer] {
    var values: [ToolApprovalAnswer] = []
    for task in tasks { values.append(await task.value) }
    return values
}

@MainActor
@Suite struct ToolSettingsTests {
    @Test func settingsPersist() {
        let store = InMemorySettingsStore()
        let settings = ToolSettings(store: store)
        #expect(settings.defaultMode == .askFirst)
        let chat = UUID(), other = UUID()
        #expect(settings.mode(for: chat) == .askFirst)
        settings.defaultMode = .readOnly
        settings.setMode(.allowChanges, for: chat)
        settings.setSetting(.off, for: "web_search")
        settings.setSetting(.allow, for: "create_note")
        let reread = ToolSettings(store: store)
        #expect(reread.defaultMode == .readOnly)
        #expect(reread.mode(for: chat) == .allowChanges)
        #expect(reread.mode(for: other) == .readOnly)
        #expect(reread.toolSettings == ["web_search": .off, "create_note": .allow])
        reread.setSetting(nil, for: "web_search")
        reread.forgetChat(chat)
        let third = ToolSettings(store: store)
        #expect(third.toolSettings == ["create_note": .allow])
        #expect(third.mode(for: chat) == .readOnly)
        let request = third.request(conversation: other, chips: [.web])
        #expect(request.mode == .readOnly)
        #expect(request.settings == ["create_note": .allow])
        #expect(request.webEnabled)
    }

    @Test func badStoredValuesFallBack() {
        let store = InMemorySettingsStore([ToolSettings.Key.defaultPermissionMode: "everything",
                                           ToolSettings.Key.toolSettings: "not json"])
        let settings = ToolSettings(store: store)
        #expect(settings.defaultMode == .askFirst)
        #expect(settings.toolSettings.isEmpty)
    }

    @Test func settingsPageRows() throws {
        let registry = ToolRegistry()
        _ = try registry.register(FakeToolPlugin(id: "notes", title: "Notes", symbol: "note.text", tools: [
            FakeToolPlugin.spec("search_notes", .reads),
            FakeToolPlugin.spec("create_note", .changes),
        ]))
        _ = try registry.register(FakeToolPlugin(id: "mail", title: "Mail", symbol: "envelope", tools: [
            FakeToolPlugin.spec("search_mail", .reads, defaultSetting: .ask),
            FakeToolPlugin.spec("send_mail", .sends),
        ]))
        var press = FakeToolPlugin.spec("press", .leavesMac)
        press.runsInReadOnly = false
        _ = try registry.register(FakeToolPlugin(id: "web", title: "Web", symbol: "globe",
                                                 tools: [FakeToolPlugin.spec("web_search", .leavesMac), press], chip: .web))
        let model = ToolSettingsModel(registry: registry, settings: ToolSettings(store: InMemorySettingsStore()),
                                      footnotes: ["mail": "Chats never send mail. You send drafts from Mail."])
        #expect(model.sections.map(\.title) == ["Notes", "Mail", "Web"])
        func row(_ name: String) -> ToolSettingsModel.Row? {
            model.sections.flatMap(\.rows).first { $0.toolName == name }
        }
        #expect(row("search_notes")?.setting == .allow)
        #expect(row("search_notes")?.detail == "Reads")
        #expect(row("create_note")?.setting == .ask)
        #expect(row("create_note")?.followsMode == true)
        #expect(row("search_mail")?.setting == .ask)
        #expect(row("send_mail")?.choices == [.ask, .off])
        #expect(row("web_search")?.detail == "Leaves the Mac · only when Web is on")
        #expect(model.sections[1].footnote == "Chats never send mail. You send drafts from Mail.")

        model.defaultMode = .allowChanges
        #expect(row("create_note")?.setting == .allow, "follows the default mode")
        model.set(.ask, for: "create_note")
        #expect(row("create_note")?.setting == .ask)
        #expect(row("create_note")?.followsMode == false)
        model.set(.allow, for: "send_mail")
        #expect(row("send_mail")?.setting == .ask, "Allow is not offered for sends")
        model.set(.ask, for: "search_mail")
        #expect(model.settings.toolSettings["search_mail"] == nil, "the tool's own default is kept as a default")
        model.reset("create_note")
        #expect(row("create_note")?.followsMode == true)

        model.defaultMode = .readOnly
        #expect(row("web_search")?.setting == .allow && row("press")?.setting == .off)
    }
}

@MainActor
@Suite struct ToolServicesTests {
    @Test func appServicesKeepToolSettingsInTheAppSettingsStore() {
        let store = InMemorySettingsStore()
        let services = AppServices.preview(settings: AppSettings(store: store))
        services.toolSettings.defaultMode = .readOnly
        services.toolSettings.setSetting(.off, for: "create_note")
        let reopened = ToolSettings(store: store)
        #expect(reopened.defaultMode == .readOnly)
        #expect(reopened.toolSettings["create_note"] == .off)
        #expect(services.toolApprovals.pending.isEmpty)
    }
}
