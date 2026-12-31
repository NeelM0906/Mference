import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// Composer v2's logic, model-free (harness adoption, team U).
@Suite struct PermissionSeatTests {
    @Test func askFirstIsTheDefault() {
        #expect(ComposerPermissionMode.defaultMode == .askFirst)
        #expect(HarnessPreviewChat().permissionMode == .askFirst)
        #expect(ComposerPermissionMode.allCases.map(\.title) == ["Read only", "Ask first", "Allow changes"])
    }

    @Test func allowChangesConfirmsOnlyTheFirstTime() {
        #expect(PermissionSeatPick.resolve(.allowChanges, current: .askFirst, confirmedBefore: false) == .confirm(.allowChanges))
        #expect(PermissionSeatPick.resolve(.allowChanges, current: .askFirst, confirmedBefore: true) == .apply(.allowChanges))
        #expect(PermissionSeatPick.resolve(.readOnly, current: .askFirst, confirmedBefore: false) == .apply(.readOnly))
        #expect(PermissionSeatPick.resolve(.askFirst, current: .askFirst, confirmedBefore: false) == .nothing)
    }

    @Test func confirmingRemembersForTheChat() {
        let chat = HarnessPreviewChat()
        chat.setPermissionMode(.allowChanges)
        chat.setPermissionMode(.askFirst)
        #expect(PermissionSeatPick.resolve(.allowChanges, current: chat.permissionMode,
                                           confirmedBefore: chat.hasConfirmedAllowChanges) == .apply(.allowChanges))
    }
}

@Suite struct ModelSeatTests {
    @Test func searchShowsWithMoreThanFourModels() {
        #expect(!ModelSeatList.showsSearch(modelCount: 4))
        #expect(ModelSeatList.showsSearch(modelCount: 5))
    }

    @Test func groupsFollowTodaysPicker() {
        let sections = ModelSeatList.sections(for: HarnessPreview.models, grouping: .size, query: "")
        #expect(sections.map(\.title) == ["Models"])
        #expect(HarnessPreview.models == [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B])
        #expect(ModelSeatList.rows(sections) == HarnessPreview.models)
        #expect(Set(HarnessPreview.facts.keys) == Set(HarnessPreview.models))
        let chat = HarnessPreviewChat()
        #expect(chat.currentModel == .gemma4_12b)
        #expect(chat.thinking == .off)
    }

    @Test func searchFiltersByNameAndDropsEmptyGroups() {
        let sections = ModelSeatList.sections(for: HarnessPreview.models, grouping: .size, query: "minicpm")
        #expect(ModelSeatList.rows(sections) == [.minicpm5_15b])
        let families = ModelSeatList.sections(for: HarnessPreview.models, grouping: .family, query: "qwen")
        #expect(families.map(\.title) == ["Swift-Qwen"])
        #expect(ModelSeatList.rows(families) == [.swiftQwen4])
        #expect(ModelSeatList.rows(ModelSeatList.sections(for: HarnessPreview.models, grouping: .size, query: "zzz")).isEmpty)
    }

    @Test func searchMatchesVisibleModelDetailIncludingMuseGlimmer() {
        #expect(ModelSeatList.searchThreshold == 4)
        #expect(!ModelSeatList.showsSearch(modelCount: 4))
        #expect(ModelSeatList.showsSearch(modelCount: HarnessPreview.models.count))
        for query in ["Mezzo", "Gemma"] {
            let found = ModelSeatList.sections(for: HarnessPreview.models, grouping: .family, query: query)
            #expect(found.map(\.title) == ["Mezzo"])
            #expect(ModelSeatList.rows(found) == [.gemma4_12b])
        }
        let bySize = ModelSeatList.sections(for: HarnessPreview.models, grouping: .size, query: "Glimmer")
        #expect(ModelSeatList.rows(bySize) == [.museGlimmer30B])
        let byFamily = ModelSeatList.sections(for: HarnessPreview.models, grouping: .family, query: "glimmer")
        #expect(byFamily.map(\.title) == ["Alto"])
        #expect(ModelSeatList.rows(byFamily) == [.museGlimmer30B])
        let pico = ModelSeatList.sections(for: HarnessPreview.models, grouping: .size, query: "K2-Horizon")
        #expect(ModelSeatList.rows(pico) == [.k2Horizon_3_7b])
    }

    @Test func factsMatchTodaysStates() {
        #expect(ModelSeatFact(.loaded) == .loaded)
        #expect(ModelSeatFact(.ready) == .onThisMac)
        #expect(ModelSeatFact(.notInstalled(reason: "Not installed")) == .download)
        #expect(ModelSeatFact.loaded.isPickable && ModelSeatFact.onThisMac.isPickable)
        #expect(!ModelSeatFact.download.isPickable && !ModelSeatFact.loading.isPickable)
        #expect(ModelSeatFact.download.title == "Download")
    }

    @Test func thinkingRowOnlyForModelsThatReadIt() {
        for model in AppModel.engineModels {
            let chat = HarnessPreviewChat(currentModel: model)
            #expect(chat.thinkingChoices == (model.supportsThinking ? [.off, .on] : []))
            #expect(chat.thinking == LiveChatMapping.thinking(nil, model: model))
        }
        #expect(ModelSeatList.triggerDetail(thinking: .on, choices: []) == nil)
        #expect(ModelSeatList.triggerDetail(thinking: .on, choices: [.off, .on]) == "Thinking")
        #expect(ModelSeatList.triggerDetail(thinking: .off, choices: [.off, .on]) == nil)
        #expect(ModelSeatList.triggerDetail(thinking: .high, choices: ThinkingLevel.effortChoices) == "Thinking high")
    }

    @Test func switchingUnloadsTheCurrentModel() {
        let chat = HarnessPreviewChat()
        chat.selectModel(.minicpm5_15b)
        #expect(chat.currentModel == .minicpm5_15b)
        #expect(chat.fact(for: .minicpm5_15b) == .loaded)
        #expect(chat.fact(for: .gemma4_12b) == .onThisMac)
        chat.selectModel(.swiftQwen4)
        #expect(chat.currentModel == .minicpm5_15b, "an uninstalled model is not picked")
        chat.facts[.quick] = .onThisMac
        chat.selectModel(.quick)
        #expect(chat.currentModel == .minicpm5_15b, "retired rows cannot become the current model")
    }

    @Test func keyboardDrillsInAndBackOut() {
        var nav = ModelSeatNavigation()
        #expect(nav.handle(.down, rowCount: 2, showsThinking: true) == .none)
        #expect(nav.highlight == 1)
        #expect(nav.handle(.pick, rowCount: 2, showsThinking: true) == .open(.thinking))
        #expect(nav.pane == .thinking && nav.highlight == 0)
        #expect(nav.handle(.down, rowCount: 2, showsThinking: true) == .none)
        #expect(nav.handle(.pick, rowCount: 2, showsThinking: true) == .pickThinking(1))
        #expect(nav.handle(.back, rowCount: 2, showsThinking: true) == .open(.root))
        #expect(nav.pane == .root && nav.highlight == 1, "back highlights the row it came from")
        #expect(nav.handle(.back, rowCount: 2, showsThinking: true) == .close)
    }

    @Test func keyboardClampsAtTheEnds() {
        var nav = ModelSeatNavigation(pane: .models, highlight: 0)
        _ = nav.handle(.up, rowCount: 7, showsThinking: false)
        #expect(nav.highlight == 0)
        for _ in 0..<10 { _ = nav.handle(.down, rowCount: 7, showsThinking: false) }
        #expect(nav.highlight == 6)
        #expect(nav.handle(.pick, rowCount: 7, showsThinking: false) == .pickModel(6))
        #expect(nav.handle(.pick, rowCount: 0, showsThinking: false) == .none, "no match, nothing picked")
        var root = ModelSeatNavigation()
        #expect(root.handle(.pick, rowCount: 1, showsThinking: false) == .open(.models))
    }
}

@Suite struct MetricsRowTests {
    @Test func compactByDefault() {
        #expect(MetricsRowStyle.defaultStyle == .compact)
        #expect(MetricsRowStyle.allCases.map(\.title) == ["Off", "Compact", "Detailed"])
    }

    @Test func pillsReadAsOnTheBoard() throws {
        let speed = try #require(HarnessPreview.metrics.speed)
        let cache = try #require(HarnessPreview.metrics.cache)
        #expect(MetricsFormat.speedPill(speed, style: .compact) == "41 tok/s")
        #expect(MetricsFormat.speedPill(speed, style: .detailed) == "6 turns · 14 steps · 41 tok/s")
        #expect(MetricsFormat.cachePill(cache, style: .compact) == "93% reused")
        #expect(MetricsFormat.cachePill(cache, style: .detailed) == "11.2K tokens · 93% reused")
    }

    @Test func contextHeaderUsesTheSameUnitForBothTokenCounts() {
        var context = ChatMetricsSnapshot.Context(window: 65_536, instructions: 0, tools: 0,
            conversation: 61_440, summaries: 0, isEstimate: true)
        #expect(MetricsFormat.contextUsed(context) == "~61,440 / 65,536")
        // Preparation reports even a prompt later refused for too little reply space.
        context.measuredPrompt = 65_000
        context.isEstimate = false
        #expect(MetricsFormat.percent(context.usedFraction) == "99%")
        #expect(MetricsFormat.contextUsed(context) == "65,000 / 65,536")
        context.window = 8_192
        context.measuredPrompt = 6_144
        #expect(MetricsFormat.contextUsed(context) == "6,144 / 8,192")
        #expect(MetricsFormat.percent(context.usedFraction) == "75%")
    }

    @Test func contextMarksEstimates() throws {
        var context = try #require(HarnessPreview.metrics.context)
        #expect(context.used == 11_100)
        #expect(MetricsFormat.contextUsed(context) == "~11,100 / 32,768")
        #expect(MetricsFormat.percent(context.usedFraction) == "34%")
        #expect(MetricsFormat.contextPercent(context) == "~34%")
        context.isEstimate = false
        #expect(MetricsFormat.contextPercent(context) == "34%")
        #expect(MetricsFormat.contextUsed(context) == "11,100 / 32,768", "exact counts carry no ~")
    }

    @Test func numbersInPlainWords() {
        #expect(MetricsFormat.tokensPerSecond(7.46) == "7.5 tok/s")
        #expect(MetricsFormat.tokensPerSecond(0) == "0 tok/s")
        #expect(MetricsFormat.duration(0.9) == "0.9 s")
        #expect(MetricsFormat.duration(18) == "18 s")
        #expect(MetricsFormat.duration(72) == "1 min 12 s")
        #expect(MetricsFormat.duration(120) == "2 min")
        #expect(MetricsFormat.count(10_460) == "10,460")
        #expect(MetricsFormat.compactCount(780) == "780")
        #expect(MetricsFormat.compactCount(1_200) == "1.2K")
        #expect(MetricsFormat.compactCount(2_000) == "2K")
        #expect(MetricsFormat.window(8_192) == "8K")
    }

    @Test func percentNeverRoundsToAllOrNone() {
        #expect(MetricsFormat.percent(0.999) == "99%")
        #expect(MetricsFormat.percent(1) == "100%")
        #expect(MetricsFormat.percent(0.001) == "1%")
        #expect(MetricsFormat.percent(0) == "0%")
        #expect(MetricsFormat.percent(.nan) == "0%")
    }

    @Test func draftRowOnlyWithDraftDecoding() throws {
        var speed = try #require(HarnessPreview.metrics.speed)
        #expect(SpeedPanel.rows(speed).map(\.0).contains("Draft tokens accepted"))
        speed.draftAcceptance = nil
        #expect(!SpeedPanel.rows(speed).map(\.0).contains("Draft tokens accepted"))
    }

    @Test func cacheReadNewIsPromptLessReused() throws {
        let cache = try #require(HarnessPreview.metrics.cache)
        #expect(cache.lastReadNew == 780)
        #expect(ChatMetricsSnapshot.Cache(lastPrompt: 0, lastReused: 0, lastWritten: 0, chatRead: 0, chatReused: 0)
            .reusedFraction == 0)
    }

    @Test func summarizeNowWaitsForTheAnswer() {
        let chat = HarnessPreviewChat(isAnswering: true)
        #expect(!chat.canSummarizeNow)
        chat.stop()
        #expect(chat.canSummarizeNow)
    }
}

@Suite struct ApprovalAndQueueTests {
    @Test func oneAnswerPerQuestion() {
        var gate = ApprovalGate()
        let request = HarnessPreview.eventApproval
        let first = gate.admit(request)
        let second = gate.admit(request)
        let next = gate.admit(HarnessPreview.reminderApproval)
        #expect(first)
        #expect(!second, "a second click or Return does not answer twice")
        #expect(next)
    }

    @Test func positionShowsOnlyForSeveral() {
        #expect(HarnessPreview.eventApproval.positionText == "1 of 2")
        #expect(ApprovalCardRequest(question: "Add this note?", systemImage: "note.text").positionText == nil)
    }

    @Test func answeringMovesToTheNextQuestion() {
        let chat = HarnessPreviewChat(pendingApprovals: [HarnessPreview.eventApproval, HarnessPreview.reminderApproval])
        chat.answer(HarnessPreview.eventApproval, with: .allowOnce)
        #expect(chat.pendingApproval == HarnessPreview.reminderApproval)
        chat.answer(HarnessPreview.reminderApproval, with: .decline)
        #expect(chat.pendingApproval == nil)
        #expect(chat.answers.map(\.1) == [.allowOnce, .decline])
    }

    @Test func returnQueuesCommandReturnSteersEscapeEscapeStops() {
        var keys = BusyComposerKeys()
        #expect(keys.handle(.returnKey, at: 0, hasText: true) == .queue)
        #expect(keys.handle(.returnKey, at: 0, hasText: false) == .none)
        #expect(keys.handle(.commandReturn, at: 0, hasText: true) == .steer)
        #expect(keys.handle(.escape, at: 10, hasText: false) == .none)
        #expect(keys.handle(.escape, at: 10.4, hasText: false) == .stop)
        #expect(keys.handle(.escape, at: 20, hasText: false) == .none)
        #expect(keys.handle(.escape, at: 21, hasText: false) == .none, "too slow: starts over")
        #expect(keys.handle(.escape, at: 21.3, hasText: false) == .stop)
        _ = keys.handle(.escape, at: 30, hasText: false)
        _ = keys.handle(.returnKey, at: 30.1, hasText: true)
        #expect(keys.handle(.escape, at: 30.2, hasText: false) == .none, "a key between breaks the pair")
    }

    @Test func queueEditSteerRemove() throws {
        let chat = HarnessPreviewChat(isAnswering: true)
        chat.enqueue("  Also look at flights  ")
        chat.enqueue("   ")
        chat.enqueue("Keep it under €900")
        #expect(chat.queued.map(\.text) == ["Also look at flights", "Keep it under €900"])
        let first = try #require(chat.queued.first)
        #expect(chat.edit(first.id) == "Also look at flights")
        #expect(chat.queued.count == 1)
        let second = try #require(chat.queued.first)
        chat.steerNow(second.id)
        #expect(chat.steered == ["Keep it under €900"] && chat.queued.isEmpty)
        chat.enqueue("Remove me")
        chat.remove(try #require(chat.queued.first).id)
        #expect(chat.queued.isEmpty)
    }
}

@Suite struct LongChatRowTests {
    @Test func groupTitleNamesWhatHappened() {
        #expect(HarnessPreview.hotelGroup.title == "Searched the web 3 times, read 2 pages and checked your calendar")
        #expect(HarnessPreview.flightGroup.title == "Searched the web 4 times and read 2 pages")
        #expect(ToolStepGroup.title(for: [.webSearch]) == "Searched the web")
        #expect(ToolStepGroup.title(for: [.webSearch, .webSearch]) == "Searched the web twice")
        #expect(ToolStepGroup.title(for: [.readPage]) == "Read 1 page")
        #expect(ToolStepGroup.title(for: [.addEvent, .addReminder, .addReminder])
                == "Added an event and added 2 reminders")
        #expect(ToolStepGroup.title(for: [.searchMail, .readMail, .readMail, .listNewsletters, .unsubscribe])
                == "Searched your mail, read 2 emails, listed your newsletters and tried to unsubscribe")
        // The list may not have loaded.
        #expect(ToolStepGroup.title(for: [.checkLeaks]) == "Looked for leaks")
        // All the steps on pages are one clause.
        #expect(ToolStepGroup.title(for: [.useSkill, .openInBrowser, .typeInBrowser, .pressInBrowser, .sendInBrowser])
                == "Used a skill and used the browser")
        #expect(ToolStepGroup.title(for: []) == "Used no tools")
    }

    @Test func groupTrailingText() {
        #expect(HarnessPreview.hotelGroup.trailingText == "8.2 s")
        let waiting = ToolStepGroup(rows: [ToolStepRow(kind: .addEvent, subject: "Lisbon", outcome: .waitingForYou)],
                                    isRunning: true)
        #expect(waiting.title == "Tool activity")
        #expect(waiting.trailingText == "waiting for you")
        #expect(ToolStepGroup(rows: [], duration: 3, isRunning: true).trailingText == nil)
    }

    @Test func rowOutcomes() {
        let reminded = ToolStepRow(kind: .webSearch, subject: "flights", outcome: .reminded(repeatCount: 3))
        #expect(reminded.outcomeText == "Same search, 3rd time: model reminded")
        #expect(ToolStepRow(kind: .readPage, subject: "x", outcome: .reminded(repeatCount: 5)).outcomeText
                == "Same page, 5th time: model reminded")
        #expect(ToolStepRow(kind: .readPage, subject: "x", outcome: .shortened).outcomeText == "Shortened for the model")
        #expect(ToolStepRow(kind: .readPage, subject: "x", outcome: .done(nil)).outcomeText == nil)
        #expect(ToolStepRow.ordinal(1) == "1st" && ToolStepRow.ordinal(2) == "2nd" && ToolStepRow.ordinal(8) == "8th")
        #expect(ToolStepRow.ordinal(11) == "11th" && ToolStepRow.ordinal(22) == "22nd")
    }

    @Test func outputFoldsHeadAndTail() {
        let fold = OutputFold(HarnessPreview.flightsOutput, headLines: 3, tailLines: 1)
        #expect(fold.head.count == 3 && fold.tail == ["Prices include one cabin bag · checked 17:02"])
        #expect(fold.hiddenCount == 212)
        #expect(fold.hiddenText == "212 lines hidden")
    }

    @Test func shortOutputIsNotFolded() {
        let lines = (1...(OutputFold.headLines + OutputFold.tailLines + 2)).map(String.init).joined(separator: "\n")
        let fold = OutputFold(lines + "\n\n")
        #expect(!fold.isFolded, "hiding two lines saves nothing")
        #expect(fold.head.count == OutputFold.headLines + OutputFold.tailLines + 2, "trailing blank lines dropped")
        #expect(OutputFold(lines + "\n1\n").isFolded)
    }

    @Test func summaryDividerTitle() {
        #expect(HarnessPreview.summary.title == "18 earlier messages summarized")
        #expect(SummaryDividerItem(messageCount: 1, summary: "").title == "1 earlier message summarized")
    }
}

@Suite struct ToolSettingsTests {
    @Test func sendingCanNeverBeAllowed() {
        #expect(ToolEffectKind.sends.allowedAccess == [.ask, .off])
        #expect(ToolEffectKind.changes.allowedAccess == [.ask, .allow, .off])
        let tools = HarnessPreviewTools(plugins: [ToolPluginSettings(id: "mail", title: "Mail", systemImage: "envelope", tools: [
            ToolSettingEntry(id: "mail.send", title: "Send", effect: .sends, access: .ask)])])
        tools.setAccess(.allow, for: "mail.send")
        #expect(tools.plugins[0].tools[0].access == .ask)
        tools.setAccess(.off, for: "mail.send")
        #expect(tools.plugins[0].tools[0].access == .off)
    }

    @Test func subtitleNamesTheEffect() {
        let web = HarnessPreview.plugins[0].tools[0]
        #expect(web.subtitle == "Leaves the Mac · only when Web is on")
        #expect(HarnessPreview.plugins[1].tools[1].subtitle == "Reads")
        #expect(HarnessPreviewTools().defaultPermissionMode == .askFirst)
    }
}

/// Keys and folding that must not cost the person anything: a Return meant
/// for the queue never grants a tool, an edit never drops a draft.
@Suite struct ComposerSafetyTests {
    @Test func approvalKeysArmOnlyAfterTheCardHasBeenSeen() {
        // A Return typed for the queue field, or held across two cards,
        // lands before the delay and must not allow or decline.
        #expect(!ApprovalGate.keysArmed(shownAt: 10, now: 10))
        #expect(!ApprovalGate.keysArmed(shownAt: 10, now: 10 + ApprovalGate.keyArmDelay / 2))
        #expect(ApprovalGate.keysArmed(shownAt: 10, now: 10 + ApprovalGate.keyArmDelay))
    }

    @Test func confirmingAllowChangesNeedsMoreThanReturn() {
        #expect(PermissionSeatKeys.returnKey(confirming: .allowChanges, highlighted: .allowChanges) == .nothing)
        #expect(PermissionSeatKeys.returnKey(confirming: nil, highlighted: .readOnly) == .pick(.readOnly))
        // A pointer resting on the row highlights it: Return still grants nothing.
        #expect(PermissionSeatKeys.returnKey(confirming: nil, highlighted: .allowChanges) == .nothing)
    }

    @Test func editingAQueuedMessageKeepsTheDraft() {
        #expect(QueuedChatMessage.draftAfterEditing("Keep under €900", current: "") == "Keep under €900")
        #expect(QueuedChatMessage.draftAfterEditing("Keep under €900", current: "  \n") == "Keep under €900")
        #expect(QueuedChatMessage.draftAfterEditing("Keep under €900", current: "and a hotel")
                == "Keep under €900\nand a hotel")
    }

    @Test func aGroupFoldsWhenItsAnswerArrives() {
        #expect(!ToolStepGroup.isExpanded(current: true, wasRunning: true, isRunning: false))
        #expect(ToolStepGroup.isExpanded(current: false, wasRunning: false, isRunning: true))
        // Opened by hand after it finished: left open.
        #expect(ToolStepGroup.isExpanded(current: true, wasRunning: false, isRunning: false))
    }

    @Test func aRunningGroupShowsItsNewestSteps() {
        let kinds: [ToolStepKind] = [.webSearch, .readPage, .webSearch, .readPage, .webSearch, .readFile]
        let rows = kinds.enumerated().map { ToolStepRow(kind: $1, subject: "step \($0)", outcome: .done(nil)) }
        let running = ToolStepGroup(rows: rows, isRunning: true)
        #expect(running.visibleRows(showsAll: false).map(\.subject) == ["step 2", "step 3", "step 4", "step 5"])
        #expect(running.showMoreTitle == "Show 2 earlier")
        let done = ToolStepGroup(rows: rows, duration: 9, isRunning: false)
        #expect(done.visibleRows(showsAll: false).map(\.subject) == ["step 0", "step 1", "step 2", "step 3"])
        #expect(done.showMoreTitle == "Show 2 more")
        #expect(done.visibleRows(showsAll: true).count == 6)
        #expect(ToolStepGroup(rows: Array(rows.prefix(3)), isRunning: true).showMoreTitle == nil)
    }

    @Test func submitRoutesIdleAndBusyKeys() {
        var keys = BusyComposerKeys()
        #expect(ComposerSubmit.route(.returnKey, isAnswering: false, canSend: true, hasText: true, keys: &keys, at: 0) == .send)
        #expect(ComposerSubmit.route(.commandReturn, isAnswering: false, canSend: true, hasText: true, keys: &keys, at: 0) == .send)
        #expect(ComposerSubmit.route(.returnKey, isAnswering: false, canSend: false, hasText: false, keys: &keys, at: 0) == .none)
        #expect(ComposerSubmit.route(.escape, isAnswering: false, canSend: true, hasText: true, keys: &keys, at: 0) == .closeMenu)
        #expect(ComposerSubmit.route(.returnKey, isAnswering: true, canSend: false, hasText: true, keys: &keys, at: 1) == .queue)
        #expect(ComposerSubmit.route(.commandReturn, isAnswering: true, canSend: false, hasText: true, keys: &keys, at: 2) == .steer)
        #expect(ComposerSubmit.route(.escape, isAnswering: true, canSend: false, hasText: false, keys: &keys, at: 3) == .none)
        #expect(ComposerSubmit.route(.escape, isAnswering: true, canSend: false, hasText: false, keys: &keys, at: 3.2) == .stop)
    }

    @Test func countsRollOverToTheNextUnit() {
        #expect(MetricsFormat.compactCount(999_950) == "1M")
        #expect(MetricsFormat.compactCount(999) == "999")
        #expect(MetricsFormat.window(1_048_576) == "1M")
        #expect(MetricsFormat.window(32_768) == "32K")
    }

    @Test func theContextBarNeverOverflows() {
        let over = ChatMetricsSnapshot.Context(window: 1_000, instructions: 400, tools: 400, conversation: 400,
                                               summaries: 0, isEstimate: false)
        let widths = ContextPanel.barWidths(over, width: 100)
        #expect(widths.reduce(0, +) <= 100)
        #expect(widths.count == 4)
        let half = ChatMetricsSnapshot.Context(window: 1_000, instructions: 100, tools: 100, conversation: 300,
                                               summaries: 0, isEstimate: false)
        #expect(ContextPanel.barWidths(half, width: 100) == [10, 10, 30, 0])
    }

    @Test func anUnknownWindowDrawsNoBar() {
        let unknown = ChatMetricsSnapshot.Context(window: 0, instructions: 400, tools: 0, conversation: 0,
                                                  summaries: 0, isEstimate: true)
        #expect(ContextPanel.barWidths(unknown, width: 100) == [0, 0, 0, 0])
    }

    @Test func onlyAFreshKeyOnAnArmedCardAnswers() {
        // The card handles keys itself, only while it has focus.
        #expect(ApprovalGate.cardKey(.returnKey, isRepeat: false, armed: true) == .answer(.allowOnce))
        #expect(ApprovalGate.cardKey(.escape, isRepeat: false, armed: true) == .answer(.decline))
        // Held since the last card: repeats answer nothing.
        #expect(ApprovalGate.cardKey(.returnKey, isRepeat: true, armed: true) == .ignore)
        #expect(ApprovalGate.cardKey(.escape, isRepeat: true, armed: true) == .ignore)
        // Typed for the field the card replaced: not armed yet, and it waits again.
        #expect(ApprovalGate.cardKey(.returnKey, isRepeat: false, armed: false) == .rearm)
    }

    @Test func typingIntoTheCardNeverEndsInAGrant() {
        // Still typing the message the card interrupted: every other key
        // restarts the wait, so the Return that ends the sentence, right after
        // its last letter, answers nothing.
        #expect(ApprovalGate.cardKey(nil, isRepeat: false, armed: true) == .rearm)
        #expect(ApprovalGate.cardKey(nil, isRepeat: true, armed: false) == .rearm)
        // The letters go back to the draft instead of being dropped.
        #expect(ApprovalGate.typedText("s", command: false) == "s")
        #expect(ApprovalGate.typedText("\u{7F}", command: false) == nil)
        // An arrow, Page Down and End are no text, and restart the wait.
        for (character, key) in [("\u{F701}", KeyEquivalent.downArrow), ("\u{F72D}", .pageDown), ("\u{F72B}", .end)] {
            #expect(ApprovalGate.typedText(character, command: false) == nil)
            #expect(ApprovalGate.key(for: key, modifiers: []) == nil)
        }
        #expect(ApprovalGate.typedText("c", command: true) == nil)
    }

    @Test func aClickBeforeTheCardArmsAnswersNothing() {
        // A double-click across two cards, or a click on Stop just as a card
        // takes its place, lands before the delay and grants nothing.
        #expect(ApprovalGate.clickAnswer(.allowOnce, armed: false) == nil)
        #expect(ApprovalGate.clickAnswer(.allowForChat, armed: false) == nil)
        #expect(ApprovalGate.clickAnswer(.allowForChat, armed: true) == .allowForChat)
        #expect(ApprovalGate.clickAnswer(.decline, armed: true) == .decline)
    }

    @Test func steerNowOnlyWhileAnAnswerRuns() {
        #expect(ComposerLayout.queueActions(isAnswering: true) == [.edit, .steerNow, .remove])
        #expect(ComposerLayout.queueActions(isAnswering: false) == [.edit, .remove])
        #expect(ComposerLayout.queueActions(isAnswering: true, canSendNow: true) == [.edit, .steerNow, .remove])
        #expect(ComposerLayout.queueActions(isAnswering: false, canSendNow: true) == [.edit, .sendNow, .remove])
    }

    @Test func queuedMessagesStayVisibleAfterStop() {
        #expect(ComposerLayout.showsQueue(queuedCount: 2))
        #expect(!ComposerLayout.showsQueue(queuedCount: 0))
    }

    @Test func theSeatMenusCloseWhileAnAnswerRuns() {
        // The busy row has no seats (board 5), and a menu left open must not
        // take Return or Escape meant for an approval.
        #expect(ComposerLayout.visibleMenu(.model(.models), isAnswering: true) == nil)
        #expect(ComposerLayout.visibleMenu(.permission(confirming: false), isAnswering: true) == nil)
        #expect(ComposerLayout.visibleMenu(.model(.models), isAnswering: false) == .model(.models))
    }

    @Test func theFieldTakesFocusBackWhenNothingCoversIt() {
        #expect(ComposerLayout.focusesField(menu: nil, hasPendingApproval: false))
        #expect(!ComposerLayout.focusesField(menu: .model(.root), hasPendingApproval: false))
        #expect(!ComposerLayout.focusesField(menu: nil, hasPendingApproval: true))
    }
}
