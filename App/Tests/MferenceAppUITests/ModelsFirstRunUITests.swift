import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// Issue #9 in the views: picker rows say what each model is for and its
/// size, a load shows a card in the chat, and an install the app cannot use
/// says why in Settings › Models and offers Reinstall.
@MainActor
@Suite struct ModelsFirstRunUITests {
    @Test func pickerRowsCarryTheSize() {
        #expect(ModelRow.detailLine(.quick, sizeBytes: 0) == AppModel.quick.detail)
        let line = ModelRow.detailLine(.qwen4, sizeBytes: 15_000_000_000)
        #expect(line.hasPrefix(AppModel.qwen4.detail + " · "))
        #expect(line.contains("GB"))
        #expect(ModelPicker.footnote.contains("picked last"))
    }

    @Test func theLoadCardNamesTheModelAndSize() {
        let load = ModelLoadProgress(model: .qwen4, sizeBytes: 15_000_000_000, startedAt: .now, expectedSeconds: 45, isMeasured: true)
        let title = ModelLoadCard.title(load)
        #expect(title.hasPrefix("Loading Qwen 4 · "))
        let unsized = ModelLoadProgress(model: .bonsai27b, sizeBytes: 0, startedAt: .now, expectedSeconds: 40, isMeasured: true)
        #expect(ModelLoadCard.title(unsized) == "Loading \(AppModel.bonsai27b.shortName)")
        #expect(ModelLoadCard.detail(waiting: true).contains("sends as soon as it is ready"))
        #expect(ModelLoadCard.detail(waiting: false).contains("You can write now"))
    }

    /// Model check 2026-12-08: the load card covered the last answer's
    /// Copy/Regenerate row. Review R7-1: anchoring every size change to the
    /// bottom moved what a person scrolled up to read. So the list follows
    /// its bottom only when something appears above the composer, and only
    /// if it was at the bottom already.
    @Test func theListFollowsItsBottomOnlyWhenItWasThere() async throws {
        #expect(MessageList.isAtBottom(offsetY: 600, visibleHeight: 400, contentHeight: 1000))
        #expect(MessageList.isAtBottom(offsetY: 590, visibleHeight: 400, contentHeight: 1000), "a few points short counts")
        // Review R8-1: scrollTo(.bottom) rests with the list's bottom padding
        // below the fold, and an error line or a rewrap can add a row.
        #expect(MessageList.isAtBottom(offsetY: 576, visibleHeight: 400, contentHeight: 1000), "the resting position")
        #expect(MessageList.isAtBottom(offsetY: 540, visibleHeight: 400, contentHeight: 1000), "one row added since")
        #expect(!MessageList.isAtBottom(offsetY: 480, visibleHeight: 400, contentHeight: 1000), "scrolled up past the last row")
        #expect(!MessageList.isAtBottom(offsetY: 200, visibleHeight: 400, contentHeight: 1000), "scrolled up to read")
        #expect(MessageList.isAtBottom(offsetY: 0, visibleHeight: 400, contentHeight: 300), "content shorter than the view")
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service,
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.start()
        let none = MessageList.aboveComposer(chat)
        service.setStatus(EngineServiceStatus(phase: .loading, targetModel: chat.model))
        for _ in 0..<500 where chat.visibleLoad == nil { await Task.yield() }
        #expect(chat.visibleLoad != nil)
        #expect(MessageList.aboveComposer(chat) != none, "the load card appearing is a change the list follows")
        service.setStatus(EngineServiceStatus(phase: .ready, residentModel: chat.model))
        chat.stopObserving()
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func theLoadCardRenders(colorScheme: ColorScheme) throws {
        let load = ModelLoadProgress(model: .qwen4, sizeBytes: 15_000_000_000, startedAt: .now, expectedSeconds: 45, isMeasured: true)
        let chat = ChatViewModel(service: ScriptedEngineService(),
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        try Snapshot.render(ModelLoadCard(model: chat, load: load).padding(MFSpacing.l),
                            name: "chat-model-load-card", framing: .centered(width: 720), colorScheme: colorScheme)
    }

    /// Review R4-1: new chats start on the model picked last, so Settings
    /// no longer says the default is "used for new chats".
    @Test func theDefaultModelRowSaysWhatItIsUsedFor() {
        let subtitle = ModelLibraryView.defaultModelSubtitle
        #expect(!subtitle.hasPrefix("Used for new chats"))
        #expect(subtitle.contains("mail drafts") && subtitle.contains("picked last"))
    }

    /// Review R4-2: after "Use Quick instead" the card stays while Quick
    /// waits behind the load, and says so.
    @Test func theCardSaysQuickIsWaitingBehindTheLoad() {
        #expect(ModelLoadCard.detail(waiting: true, behind: .quick).contains("\(AppModel.quick.shortName) answers once this load ends"))
        #expect(ModelLoadCard.detail(waiting: true, behind: nil).contains("Your message sends"))
    }

    @Test func anUnusableInstallKeepsItsReasonAndOffersReinstall() {
        let reason = UnusableInstall.prefix + "it was installed at ~/llm-models/maple.gturbo, then moved to ~/Models/maple.gturbo. Move it back to use it."
        var row = ModelLibraryRow(model: .maple, state: .notInstalled(reason: reason), sizeBytes: 0, isDefault: false,
                                  fit: .fits, availability: .notInstalled(reason: reason))
        row.isNativeInstall = true
        let entry = LiveModelLibraryModel.entry(row)
        #expect(entry.unusableReason == reason)
        #expect(entry.offersReinstall)
        guard case .tooLarge = entry.fit else {
            #expect(entry.state == .notInstalled)
            return
        }
        Issue.record("an install that may be reinstalled is not ruled out for memory")
    }

    @Test func anUnusableInstallThatCannotBeReinstalledHereOnlyExplains() {
        let reason = UnusableInstall.prefix + "the install at ~/llm-models/maple.gturbo is incomplete or from an older version. Remove that folder to install it again."
        let row = ModelLibraryRow(model: .maple, state: .notInstalled(reason: reason), sizeBytes: 0, isDefault: false,
                                  fit: .fits, availability: .notInstalled(reason: reason))
        let entry = LiveModelLibraryModel.entry(row)
        #expect(entry.unusableReason == reason)
        #expect(!entry.offersReinstall)
        let plain = ModelLibraryRow(model: .maple, state: .notInstalled(reason: "Not installed."), sizeBytes: 0,
                                    isDefault: false, fit: .fits, availability: .notInstalled(reason: "Not installed."))
        #expect(LiveModelLibraryModel.entry(plain).unusableReason == nil)
    }
}
