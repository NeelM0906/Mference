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
        let load = ModelLoadProgress(model: .qwen4, sizeBytes: 15_000_000_000, startedAt: .now, expectedSeconds: 45)
        let title = ModelLoadCard.title(load)
        #expect(title.hasPrefix("Loading Qwen 4 · "))
        let unsized = ModelLoadProgress(model: .bonsai27b, sizeBytes: 0, startedAt: .now, expectedSeconds: 40)
        #expect(ModelLoadCard.title(unsized) == "Loading \(AppModel.bonsai27b.shortName)")
        #expect(ModelLoadCard.detail(waiting: true).contains("sends as soon as it is ready"))
        #expect(ModelLoadCard.detail(waiting: false).contains("You can write now"))
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func theLoadCardRenders(colorScheme: ColorScheme) throws {
        let load = ModelLoadProgress(model: .qwen4, sizeBytes: 15_000_000_000, startedAt: .now, expectedSeconds: 45)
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
