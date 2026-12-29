import AppKit
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// "Answer now" means the web only (owner decision): the action on an
/// answer that ran out of room while thinking has its own name, and Muse
/// always reasons so its retry asks for less thinking rather than none.
@MainActor
@Suite struct ThinkingCutoffNoticeTests {
    private struct ActionButton {
        let title: String
        let help: String
    }

    private static func cutOffChat(answerModel: AppModel, finish: ChatFinish = .length) async throws -> ChatViewModel {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let conversation = try store.createConversation(model: answerModel)
        try store.append(to: conversation, role: .user, content: "Compare the two options.")
        try store.append(to: conversation, role: .assistant, content: "",
                         reasoning: "Weighing both options before answering.",
                         model: answerModel) {
            $0.finishRawValue = finish.rawValue
        }
        let chat = ChatViewModel(service: ScriptedEngineService(), store: store)
        chat.start()
        do {
            let deadline = ContinuousClock.now + .seconds(5)
            while chat.isReadingFirstModelList, ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            try #require(!chat.isReadingFirstModelList)
            chat.select(conversation.id)
            try #require(chat.canAnswerNow)
            return chat
        } catch {
            chat.stopObserving()
            throw error
        }
    }

    private static func cutoffButton(for message: ChatMessageItem, in chat: ChatViewModel) throws -> ActionButton {
        let view = MessageView(message: message,
                               isLastAnswer: true,
                               stepsExpanded: false,
                               onRegenerate: nil,
                               onAnswerNow: { chat.answerNow() },
                               memoryChat: chat)
            .frame(width: 720)
            .environment(\.accessibilityEnabled, true)
        let host = NSHostingView(rootView: view)
        let size = host.fittingSize
        host.frame = CGRect(origin: .zero, size: CGSize(width: max(720, size.width), height: max(200, size.height)))
        host.layoutSubtreeIfNeeded()
        var buttons: [ActionButton] = []
        func visit(_ element: Any, depth: Int = 0) {
            guard depth < 40, let node = element as? NSObject else { return }
            func read(_ name: String) -> Any? {
                node.responds(to: NSSelectorFromString(name)) ? node.value(forKey: name) : nil
            }
            if read("accessibilityRole") as? String == "AXButton" {
                let title = ["accessibilityTitle", "accessibilityLabel"]
                    .compactMap { read($0) as? String }
                    .first(where: { !$0.isEmpty }) ?? ""
                let help = read("accessibilityHelp") as? String ?? ""
                buttons.append(ActionButton(title: title, help: help))
            }
            for child in read("accessibilityChildren") as? [Any] ?? [] {
                visit(child, depth: depth + 1)
            }
        }
        withExtendedLifetime(host) { visit(host) }
        let matches = buttons.filter { $0.title != message.disclosureTitle }
        try #require(matches.count == 1, "Expected one cutoff action button, found \(buttons)")
        return matches[0]
    }

    @Test func theCutOffActionIsNotCalledAnswerNow() {
        #expect(ThinkingCutoffNotice.actionTitle == "Answer without thinking")
        #expect(ThinkingCutoffNotice.actionHint == "Writes the answer from the thinking so far, without thinking further")
        #expect(!ThinkingCutoffNotice.actionTitle.contains("Answer now"))
    }

    @Test(arguments: [ChatFinish.length, .stop])
    func museCutOffActionUsesLessThinkingWording(_ finish: ChatFinish) async throws {
        let chat = try await Self.cutOffChat(answerModel: .museGlimmer30B, finish: finish)
        defer { chat.stopObserving() }
        let last = try #require(chat.messages.last)
        try #require(chat.model == .museGlimmer30B && last.endedWithoutAnswer)

        let button = try Self.cutoffButton(for: last, in: chat)
        #expect(button.title == "Answer with less thinking")
        #expect(!button.title.contains("Answer now"))
        #expect(!button.title.contains("without thinking"))
        #expect(button.help == "Writes the answer from the thinking so far, with less thinking")
        #expect(!button.help.contains("without thinking"))
    }

    @Test func cutOffActionFollowsActiveModelAfterSwitching() async throws {
        // Cut-off answer written by Gemma, then switched to Muse before retrying.
        let fromGemma = try await Self.cutOffChat(answerModel: .gemma4_12b)
        defer { fromGemma.stopObserving() }
        let gemmaMessage = try #require(fromGemma.messages.last)
        try #require(gemmaMessage.model == .gemma4_12b && fromGemma.model == .gemma4_12b)

        let beforeSwitch = try Self.cutoffButton(for: gemmaMessage, in: fromGemma)
        #expect(beforeSwitch.title == "Answer without thinking")
        #expect(beforeSwitch.help == "Writes the answer from the thinking so far, without thinking further")

        fromGemma.selectModel(.museGlimmer30B)
        try #require(fromGemma.model == .museGlimmer30B && fromGemma.canAnswerNow)

        let switchedToMuse = try Self.cutoffButton(for: gemmaMessage, in: fromGemma)
        #expect(switchedToMuse.title == "Answer with less thinking")
        #expect(!switchedToMuse.title.contains("Answer now"))
        #expect(switchedToMuse.help == "Writes the answer from the thinking so far, with less thinking")

        // Cut-off answer written by Muse, then switched away to every other current model.
        let fromMuse = try await Self.cutOffChat(answerModel: .museGlimmer30B)
        defer { fromMuse.stopObserving() }
        let museMessage = try #require(fromMuse.messages.last)
        try #require(museMessage.model == .museGlimmer30B && fromMuse.model == .museGlimmer30B)

        for other in AppModel.engineModels where other != .museGlimmer30B {
            fromMuse.selectModel(other)
            try #require(fromMuse.model == other && fromMuse.canAnswerNow)
            let button = try Self.cutoffButton(for: museMessage, in: fromMuse)
            #expect(button.title == "Answer without thinking")
            #expect(button.help == "Writes the answer from the thinking so far, without thinking further")
        }
    }
}
