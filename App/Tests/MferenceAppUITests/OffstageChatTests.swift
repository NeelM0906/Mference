import Foundation
import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

/// Exercise the same fixture and chat transitions as the managed review.
/// These are view renders. Only Offstage drives the sidebar and keyboard.
@Suite struct OffstageChatTests {
    @Test func greetingAndFreshChat() async throws {
        let runtime = try AppRuntime.harness(fixture: UIHarnessLaunchTests.defaultFixture)
        do {
            let chat = runtime.chat
            chat.start()
            try #require(await eventually { !chat.isReadingFirstModelList })
            chat.newChat()
            chat.draft = "hello"
            try HarnessSnapshotTests.render(ChatView(model: chat), name: "chat-01-draft")
            try #require(chat.canSend)
            chat.send()
            let finished = await eventually { !chat.isGenerating }
            try HarnessSnapshotTests.render(ChatView(model: chat), name: "chat-02-reply")
            try #require(finished, "The scripted reply stalled")
            #expect(chat.errorMessage == nil)
            let reply = chat.messages.last
            #expect(reply?.role == .assistant)
            #expect(reply?.content.hasPrefix("Hello!") == true)
            #expect(reply?.content.contains("chat.json") == true)

            chat.newChat()
            try HarnessSnapshotTests.render(ChatView(model: chat), name: "chat-03-fresh")
            #expect(chat.selectedID == nil)
            #expect(chat.messages.isEmpty)
            #expect(chat.draft.isEmpty)
        } catch {
            await runtime.shutdown()
            throw error
        }
        await runtime.shutdown()
    }
}
