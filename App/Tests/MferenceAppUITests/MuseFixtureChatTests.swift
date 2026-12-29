import Foundation
import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

/// The Muse fixture in the app's own runtime, from the model menu to the
/// answer. Only the model's words are scripted: the search is Find's, over
/// the fixture's handbook.
@Suite struct MuseFixtureChatTests {
    /// Nothing throws once the runtime is up, so a failed check still shuts
    /// it down.
    @Test func aGemmaChatMovedToMuseAnswersFromTheHandbook() async throws {
        var fixture = try UIHarnessFixture.load(from: UIHarnessLaunchTests.defaultFixture
            .deletingLastPathComponent().appending(path: "muse"))
        // As `AppRuntime.harness(fixture:)` builds it, without the pauses.
        fixture.script.tokenDelayMs = 0
        for index in (fixture.settings.models ?? []).indices { fixture.settings.models?[index].loadSeconds = nil }
        let harness = try AppServices.uiHarness(fixture: fixture)
        let runtime = AppRuntime(services: harness.services, web: harness.web, usage: UsageLog.preview([]),
                                 memoryFit: harness.memoryFit, shutDownWeb: {})
        let chat = runtime.chat
        let seat = LiveChatHarness(chat: chat)
        func ask(_ question: String) async {
            chat.draft = question
            chat.send()
            await chat.waitUntilIdle()
        }

        chat.start()
        await waitUntil("the model menu to offer Muse") { seat.fact(for: .museGlimmer30B) == .onThisMac }
        await waitUntil("Find to read the handbook") { runtime.services.find?.status.readFiles == 1 }
        seat.selectModel(.gemma4_12b)
        await ask("Hello")
        seat.selectModel(.museGlimmer30B)
        chat.setFilesEnabled(true)
        await ask("How many PTO days do I get?")

        // Word for word, so no thinking, tool call or file marker is in the answer.
        let answer = chat.messages.last
        #expect(answer?.content == "You get **25 days** of paid time off a year and can carry over up to 5 unused days. "
            + "This is in section 2 of the Northwind handbook.")
        #expect(answer?.reasoning == "Section 2 gives 25 days and a carry-over limit of 5.")
        #expect(chat.messages.compactMap(\.model) == [.gemma4_12b, .museGlimmer30B])
        #expect(chat.errorMessage == nil)
        // What Find returned, as the step under the answer shows it.
        let steps = answer.flatMap { seat.longChatLayout().groups[$0.id] }?.rows ?? []
        let found = steps.first?.output ?? ""
        #expect(steps.map(\.kind) == [.fileSearch])
        #expect(found.contains("northwind-handbook.md") && found.contains("25 days of paid time off (PTO) a year"),
                "\(steps)")
        await runtime.shutdown()
    }
}
