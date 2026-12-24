import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct FailedAttachmentTests {
    @Test(arguments: [false, true], [false, true])
    func rejectIncompleteDraftUntilRemoval(savedChat: Bool, includeValidFile: Bool) async throws {
        let folder = try FindTempFolder()
        let invalid = try folder.write("Brief.key", "fixture")
        let good = try folder.write("Report.txt", "The desk is green.")
        let service = ScriptedEngineService()
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(service)
        if savedChat {
            chat.draft = "Earlier question"
            chat.send()
            await chat.waitUntilIdle()
        }
        let count = service.requests.count
        let previous = chat.messages
        let draft = "  What does the file say?\n"
        chat.draft = draft
        chat.attach(includeValidFile ? [good, invalid] : [invalid])
        await chat.waitForAttachments()
        let chips = chat.pendingAttachments
        let bad = try #require(chips.last)
        try #require(bad.state == .failed("Export it as PDF to attach it"))
        if includeValidFile { try #require(chips.first?.attachment?.text == "The desk is green.") }
        #expect(!chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.draft == draft)
        #expect(chat.messages == previous)
        #expect(chat.pendingAttachments == chips)
        #expect(service.requests.count == count)
        try #require(chat.pendingAttachments == chips)

        chat.removeAttachment(bad.id)
        #expect(chat.draft == draft)
        #expect(chat.pendingAttachments.map(\.id) == Array(chips.dropLast()).map(\.id))
        try #require(chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        #expect(chat.pendingAttachments.isEmpty && chat.draft.isEmpty)
        #expect(service.requests.count == count + 1)
        let input = try #require(service.requests.last?.turns.last?.content)
        #expect(input.contains("What does the file say?"))
        #expect(input.contains("The desk is green.") == includeValidFile)
        #expect(!input.contains("Brief.key"))
    }

    @Test func aFileThatFailsDuringReadingAlsoBlocksFileOnlySubmission() async throws {
        let folder = try FindTempFolder()
        let good = try folder.write("Good.txt", "Selected document")
        let blank = try folder.write("Empty.txt", "   \n ")
        let invalid = try folder.write("Slides.key", "fixture")
        let service = ScriptedEngineService()
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(service)
        chat.attach([good, blank, invalid])
        await chat.waitForAttachments()
        let chips = chat.pendingAttachments
        try #require(chips.count == 3 && chips[0].attachment != nil)
        try #require(chips[1].attachment == nil && !chips[1].isReading)
        chat.removeAttachment(chips[2].id)
        #expect(!chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.isEmpty)
        try #require(chat.pendingAttachments == Array(chips.prefix(2)))
        chat.removeAttachment(chips[1].id)
        try #require(chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
        #expect(service.requests.last?.turns.last?.content?.contains("Selected document") == true)
    }
}
