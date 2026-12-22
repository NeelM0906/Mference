import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct AttachmentRecoveryTests {
    /// One path, three different versions. Regeneration must use the saved copy,
    /// and reattaching a repaired file cannot silently dismiss the failed chip.
    @Test func retryKeepsTheSavedSourceSeparateFromTheFailedDraft() async throws {
        let folder = try FindTempFolder()
        let name = "Report.txt"
        let url = try folder.write(name, "Original revision")
        let service = ScriptedEngineService()
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(service)
        chat.draft = "Read the saved report."
        chat.attach([url])
        await chat.waitForAttachments()
        try #require(chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 1)
        let original = try #require(service.requests.first?.turns.last(where: { $0.role == .user })?.content)
        try #require(original.contains("Original revision"))

        try folder.write(name, " \n ")
        let draft = "  Check the replacement.\n"
        chat.draft = draft
        chat.attach([url])
        let reading = try #require(chat.pendingAttachments.first)
        try #require(reading.isReading)
        chat.send()
        #expect(chat.draft == draft && chat.pendingAttachments == [reading])
        await chat.waitForAttachments()
        let failed = try #require(chat.pendingAttachments.first)
        try #require(failed.id == reading.id && !failed.isReading && failed.attachment == nil)

        try folder.write(name, "Repaired revision")
        chat.regenerate()
        try #require(chat.isGenerating)
        #expect(!chat.canQueue)
        await chat.waitUntilIdle()
        try #require(service.requests.count == 2)
        let retry = try #require(service.requests.last?.turns.last(where: { $0.role == .user })?.content)
        #expect(retry.utf8.elementsEqual(original.utf8))
        #expect(chat.draft == draft && chat.pendingAttachments == [failed])

        chat.paste(.files([url]))
        await chat.waitForAttachments()
        let repaired = try #require(chat.pendingAttachments.last)
        try #require(repaired.id != failed.id && repaired.attachment?.text == "Repaired revision")
        #expect(!chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 2)
        #expect(chat.draft == draft)
        try #require(chat.pendingAttachments == [failed, repaired])
        chat.removeAttachment(failed.id)
        #expect(chat.pendingAttachments == [repaired])
        #expect(chat.draft == draft)
        try #require(chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 3)
        let users = try #require(service.requests.last?.turns.filter { $0.role == .user })
        try #require(users.count == 2)
        #expect(users[0].content?.contains("Original revision") == true)
        let latest = try #require(users[1].content)
        #expect(latest.contains("Repaired revision") && latest.contains("Check the replacement."))
        #expect(!latest.contains("Original revision"))
        #expect(chat.draft.isEmpty && chat.pendingAttachments.isEmpty)
    }

    /// Deterministic on MainActor. No reader task can publish before the first await.
    @Test func removingAFailureDoesNotMakeAStillReadingDraftReady() async throws {
        let folder = try FindTempFolder()
        let bad = try folder.write("Notes.key", "unsupported")
        let good = try folder.write("Notes.txt", "Selected text")
        let service = ScriptedEngineService()
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(service)
        chat.draft = "Keep this question."
        chat.attach([bad, good])
        let failed = try #require(chat.pendingAttachments.first)
        let reading = try #require(chat.pendingAttachments.last)
        try #require(!failed.isReading && failed.attachment == nil && reading.isReading)
        chat.removeAttachment(failed.id)
        #expect(!chat.canSend)
        chat.send()
        #expect(service.requests.isEmpty && chat.draft == "Keep this question.")
        try #require(chat.pendingAttachments == [reading])
        await chat.waitForAttachments()
        #expect(chat.pendingAttachments.first?.id == reading.id)
        try #require(chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 1)
        let sent = try #require(service.requests.first?.turns.last(where: { $0.role == .user })?.content)
        #expect(sent.contains("Selected text") && sent.contains("Keep this question."))
        #expect(!sent.contains("Notes.key"))
    }
}
