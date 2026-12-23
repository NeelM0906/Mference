import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct AttachmentRetry67Tests {
    @MainActor private final class Fixture {
        let notes: NoteStore
        let engine: ScriptedEngineService
        let chat: ChatViewModel
        let picker: LiveChatHarness
        let file: ChatAttachment
        let original: UUID

        init(gib: UInt64 = 16, imageText: String? = nil, write: Bool = false) async throws {
            let options = AppModel.engineModels.map { model in
                if let reason = EngineService.memoryGateReason(model, physicalMemory: gib << 30) {
                    return ModelOption(model: model, availability: .notInstalled(reason: reason), isMemoryLimited: true)
                }
                return ModelOption(model: model, availability: .ready,
                                   contextLength: model == .gemma4_12b ? 4096 : 16384,
                                   seesImages: model == .gemma4_12b)
            }
            let container = try AppModelContainer.inMemory()
            let store = ConversationStore(container: container)
            let saved = try store.createConversation(model: .gemma4_12b)
            let source: ChatAttachment
            if let imageText {
                // Opaque bytes exercise transport only. There is no image decoder in this harness.
                source = ChatAttachment(filename: "diagram.jpg", kind: .image, byteCount: 4, text: imageText,
                                        imageData: Data([0xff, 0xd8, 0xff, 0xd9]))
            } else {
                source = ChatAttachment(filename: "original.txt", kind: .document, byteCount: 13, text: "ORIGINAL-6412")
            }
            file = source
            let text = write ? "Create a note titled Supplies with text Pens" : "What is in the attachment?"
            let row = try store.append(to: saved, role: .user, content: text) { $0.attachments = [source] }
            original = row.id
            let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
            self.notes = notes
            var denied = ScriptedEngineService.Reply(content: "", error: .requestTooLarge("Synthetic limit."))
            denied.updates = [.prepared(promptTokens: 4119, window: 4096)]
            let engine = ScriptedEngineService(options: options, replies: [denied])
            self.engine = engine
            let chat = ChatViewModel(service: engine, store: store,
                toolSettings: ToolSettings(store: InMemorySettingsStore()), plugins: [NoteChangePlugin(notes: notes)])
            self.chat = chat
            picker = LiveChatHarness(chat: chat)
            chat.start()
            chat.select(saved.id)
            let deadline = ContinuousClock.now + .seconds(5)
            while chat.isReadingFirstModelList, ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            try #require(chat.canRequestReply && chat.model == .gemma4_12b)
            chat.setPermissionMode(.allowChanges)
            chat.regenerate()
            await chat.waitUntilIdle()
            try #require(engine.requests.count == 1 && chat.errorMessage?.contains("too long") == true)
            try #require(chat.messages.last?.id == row.id && !chat.canRetryAfterError)
        }

        func retry() throws -> () -> Void {
            let error = try #require(chat.errorMessage)
            return try #require(ErrorLine.retryAction(for: chat, error: error))
        }

        func prepareWrite() {
            let call = ToolCall(id: "one", name: "create_note",
                                arguments: .object(["title": .string("Supplies"), "text": .string("Pens")]),
                                argumentsJSON: #"{"title":"Supplies","text":"Pens"}"#)
            engine.enqueue(.init(content: "", toolCalls: [call]))
            engine.enqueue(.init(content: "Finished."))
        }

        func finish() async throws {
            let deadline = ContinuousClock.now + .seconds(3)
            while chat.isGenerating && chat.toolApprovals.pending.isEmpty && ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            if chat.isGenerating {
                Issue.record("Unexpected approval or unfinished scripted reply")
                chat.stop()
            }
            await chat.waitUntilIdle()
        }
    }

    // Three runnable choices expose a target change that returning to the rejecting model cannot.
    @Test func retainedRetryCannotWriteThroughADifferentEligibleModel() async throws {
        let f = try await Fixture(gib: 32, write: true)
        defer { f.chat.stopObserving() }
        f.picker.selectModel(.minicpm5_15b)
        let retained = try f.retry()
        f.chat.draft = "Hold this edit."
        f.picker.selectModel(.swiftQwen4)
        try #require(f.chat.model == .swiftQwen4 && f.chat.canRetryAfterError)
        let current = try f.retry()
        f.prepareWrite()
        retained()
        try await f.finish()
        #expect(f.engine.requests.count == 1)
        #expect(try f.notes.notes(in: .all).isEmpty)
        #expect(f.chat.draft == "Hold this edit.")
        guard f.engine.requests.count == 1 else { return }
        current()
        try await f.finish()
        #expect(try f.notes.notes(in: .all).map(\.title) == ["Supplies"])
        #expect(f.engine.requests.last?.model == .swiftQwen4)
    }

    @Test(arguments: [false, true])
    func anExplicitRetryUsesSavedWordsAndCurrentAccessJustOnce(_ readOnly: Bool) async throws {
        let f = try await Fixture(write: true)
        defer { f.chat.stopObserving() }
        f.picker.selectModel(.minicpm5_15b)
        let retry = try f.retry()
        if readOnly { f.chat.setPermissionMode(.readOnly) }
        f.chat.draft = "UNSENT-709: use a different title."
        f.prepareWrite()
        retry()
        retry()
        try await f.finish()
        retry()
        try await f.finish()
        let expected: [String] = readOnly ? [] : ["Supplies"]
        #expect(try f.notes.notes(in: .all).map(\.title) == expected)
        // Read only keeps the name available and returns a refusal for the call.
        let attempts = f.engine.requests
        try #require(attempts.count == 3) // admission, retry, response after result
        #expect(!attempts[1].options.tools.isEmpty)
        #expect(attempts[2].turns.filter { $0.role == .tool }.count == 1)
        for request in attempts.dropFirst() {
            let users = request.turns.filter { $0.role == .user }
            try #require(users.count == 1)
            let sent = try #require(users.first?.content)
            #expect(sent.components(separatedBy: "ORIGINAL-6412").count == 2)
            #expect(sent.contains("Create a note titled Supplies with text Pens"))
            #expect(!sent.contains("UNSENT-709"))
        }
        #expect(f.chat.draft == "UNSENT-709: use a different title.")
        #expect(f.chat.messages.filter { $0.role == .user }.map(\.id) == [f.original])
    }

    @Test func stopKeepsTheReplacementSeparateAndTheOldButtonCannotResendIt() async throws {
        let f = try await Fixture()
        defer { f.chat.stopObserving() }
        f.picker.selectModel(.swiftQwen4)
        #expect(f.chat.model == .gemma4_12b && !f.chat.canRetryAfterError)
        f.picker.selectModel(.minicpm5_15b)
        let stale = try f.retry()
        f.picker.selectModel(.gemma4_12b)
        stale()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 1)
        f.picker.selectModel(.minicpm5_15b)
        let retry = try f.retry()
        let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".txt")
        defer { try? FileManager.default.removeItem(at: url) }
        try "REVISED-992".write(to: url, atomically: true, encoding: .utf8)
        let replacement = "  Read this revision instead.\n"
        f.chat.draft = replacement
        f.chat.attach([url])
        await f.chat.waitForAttachments()
        let chips = f.chat.pendingAttachments
        try #require(chips.count == 1 && f.chat.canSend)
        retry()
        f.chat.stop() // Same actor, before the generation task starts.
        await f.chat.waitUntilIdle()
        retry()
        await f.chat.waitUntilIdle()
        #expect(f.engine.requests.count == 1)
        #expect(f.chat.draft.utf8.elementsEqual(replacement.utf8) && f.chat.pendingAttachments == chips)
        #expect(f.chat.messages.last?.id == f.original)
        f.engine.enqueue(.init(content: "Read the revision."))
        f.chat.send()
        await f.chat.waitUntilIdle()
        retry()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 2)
        let sent = try #require(f.engine.requests.last?.turns.filter { $0.role == .user })
        try #require(sent.count == 2)
        let all = sent.compactMap(\.content).joined()
        #expect(all.components(separatedBy: "ORIGINAL-6412").count == 2)
        #expect(all.components(separatedBy: "REVISED-992").count == 2)
        #expect(sent.last?.content?.contains("ORIGINAL-6412") == false)
        #expect(f.chat.messages.first?.attachments == [f.file])
    }

    @Test(arguments: ["", "OCR-334"])
    func aTextOnlyTargetGetsNoPixelsAndDoesNotEraseTheSavedPicture(_ recognized: String) async throws {
        let f = try await Fixture(imageText: recognized)
        defer { f.chat.stopObserving() }
        try #require(f.engine.requests.first?.turns.last(where: { $0.role == .user })?.images.count == 1)
        f.picker.selectModel(.minicpm5_15b)
        #expect(!f.chat.seesImages)
        let retry = try f.retry()
        f.engine.enqueue(.init(content: "I can only use text."))
        retry()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 2)
        let turn = try #require(f.engine.requests.last?.turns.last(where: { $0.role == .user }))
        #expect(turn.images.isEmpty)
        let text = try #require(turn.content)
        #expect(text.components(separatedBy: "diagram.jpg").count == 2)
        if recognized.isEmpty {
            #expect(text.contains("this model cannot see images"))
        } else {
            #expect(text.components(separatedBy: recognized).count == 2)
        }
        #expect(f.chat.selectedConversation?.orderedMessages.first?.attachments == [f.file])
    }
}
