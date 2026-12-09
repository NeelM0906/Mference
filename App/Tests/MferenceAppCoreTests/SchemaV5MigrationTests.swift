import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

/// Schema V5 (V4 plus `Conversation.recordJSON`, optional): a store written
/// with V4 opens with V5, its chats and notes unchanged and the new field nil.
@MainActor
@Suite struct SchemaV5MigrationTests {
    @Test func aChatAndANoteInAVersion4StoreSurviveVersion5() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "schema-v4-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "Mference.store")

        let chatID = UUID()
        let calls = Data("[{\"id\":\"c1\"}]".utf8)
        do {
            let v4 = Schema(versionedSchema: MferenceSchemaV4.self)
            let container = try ModelContainer(for: v4, configurations: ModelConfiguration(schema: v4, url: url))
            let context = container.mainContext
            let chat = MferenceSchemaV3.Conversation(id: chatID, title: "Desk deals", webEnabled: true,
                                                     isPinned: true)
            context.insert(chat)
            let question = MferenceSchemaV3.StoredMessage(index: 0, role: .user, content: "Best desk?")
            let answer = MferenceSchemaV3.StoredMessage(index: 1, role: .assistant, content: "The Duo [1].",
                                                        modelRawValue: AppModel.quick.rawValue)
            answer.toolCallsJSON = calls
            answer.promptTokens = 120
            context.insert(question)
            context.insert(answer)
            question.conversation = chat
            answer.conversation = chat
            let recording = MferenceSchemaV4.NoteRecording(sourceFileName: "memo.m4a")
            recording.summaryKindRawValue = "memo"
            context.insert(recording)
            try context.save()
        }

        let container = try AppModelContainer.make(at: url)
        let context = container.mainContext
        let chat = try #require(try context.fetch(FetchDescriptor<Conversation>()).first)
        #expect(chat.id == chatID && chat.title == "Desk deals" && chat.webEnabled && chat.isPinned)
        #expect(chat.recordJSON == nil)
        let messages = chat.messages.sorted { $0.index < $1.index }
        #expect(messages.map(\.content) == ["Best desk?", "The Duo [1]."])
        #expect(messages.last?.toolCallsJSON == calls && messages.last?.promptTokens == 120)
        let recording = try #require(try context.fetch(FetchDescriptor<NoteRecording>()).first)
        #expect(recording.summaryKindRawValue == "memo")

        // The new field saves and reads back.
        chat.recordJSON = Data("{}".utf8)
        try context.save()
        let reread = try ModelContext(container).fetch(FetchDescriptor<Conversation>()).first
        #expect(reread?.recordJSON == Data("{}".utf8))
    }
}
