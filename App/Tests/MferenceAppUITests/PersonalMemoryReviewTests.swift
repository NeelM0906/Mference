import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import SwiftUI
import Testing

@MainActor
@Suite struct PersonalMemoryReviewTests {
    @Test func reviewCorrectPauseForgetAndMakeSourcePrivate() throws {
        let container = try AppModelContainer.inMemory()
        let chats = ConversationStore(container: container)
        let memory = MemoryStore(container: container)
        let chat = try chats.createConversation(model: .gemma4_12b)
        try chats.update(chat) { $0.title = "Cedar renewal" }
        let price = try chats.append(to: chat, role: .user, content: "Use $150 per seat for Cedar.")
        let style = try chats.append(to: chat, role: .user, content: "Keep renewal replies brief.")
        for item in ChatMessageItem.items(from: [price, style]) {
            let result = try memory.remember(item, in: chat.id, text: item.content)
            try #require(result == .saved)
        }
        try chats.update(chat) { $0.title = "Renewal archive" }
        let list = LiveMemoryListModel(store: memory)
        let settings = SettingsView(memory: list, pane: .memory)
        let size = CGSize(width: 1060, height: 590)
        let original = try #require(list.memories.first { $0.text == price.content })
        #expect(original.isEnabled)
        #expect(original.source.contains("Cedar renewal"))
        #expect(!original.source.contains(chat.title))
        try HarnessSnapshotTests.render(settings, name: "Memory-provenance", size: size)

        let target = MemoryEditTarget.existing(original)
        let editor = MemoryEditor(target: target) { text in
            SettingsView.save(target, text: text, in: list)
        }
        try HarnessSnapshotTests.render(editor, name: "Memory-correction", size: CGSize(width: 530, height: 370))
        let corrected = "Use $120 per seat for Cedar."
        let error = editor.onSave(corrected)
        try #require(error == nil)
        #expect(price.content == "Use $150 per seat for Cedar.")
        #expect(chats.rememberedFacts().contains(corrected))
        #expect(!chats.rememberedFacts().contains(price.content))
        let saved = try #require(try memory.items().first { $0.id == original.id })
        #expect(saved.sourceID == price.id)

        list.setEnabled(original.id, false)
        let paused = try #require(list.memories.first { $0.id == original.id })
        #expect(!paused.isEnabled)
        #expect(paused.text == corrected)
        #expect(paused.source == original.source)
        #expect(chats.rememberedFacts() == [style.content])
        try HarnessSnapshotTests.render(settings, name: "Memory-paused-dark", size: size, colorScheme: .dark)

        SettingsView.confirmDelete(paused, in: list)
        #expect(list.memories.map(\.text) == [style.content])
        #expect(chat.messages.count == 2)
        try HarnessSnapshotTests.render(settings, name: "Memory-forgotten", size: size)

        try chats.update(chat) { $0.isPrivate = true }
        list.reload()
        #expect(list.lastError == nil)
        #expect(list.memories.isEmpty)
        #expect(chats.rememberedFacts().isEmpty)
        #expect(try container.mainContext.fetchCount(FetchDescriptor<MemoryItem>()) == 0)
        try HarnessSnapshotTests.render(settings, name: "Memory-private", size: size)
    }
}
