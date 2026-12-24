import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct PersonalMemorySettingsTests {
    @Test func aCorrectionMustFitAsASingleFact() throws {
        let store = MemoryStore(container: try AppModelContainer.inMemory())
        let list = LiveMemoryListModel(store: store)
        let limit = String(repeating: "a", count: ChatMemoryPrompt.maxCharacters - 2)
        #expect(SettingsView.save(.new, text: limit + "x", in: list) != nil)
        #expect(list.memories.isEmpty)
        #expect(SettingsView.save(.new, text: limit, in: list) == nil)
        let first = try #require(list.memories.first)
        #expect(SettingsView.save(.existing(first), text: limit + "x", in: list) != nil)
        #expect(try store.enabledFacts() == [limit])
    }

    @Test func editingShowsTheSavedTitleAndForgettingKeepsTheSource() throws {
        let container = try AppModelContainer.inMemory()
        let store = MemoryStore(container: container)
        let chats = ConversationStore(container: container)
        let chat = Conversation(title: "Cedar renewal")
        store.context.insert(chat)
        try store.context.save()
        try store.learn("Use $150", from: .chat(id: chat.id))
        try chats.update(chat) { $0.title = "Q1 renewals" }
        let list = LiveMemoryListModel(store: store)
        let first = try #require(list.memories.first)
        #expect(first.source.contains("Cedar renewal"))
        #expect(!first.source.contains("Q1 renewals"))
        #expect(SettingsView.save(.existing(first), text: "Use $120", in: list) == nil)
        let edited = try #require(list.memories.first)
        #expect(edited.source == first.source)
        #expect(edited.text == "Use $120")
        #expect(SettingsView.save(.existing(first), text: "Stale correction", in: list) != nil)
        #expect(try store.enabledFacts() == ["Use $120"])
        SettingsView.confirmDelete(edited, in: list)
        #expect(list.memories.isEmpty)
        #expect(try chats.conversation(id: chat.id)?.title == "Q1 renewals")
    }

    @Test func conflictKeepsTheEditorOpenAndAPrivateSourceCannotBeResaved() throws {
        let container = try AppModelContainer.inMemory()
        let store = MemoryStore(container: container)
        let chats = ConversationStore(container: container)
        let chat = try chats.createConversation(model: .gemma4_12b)
        try store.learn("Old amount", from: .chat(id: chat.id))
        try store.add("Existing amount")
        let list = LiveMemoryListModel(store: store)
        let target = try #require(list.memories.first { $0.text == "Old amount" })
        #expect(SettingsView.save(.existing(target), text: "Existing amount", in: list) != nil)
        #expect(list.memories.count == 2)
        try chats.update(chat) { $0.isPrivate = true }
        list.reload()
        #expect(list.memories.map(\.text) == ["Existing amount"])
        #expect(SettingsView.save(.existing(target), text: "Private correction", in: list) != nil)
        #expect(try store.enabledFacts() == ["Existing amount"])
    }
}
