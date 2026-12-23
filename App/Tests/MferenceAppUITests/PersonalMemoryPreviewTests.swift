import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct PersonalMemoryPreviewTests {
    @Test func theFullListDeterminesWhichEnabledRowsFitInANewChat() throws {
        let container = try AppModelContainer.inMemory()
        let memory = MemoryStore(container: container)
        let chats = ConversationStore(container: container)
        let source = try chats.createConversation(model: .gemma4_12b)
        try chats.update(source) { $0.title = "Cedar renewal" }
        let row = try chats.append(to: source, role: .user, content: "Use the renewal rate.")
        let first = Date(timeIntervalSince1970: 1_800_000_000)
        try memory.learn(row.content, from: .message(id: row.id), now: first)
        for index in 1...ChatMemoryPrompt.maxFacts {
            try memory.add("Preference [\(index)]", now: first.addingTimeInterval(Double(index)))
        }
        let list = LiveMemoryListModel(store: memory)
        let newest = try #require(list.memories.first)
        let oldest = try #require(list.memories.last)
        try #require(oldest.source.contains("Cedar renewal") && oldest.isEnabled)
        let preview = PersonalMemoryPreview(memories: list.memories)
        let prompt = try #require(ChatMemoryPrompt.text(facts: chats.rememberedFacts()))
        #expect(prompt.contains(newest.text) && !prompt.contains(oldest.text))
        #expect(preview.summary == "50 of 51 enabled memories fit in a new chat.")
        #expect(preview.subtitle(for: newest) == newest.source + " · Enabled · Fits in a new chat")
        #expect(preview.subtitle(for: oldest) == oldest.source + " · Enabled · Outside the chat limit")

        list.setEnabled(newest.id, false)
        let paused = try #require(list.memories.first { $0.id == newest.id })
        let updated = PersonalMemoryPreview(memories: list.memories)
        let next = try #require(ChatMemoryPrompt.text(facts: chats.rememberedFacts()))
        #expect(next.contains(oldest.text) && !next.contains(newest.text))
        #expect(updated.summary == nil)
        #expect(updated.subtitle(for: paused) == newest.source + " · Paused")
        #expect(updated.subtitle(for: oldest) == oldest.source + " · Enabled")
    }

    @Test func aLongMemoryCanBeSkippedWhileAShorterOneStillFits() throws {
        let source = "Added by you"
        let short = MemoryEntry(id: UUID(), text: "Tea", source: source)
        let long = MemoryEntry(id: UUID(), text: "Tea without milk", source: source)
        // One bullet, its newline, and the second bullet consume five characters.
        let fill = String(repeating: "é", count: ChatMemoryPrompt.maxCharacters - short.text.count - 5)
        let first = MemoryEntry(id: UUID(), text: fill, source: source)
        let entries = [first, long, short]
        let facts = entries.map(\.text)
        let selected = ChatMemoryPrompt.selection(facts: facts)
        let prompt = try #require(ChatMemoryPrompt.text(facts: facts))
        #expect(selected.text == prompt)
        #expect(selected.indices == [0, 2])
        #expect(prompt.hasSuffix("- " + fill + "\n- Tea"))
        let preview = PersonalMemoryPreview(memories: entries)
        #expect(preview.summary == "2 of 3 enabled memories fit in a new chat.")
        #expect(preview.subtitle(for: long) == "Added by you · Enabled · Outside the chat limit")
        #expect(preview.subtitle(for: short) == "Added by you · Enabled · Fits in a new chat")
    }

    @Test func aLegacyOversizedEntryStaysVisibleAndCanBePaused() {
        var entry = MemoryEntry(id: UUID(), text: String(repeating: "a", count: ChatMemoryPrompt.maxCharacters),
                                source: "From chat")
        #expect(ChatMemoryPrompt.text(facts: [entry.text]) == nil)
        let preview = PersonalMemoryPreview(memories: [entry])
        #expect(preview.summary == "This enabled memory exceeds the limit for a new chat.")
        #expect(preview.subtitle(for: entry) == "From chat · Enabled · Outside the chat limit")
        entry.isEnabled = false
        let paused = PersonalMemoryPreview(memories: [entry])
        #expect(paused.summary == nil)
        #expect(paused.subtitle(for: entry) == "From chat · Paused")
    }

    @Test func identicalFactsAtTheLimitKeepTheirOwnSourceAndID() throws {
        let entries = (0...ChatMemoryPrompt.maxFacts).map {
            MemoryEntry(id: UUID(), text: "Same preference", source: "Source \($0)")
        }
        let facts = entries.map(\.text)
        let selected = ChatMemoryPrompt.selection(facts: facts)
        #expect(selected.indices == Array(0..<ChatMemoryPrompt.maxFacts))
        let text = try #require(selected.text)
        #expect(text == ChatMemoryPrompt.text(facts: facts))
        #expect(text.split(separator: "\n").dropFirst().count == ChatMemoryPrompt.maxFacts)
        let preview = PersonalMemoryPreview(memories: entries)
        let lastIncluded = entries[ChatMemoryPrompt.maxFacts - 1]
        let omitted = entries[ChatMemoryPrompt.maxFacts]
        #expect(lastIncluded.id != omitted.id)
        #expect(preview.subtitle(for: lastIncluded) == lastIncluded.source + " · Enabled · Fits in a new chat")
        #expect(preview.subtitle(for: omitted) == omitted.source + " · Enabled · Outside the chat limit")
    }
}
