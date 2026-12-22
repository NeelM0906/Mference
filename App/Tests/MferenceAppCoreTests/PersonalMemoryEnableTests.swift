import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct PersonalMemoryEnableTests {
    private enum Failure: Error { case write }

    @Test func aFailedEnableOrManualReAddLeavesThePauseAndUnrelatedDraftIntact() throws {
        let container = try AppModelContainer.inMemory()
        let store = MemoryStore(container: container)
        let fact = try #require(try store.add("Short replies"))
        let paused = Date(timeIntervalSince1970: 42)
        try store.setEnabled(fact, false, now: paused)
        let pending = Conversation(title: "Unsaved draft")
        store.context.insert(pending)
        let failing = MemoryStore(context: store.context, saveEnabled: { _ in throw Failure.write })
        #expect(throws: Failure.write) { try failing.setEnabled(fact, true) }
        #expect(!fact.isEnabled)
        #expect(fact.updatedAt == paused)
        #expect(throws: Failure.write) { _ = try failing.add("short replies") }
        #expect(!fact.isEnabled)
        #expect(fact.updatedAt == paused)
        #expect(try store.enabledFacts().isEmpty)
        #expect(pending.modelContext === store.context)
        #expect(store.context.hasChanges)
        try store.context.save()
        let reopened = MemoryStore(context: ModelContext(container))
        #expect(try reopened.enabledFacts().isEmpty)
        #expect(try reopened.items().first?.updatedAt == paused)
        #expect(try reopened.context.fetchCount(FetchDescriptor<Conversation>()) == 1)
    }
}
