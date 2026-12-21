import Foundation
@testable import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct StoreLaunchTests {
    @Test func aBadParentDirectoryIsPreservedAndDoesNotCreateAnEmptySession() throws {
        let parent = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let bytes = Data("Existing data".utf8)
        try bytes.write(to: parent, options: .withoutOverwriting)
        defer { try? FileManager.default.removeItem(at: parent) }
        #expect(throws: (any Error).self) {
            _ = try AppServices.openStore(at: parent.appending(path: "Mference.store"))
        }
        #expect(try Data(contentsOf: parent) == bytes)
    }

    @Test func aMigrationFailureStopsLaunchAndARetryUsesTheSameStore() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: "Mference.store")
        do {
            let original = try AppServices.openStore(at: file)
            original.mainContext.insert(Conversation(title: "Before update", modelRawValue: AppModel.gemma4_12b.rawValue))
            try original.mainContext.save()
        }
        enum Failure: Error { case migration }
        var failed: ModelContainer?
        #expect(throws: Failure.migration) {
            _ = try AppServices.openStore(at: file) { database in
                failed = database
                let chats = try database.mainContext.fetch(FetchDescriptor<Conversation>())
                chats.first?.title = "Partial migration"
                throw Failure.migration
            }
        }
        #expect(failed?.mainContext.hasChanges == false)
        failed = nil
        let reopened = try AppServices.openStore(at: file)
        #expect(reopened.configurations.first?.isStoredInMemoryOnly == false)
        let chats = try reopened.mainContext.fetch(FetchDescriptor<Conversation>())
        #expect(chats.map(\.title) == ["Before update"])
    }
}
