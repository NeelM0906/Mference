import Foundation
@testable import MferenceAppCore
import Testing

/// An unchanged engine cannot tell these requests apart from their text.
@MainActor
@Suite struct PrivatePrefixDispatchTests {
    @Test(arguments: AppModel.engineModels)
    func identicalPrivateRequestsCarryDistinctOwners(_ model: AppModel) async throws {
        let service = ScriptedEngineService()
        let (chat, _) = try ChatPipelineTests.viewModel(service)
        chat.now = { ChatRecordTests.day1 }
        let first = try chat.store.createConversation(model: model, isPrivate: true)
        let second = try chat.store.createConversation(model: model, isPrivate: true)
        try #require(first.id != second.id)
        for id in [first.id, second.id] {
            chat.select(id)
            try #require(chat.isPrivate && chat.model == model)
            await ChatPipelineTests.ask(chat, "How do leaves change color?")
            try #require(chat.errorMessage == nil)
        }
        let requests = service.requests
        try #require(requests.count == 2)
        let a = requests[0], b = requests[1]
        #expect(a.model == model && b.model == model)
        #expect(a.turns == b.turns)
        #expect(a.options.tools == b.options.tools)
        #expect(a.options.documentTicket == nil && b.options.documentTicket == nil)
        #expect(a.options.qwenPagingScope == nil && b.options.qwenPagingScope == nil)
        #expect(a.options != b.options, "The resident engine needs the Private chat boundary outside the prompt.")
    }
}
