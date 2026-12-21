import Foundation
import MferenceAppCore
@testable import MferenceMac
import Testing

@MainActor
@Suite struct StoreRecoveryTests {
    @Test func aFailedOpenHasNoRuntimeForChatMenusOrHotkeys() {
        var attempts = 0
        let runtime = AppRuntime.launch(mode: .live) {
            attempts += 1
            throw NSError(domain: "/Users/example/private-record", code: 1)
        }
        #expect(attempts == 1)
        #expect(runtime == nil)
        let notice = StoreRecoveryView.title + " " + StoreRecoveryView.detail
        #expect(notice.contains("chats") && notice.contains("notes"))
        #expect(notice.contains("Quit") && notice.contains("reopen"))
        #expect(!notice.contains("private-record") && !notice.contains("/Users/"))
    }

    @Test func aWorkingStoreKeepsOneRuntime() async {
        let services = AppServices.preview()
        let preview = AppRuntime(services: services, web: WebAnswers(settings: services.settings,
            runtime: nil, legacyStore: InMemorySettingsStore()))
        let runtime = AppRuntime.launch(mode: .live) { preview }
        #expect(runtime === preview)
        await preview.shutdown()
    }
}
