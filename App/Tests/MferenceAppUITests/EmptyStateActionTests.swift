import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// Issue #10, board 9: Mail without an account and Calendar without access
/// each say what the screen is for and offer one clear action. Showing them
/// asks macOS for nothing.
@Suite(.serialized) @MainActor struct EmptyStateActionTests {
    @Test func mailNotSetUpOffersOpenMail() throws {
        let copy = MailContent.notSetUp
        #expect(copy.title == "Catch up on your mail here")
        #expect(copy.actionTitle == "Open Mail")
        #expect(copy.note?.contains("Add one in Mail first") == true)
        #expect(copy.message.contains("Nothing is sent without you"))
    }

    @Test(arguments: [CalendarWeekModel.Access.notAsked, .blocked, .promptNotShown])
    func calendarWithoutAccessHasOneAction(access: CalendarWeekModel.Access) throws {
        let copy = try #require(CalendarContent.emptyState(access))
        let action = try #require(copy.actionTitle)
        #expect(!action.isEmpty)
        switch access {
        case .notAsked:
            #expect(copy.title == "Ask about your week")
            #expect(action == "Allow Calendar access")
            #expect(copy.note == nil)
            // Review R1-9: the button asks for Calendar only.
            #expect(!copy.message.localizedCaseInsensitiveContains("reminders"))
            #expect(!copy.message.localizedCaseInsensitiveContains("to-do"))
        case .blocked:
            #expect(action == "Open Privacy Settings")
            #expect(copy.note == "If you said no before, macOS won't ask again.")
        case .promptNotShown, .granted:
            #expect(action == "Open Privacy Settings")
        }
    }

    @Test func grantedCalendarHasNoEmptyState() {
        #expect(CalendarContent.emptyState(.granted) == nil)
    }

    /// Showing the states requests nothing: the only request comes from
    /// the person's click, through Mference's reason first. A render runs no
    /// `.task`, so the work the views run on appear (and on coming back to
    /// the app) runs here by hand (review R2-3).
    @Test func showingTheStatesAsksForNothing() async throws {
        let fixedNow = AppleUIFixtures.now
        let service = InMemoryCalendarService(calendarAccess: .notDetermined)
        let calendar = CalendarWeekModel(service: service, store: PlannerStore(url: nil),
                                         defaults: UserDefaults(suiteName: "empty-\(UUID().uuidString)")!,
                                         now: { fixedNow }, syncsAutomatically: false)
        await calendar.load()
        #expect(calendar.access == .notAsked)

        let broker = CountingBroker()
        let mail = MailInboxModel(source: InMemoryMailSource(status: .notFound),
                                  assistant: AppleModelService(primary: ScriptedAssistantTextModel(kind: .appleOnDevice,
                                                                                                   answer: "{}"),
                                                               fallback: nil),
                                  drafter: nil, sender: RecordingMailSender(), broker: broker, mailApp: FixedMailApp())
        await mail.load()
        #expect(mail.status == .notFound)
        let watching = Task { await mail.watch() }
        await mail.appBecameActive()
        for _ in 0..<50 { await Task.yield() }
        watching.cancel()
        await watching.value
        #expect(mail.status == .notFound)

        for scheme in [ColorScheme.light, .dark] {
            try Snapshot.render(RootView(model: ShellModel(selection: .calendar, defaults: nil), chrome: .inline)
                .environment(calendar), name: "04-calendar-no-access", colorScheme: scheme)
            try Snapshot.render(RootView(model: ShellModel(selection: .mail, defaults: nil), chrome: .inline)
                .environment(mail), name: "03-mail-not-set-up", colorScheme: scheme)
        }
        #expect(await service.requests.isEmpty)
        #expect(await broker.requests == 0)
    }
}

/// Counts permission requests; answers like a Mac that was never asked.
actor CountingBroker: PermissionBroker {
    private(set) var requests = 0
    func state(of permission: AppPermission) async -> PermissionState { .notDetermined }
    func request(_ permission: AppPermission) async -> PermissionState {
        requests += 1
        return .denied
    }
    func openSystemSettings(for permission: AppPermission) async {}
}
