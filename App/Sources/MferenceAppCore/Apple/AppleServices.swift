import CoreGraphics
import Foundation
import SwiftData

/// Every Apple-surface model the app needs, built once at launch: the Scan,
/// Calendar and Mail screens read theirs from the SwiftUI environment, and
/// Settings > Connections reads `connections`. U2's `AppServices` holds one.
@MainActor
public final class AppleServices {
    /// Titles, summaries, event suggestions, scan fields (L12).
    public let assistant: AppleModelService
    public let scan: ScanSession
    public let calendar: CalendarWeekModel
    /// Ask about your week, over `calendar`.
    public let weekAsk: WeekAskModel
    public let mail: MailInboxModel
    public let connections: AppleConnections
    /// Mail for chats. Its source is its own: `AppleMailSource` remembers what
    /// the Mail screen read last. Nil where there is no mail (some tests).
    public let mailTools: MailToolsPlugin?
    /// Full Disk Access as the mail tools ask for it.
    public let mailToolsAccess: MailToolsAccess?

    /// `weekAsk` defaults to one with no model: chips answer, typed
    /// questions say no model can.
    public init(assistant: AppleModelService, scan: ScanSession, calendar: CalendarWeekModel, mail: MailInboxModel,
                connections: AppleConnections, weekAsk: WeekAskModel? = nil,
                mailTools: (source: any MailSource, broker: any PermissionBroker)? = nil, mailToolsReachTheWeb: Bool = true) {
        self.assistant = assistant
        self.scan = scan
        self.calendar = calendar
        self.weekAsk = weekAsk ?? WeekAskModel(calendar: calendar, answerer: WeekAnswerer(picker: .none))
        self.mail = mail
        self.connections = connections
        let access = mailTools.map { MailToolsAccess(broker: $0.broker) }
        mailToolsAccess = access
        self.mailTools = access.flatMap { access in
            mailTools.map {
                mailToolsReachTheWeb ? MailToolsPlugin(source: $0.source, permissions: access)
                    : .local(source: $0.source, permissions: access)
            }
        }
    }

    /// The app's: Vision, EventKit and this Mac's Apple Mail, one calendar
    /// service and one mail source shared by the screens and Connections.
    /// Nothing is read or asked until a screen or Settings needs it.
    public static func live(engine: any EngineServicing, broker: any PermissionBroker, container: ModelContainer,
                            plannerStore: PlannerStore = .live()) -> AppleServices {
        let assistant = AppleModelService.live(engine: engine)
        let calendarService = EventKitService(broker: broker)
        let mailSource = AppleMailSource()
        let calendar = CalendarWeekModel(service: calendarService, store: plannerStore)
        let mail = MailInboxModel(source: mailSource, assistant: assistant,
                                  drafter: MailReplyDrafter(engine: engine),
                                  composeWriter: MailComposeWriter(engine: engine), sender: AppleMailSender(broker: broker),
                                  broker: broker,
                                  onEventSuggested: { [weak calendar] proposal in calendar?.propose(proposal) })
        return AppleServices(assistant: assistant,
                             scan: ScanSession(scanner: VisionScanner(), assistant: assistant,
                                               context: container.mainContext,
                                               onEventSuggested: { [weak calendar] proposal in calendar?.propose(proposal) }),
                             calendar: calendar, mail: mail,
                             connections: AppleConnections(calendar: calendarService, mail: mailSource, broker: broker),
                             weekAsk: WeekAskModel(calendar: calendar, answerer: WeekAnswerer(
                                 picker: WeekModelPicker(engine: engine),
                                 review: { WeekAnswerReview.current() }, log: .live())),
                             mailTools: (AppleMailSource(), broker))
    }

    /// Previews, snapshots and tests: in-memory calendar, mail and planner, a
    /// scanner that reads nothing, Apple's model reported off (the chat model through
    /// `engine`, a fake one in tests), no prompts, no Mail store, no EventKit,
    /// no network.
    public static func preview(engine: any EngineServicing, container: ModelContainer,
                               calendar calendarService: any CalendarServicing = InMemoryCalendarService(
                                   calendarAccess: .notDetermined),
                               mail mailSource: any MailSource = InMemoryMailSource(),
                               defaults: UserDefaults = .standard) -> AppleServices {
        let broker = PreviewPermissionBroker()
        let assistant = AppleModelService(
            primary: ScriptedAssistantTextModel(kind: .appleOnDevice,
                                                availability: .unavailable(reason: "Apple's on-device model is off in previews."),
                                                answer: ""),
            fallback: EngineTextModel(engine: engine))
        let calendar = CalendarWeekModel(service: calendarService, store: PlannerStore(url: nil), defaults: defaults)
        let mail = MailInboxModel(source: mailSource, assistant: assistant,
                                  drafter: MailReplyDrafter(engine: engine),
                                  composeWriter: MailComposeWriter(engine: engine), sender: RecordingMailSender(),
                                  broker: broker, mailApp: FixedMailApp(),
                                  onEventSuggested: { [weak calendar] proposal in calendar?.propose(proposal) })
        return AppleServices(assistant: assistant,
                             scan: ScanSession(scanner: PreviewScanner(), assistant: assistant,
                                               context: container.mainContext,
                                               imageDirectory: URL.temporaryDirectory.appending(path: "mference-preview-scans"),
                                               onEventSuggested: { [weak calendar] proposal in calendar?.propose(proposal) },
                                               openFile: { _ in }),
                             calendar: calendar, mail: mail,
                             connections: AppleConnections(calendar: calendarService, mail: mailSource, broker: broker),
                             weekAsk: WeekAskModel(calendar: calendar, answerer: WeekAnswerer(picker: WeekModelPicker(engine: engine))),
                             mailTools: (mailSource, broker), mailToolsReachTheWeb: false)
    }
}

/// Reads nothing: previews show Scan's empty and failed states only.
public struct PreviewScanner: DocumentRecognizing {
    public init() {}
    public func recognize(imageAt url: URL) async throws -> ScanReading { throw ScanError.noTextFound }
    public func recognize(image: CGImage) async throws -> ScanReading { throw ScanError.noTextFound }
}
