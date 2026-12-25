#if DEBUG
import Foundation
import SwiftData

/// `harness.json`: which models are installed, the Apple surfaces' data, and
/// the settings the harness starts with. Every key is optional.
public struct UIHarnessSettings: Decodable, Sendable {
    public struct Model: Decodable, Sendable {
        public enum State: String, Decodable, Sendable { case ready, notInstalled }

        public var model: AppModel
        public var state: State
        /// For `notInstalled`: the reason the picker and library show.
        public var reason: String?
        /// The install is there but fails to load with this message.
        public var loadError: String?
        /// A chat on this model first loads it for this many seconds.
        public var loadSeconds: Double?

        enum CodingKeys: String, CodingKey { case model, state, reason, loadError, loadSeconds }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            model = try container.decode(AppModel.self, forKey: .model)
            guard model.isCurrent else {
                throw DecodingError.dataCorruptedError(forKey: .model, in: container,
                                                       debugDescription: "Choose a current Mference model")
            }
            state = try container.decodeIfPresent(State.self, forKey: .state) ?? .ready
            reason = try container.decodeIfPresent(String.self, forKey: .reason)
            loadError = try container.decodeIfPresent(String.self, forKey: .loadError)
            loadSeconds = try container.decodeIfPresent(Double.self, forKey: .loadSeconds)
            if let loadSeconds, loadSeconds < 0 || !(loadSeconds * 1_000 < Double(Int.max)) {
                throw DecodingError.dataCorruptedError(forKey: .loadSeconds, in: container,
                                                       debugDescription: "Expected a nonnegative load duration")
            }
        }
    }

    public enum CalendarData: String, Decodable, Sendable { case filled, empty, noAccess }
    /// `notSetUp`: no account in the Mail app on this Mac.
    public enum MailData: String, Decodable, Sendable { case filled, empty, needsFullDiskAccess, notSetUp }

    /// Missing means the standard Gemma install. An empty list means no models.
    public var models: [Model]?
    public var defaultModel: AppModel?
    public var calendar: CalendarData
    public var mail: MailData
    /// False shows first run at launch.
    public var firstRunDone: Bool
    /// Settings > Privacy > Web search (the person's consent).
    public var webSearchEnabled: Bool
    /// The Find folder, relative to the fixture directory; Find is off without one.
    public var findFolder: String?
    /// The Mac's memory as the model library's fit check sees it.
    public var physicalMemoryGB: Int?

    public init() {
        calendar = .filled
        mail = .filled
        firstRunDone = true
        webSearchEnabled = true
    }

    enum CodingKeys: String, CodingKey {
        case models, defaultModel, calendar, mail, firstRunDone, webSearchEnabled, findFolder, physicalMemoryGB
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        models = try container.decodeIfPresent([Model].self, forKey: .models)
        defaultModel = try container.decodeIfPresent(AppModel.self, forKey: .defaultModel)
        if let models, Set(models.map(\.model)).count != models.count {
            throw DecodingError.dataCorruptedError(forKey: .models, in: container,
                                                   debugDescription: "Each model may appear only once")
        }
        if let defaultModel, !defaultModel.isCurrent {
            throw DecodingError.dataCorruptedError(forKey: .defaultModel, in: container,
                                                   debugDescription: "Choose a current Mference model")
        }
        calendar = try container.decodeIfPresent(CalendarData.self, forKey: .calendar) ?? .filled
        mail = try container.decodeIfPresent(MailData.self, forKey: .mail) ?? .filled
        firstRunDone = try container.decodeIfPresent(Bool.self, forKey: .firstRunDone) ?? true
        webSearchEnabled = try container.decodeIfPresent(Bool.self, forKey: .webSearchEnabled) ?? true
        findFolder = try container.decodeIfPresent(String.self, forKey: .findFolder)
        physicalMemoryGB = try container.decodeIfPresent(Int.self, forKey: .physicalMemoryGB)
        if let physicalMemoryGB, !(1...4_096).contains(physicalMemoryGB) {
            throw DecodingError.dataCorruptedError(forKey: .physicalMemoryGB, in: container,
                                                   debugDescription: "must be between 1 and 4096")
        }
    }

    var memoryFit: MemoryFit {
        MemoryFit(physicalMemory: physicalMemoryGB.map { UInt64($0) << 30 } ?? AppServices.fakePhysicalMemory)
    }

    /// The picker's rows and the loads that fail.
    func engineOptions() -> (options: [ModelOption], loadFailures: [AppModel: String]) {
        var failures: [AppModel: String] = [:]
        let options = AppModel.engineModels.map { model -> ModelOption in
            if let reason = memoryFit.notOfferedReason(model) {
                return ModelOption(model: model, availability: .notInstalled(reason: reason), isMemoryLimited: true)
            }
            if models == nil && model == .gemma4_12b { return Self.ready(model) }
            guard let entry = models?.first(where: { $0.model == model }) else {
                return ModelOption(model: model, availability: .notInstalled(reason: "Not installed."))
            }
            if let loadError = entry.loadError { failures[model] = loadError }
            switch entry.state {
            case .ready: return Self.ready(model)
            case .notInstalled:
                return ModelOption(model: model, availability: .notInstalled(reason: entry.reason ?? "Not installed."))
            }
        }
        return (options, failures)
    }

    /// How long each model takes to load (`loadSeconds`).
    func loadDelays() -> [AppModel: Duration] {
        var delays: [AppModel: Duration] = [:]
        for entry in models ?? [] {
            if let seconds = entry.loadSeconds, seconds > 0 { delays[entry.model] = .milliseconds(Int(seconds * 1_000)) }
        }
        return delays
    }

    static func ready(_ model: AppModel) -> ModelOption {
        let directory = URL(filePath: "/nonexistent/mference-ui-harness")
        let image = DownloadSource.imageUnderstanding[model]
        return ModelOption(model: model, availability: .ready, sizeBytes: AppServices.previewSize(model),
                           contextLength: 32_768, location: directory.appending(path: model.modelID),
                           seesImages: image != nil, imageUnderstandingBytes: image?.sizeBytes ?? 0,
                           imageUnderstandingLocation: image.map { directory.appending(path: $0.localFileName) })
    }
}

/// `recordings.json`: Notes' typed notes and recordings with transcripts.
public struct UIHarnessNotes: Decodable, Sendable {
    public struct TypedNote: Decodable, Sendable {
        public var title: String
        public var paragraphs: [String]
        public var minutesAgo: Double?
    }

    public struct Recording: Decodable, Sendable {
        public struct Speaker: Decodable, Sendable {
            public var id: String
            public var name: String
        }

        public struct Segment: Decodable, Sendable {
            public var speaker: String
            public var start: TimeInterval
            public var end: TimeInterval
            public var text: String
        }

        public var title: String
        /// `meeting` (Record meeting) or `file` (a transcribed audio file).
        public var kind: NoteKind
        public var minutesAgo: Double?
        public var sourceFileName: String?
        public var languageCode: String?
        public var speakers: [Speaker]
        public var segments: [Segment]
        /// Written summary sections; nil leaves the note unsummarized.
        public var summary: MeetingSections?
    }

    public var notes: [TypedNote]
    public var recordings: [Recording]

    enum CodingKeys: String, CodingKey { case notes, recordings }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        notes = try container.decodeIfPresent([TypedNote].self, forKey: .notes) ?? []
        recordings = try container.decodeIfPresent([Recording].self, forKey: .recordings) ?? []
        for recording in recordings {
            guard recording.kind != .note else {
                throw DecodingError.dataCorrupted(.init(codingPath: container.codingPath,
                                                        debugDescription: "\(recording.title): kind must be meeting or file"))
            }
            let ids = Set(recording.speakers.map(\.id))
            if let stray = recording.segments.first(where: { !ids.contains($0.speaker) }) {
                throw DecodingError.dataCorrupted(.init(
                    codingPath: container.codingPath,
                    debugDescription: "\(recording.title): segment speaker \(stray.speaker) is not in speakers"))
            }
        }
    }
}

/// Everything a fixture directory holds, read once at launch.
public struct UIHarnessFixture: Sendable {
    public var directory: URL
    public var settings: UIHarnessSettings
    public var script: UIHarnessScript
    public var web: UIHarnessWeb
    public var notes: UIHarnessNotes?

    /// Reads `harness.json`, `chat.json`, `web.json` and `recordings.json`;
    /// each may be absent. Throws on a file that does not decode.
    public static func load(from directory: URL) throws -> UIHarnessFixture {
        if directory == UIHarness.blankFixture {
            throw UIHarness.FixtureError(file: UIHarness.environmentVariable, reason: "is set but empty")
        }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            throw UIHarness.FixtureError(file: directory.path, reason: "is not a directory")
        }
        let settings = try UIHarness.decode(UIHarnessSettings.self, "harness.json", in: directory) ?? UIHarnessSettings()
        if let folder = settings.findFolder {
            var isFolder: ObjCBool = false
            let root = directory.resolvingSymlinksInPath().path
            let url = directory.appending(path: folder, directoryHint: .isDirectory).standardizedFileURL
                .resolvingSymlinksInPath()
            guard url.path.hasPrefix(root + "/") else {
                throw UIHarness.FixtureError(file: "harness.json", reason: "findFolder \(folder) is outside the fixture")
            }
            guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isFolder), isFolder.boolValue else {
                throw UIHarness.FixtureError(file: "harness.json", reason: "findFolder \(folder) is not a folder")
            }
        }
        return UIHarnessFixture(
            directory: directory, settings: settings,
            script: try UIHarness.decode(UIHarnessScript.self, "chat.json", in: directory) ?? UIHarnessScript(),
            web: try UIHarness.decode(UIHarnessWeb.self, "web.json", in: directory) ?? UIHarnessWeb(),
            notes: try UIHarness.decode(UIHarnessNotes.self, "recordings.json", in: directory))
    }

    public var findRoot: URL? {
        settings.findFolder.map { directory.appending(path: $0, directoryHint: .isDirectory).standardizedFileURL }
    }
}

/// What the app runtime needs from the harness: the services and the chat's
/// web provider.
public struct UIHarnessRuntime {
    public let services: AppServices
    public let web: UIHarnessWebAnswers
    public let memoryFit: MemoryFit
}

extension AppServices {
    /// The UI harness (debug builds only): the real services' shapes over
    /// fakes. A `ScriptedEngineService` answers from `chat.json`; stores and
    /// settings are in memory; Find reads the fixture's folder with the
    /// hashing embedder; Mail and Calendar are in memory; speech, downloads
    /// and installs never run. Nothing loads a model or reaches the network.
    /// `defaults` holds the screens' own preferences (Calendar's view mode,
    /// Reminders sync): the checkout's harness suite, never the bundle's
    /// shared domain.
    public static func uiHarness(fixture: UIHarnessFixture, now: Date = .now,
                                 defaults: UserDefaults = UIHarness.defaults(
                                     environment: ProcessInfo.processInfo.environment)) throws -> UIHarnessRuntime {
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.hasCompletedFirstRun = fixture.settings.firstRunDone
        settings.webSearchEnabled = fixture.settings.webSearchEnabled
        if let model = fixture.settings.defaultModel { settings.defaultModel = model }

        let (options, loadFailures) = fixture.settings.engineOptions()
        let script = fixture.script
        let engine = ScriptedEngineService(options: options, loadFailures: loadFailures,
                                           loadDelays: fixture.settings.loadDelays(), recordsRequests: false,
                                           chooser: { script.reply(for: $0, tools: Set($1.tools.map(\.name))) })
        let policy = DownloadManager.Policy(memoryFit: fixture.settings.memoryFit)
        let scratch = FileManager.default.temporaryDirectory.appending(path: "mference-ui-harness-\(getpid())")
        // Downloads that can never reach the network (no host allowed), and
        // installs that fail at once.
        let downloads = DownloadManager(destination: scratch.appending(path: "downloads"), allowedHosts: [],
                                        policy: policy)
        let imageDownloads = DownloadManager(destination: scratch.appending(path: "downloads"),
                                             sources: DownloadSource.imageUnderstanding, allowedHosts: [], policy: policy)
        let installs = NativeInstallManager(
            destination: scratch.appending(path: "installs"),
            sources: NativeInstallSource.product, installer: UnavailableNativeInstaller(),
            policy: policy)
        let container = try AppModelContainer.inMemory()

        let calendar = InMemoryCalendarService(
            events: fixture.settings.calendar == .filled ? UIHarnessSamples.events(around: now) : [],
            calendarAccess: fixture.settings.calendar == .noAccess ? .notDetermined : .granted,
            grantOnRequest: false)
        let mail: InMemoryMailSource = switch fixture.settings.mail {
        case .filled: InMemoryMailSource(messages: UIHarnessSamples.messages(before: now),
                                         bodies: UIHarnessSamples.bodies, accounts: UIHarnessSamples.accounts)
        case .empty: InMemoryMailSource(accounts: UIHarnessSamples.accounts)
        case .needsFullDiskAccess: InMemoryMailSource(status: .needsFullDiskAccess)
        case .notSetUp: InMemoryMailSource(status: .notFound)
        }

        let findSettings = FindSettings(store: InMemorySettingsStore())
        if let root = fixture.findRoot {
            findSettings.roots = [root]
            findSettings.enabled = true
        }
        let services = AppServices(engine: engine, settings: settings,
                                   permissions: FakePermissionBroker(),
                                   modelContainer: container,
                                   downloads: downloads, imageDownloads: imageDownloads, installs: installs,
                                   apple: AppleServices.preview(engine: engine, container: container,
                                                                calendar: calendar, mail: mail, defaults: defaults),
                                   speech: FakeSpeechService(),
                                   noteAttachments: .temporary(),
                                   find: FindService.preview(settings: findSettings),
                                   skills: .offered(store: settings.store, folder: scratch.appending(path: "skills")))
        if let notes = fixture.notes { try seed(notes, into: services.notes, now: now) }
        return UIHarnessRuntime(services: services, web: UIHarnessWebAnswers(settings: settings, web: fixture.web),
                                memoryFit: policy.memoryFit)
    }

    /// Writes the fixture's notes and recordings into the (in-memory) store.
    static func seed(_ fixture: UIHarnessNotes, into store: NoteStore, now: Date) throws {
        for note in fixture.notes {
            let date = now.addingTimeInterval(-(note.minutesAgo ?? 60) * 60)
            let created = try store.createNote(kind: .note, now: date)
            let document = NoteDocument(blocks: [.heading(level: .title, runs: [TextRun(note.title)])]
                + note.paragraphs.map { .paragraph(runs: [TextRun($0)]) })
            try store.save(document, to: created, now: date)
        }
        for entry in fixture.recordings {
            let started = now.addingTimeInterval(-(entry.minutesAgo ?? 120) * 60)
            let duration = entry.segments.map(\.end).max() ?? 0
            let note = try store.createNote(kind: entry.kind, title: entry.title,
                                            now: started.addingTimeInterval(duration))
            let recording = NoteRecording(startedAt: started, audioKept: false, sourceFileName: entry.sourceFileName)
            recording.duration = duration
            recording.endedAt = started.addingTimeInterval(duration)
            recording.languageCode = entry.languageCode ?? "en"
            let track: TrackKind = entry.kind == .file ? .file : .call
            recording.speakers = entry.speakers.enumerated().map { index, speaker in
                SpeakerInfo(id: speaker.id, name: speaker.name, colorIndex: index)
            }
            recording.segments = entry.segments.map { segment in
                TranscriptSegment(track: track, start: segment.start, end: segment.end, speakerID: segment.speaker,
                                  text: segment.text, isFinal: true, languageCode: recording.languageCode)
            }
            recording.transcriptionState = .done
            recording.summaryState = entry.summary == nil ? .none : .written
            store.context.insert(recording)
            note.recording = recording
            try store.context.save()
            if let summary = entry.summary { try store.replaceMeetingSections(summary, in: note.id) }
            store.transcriptDidChange(in: note.id)
        }
    }
}

/// The built-in Mail and Calendar data of `"mail": "filled"` and
/// `"calendar": "filled"`. Placeholder people and companies.
enum UIHarnessSamples {
    static let accounts = [MailAccount(id: "harness-work", name: "Work", address: "sam@northwind.example")]

    static func messages(before now: Date) -> [MailMessageSummary] {
        let inbox = MailboxRef(url: "imap://harness-work/INBOX")
        let rows: [(String, String, String, String, Double, Bool)] = [
            ("Priya Raman", "priya@northwind.example", "Q1 budget review moved to Thursday",
             "Can we move the budget review to Thursday at 2? Finance needs the numbers by Wednesday night.", 0.4, false),
            ("Leo Marsh", "leo@fabrikam.example", "Lease renewal for unit 4B",
             "Attached is the renewal offer. Rent goes up 3% from March; reply by the 20th if you want to renew.", 2, false),
            ("Calendar", "calendar@northwind.example", "Invitation: Design crit, Friday 10:00",
             "Design crit for the onboarding flow. Room 3 or the usual video link.", 5, true),
            ("Ana Ortiz", "ana@contoso.example", "Re: Porto trip",
             "Flights are booked. I found two flats near Bolhão; which do you prefer?", 26, true),
            ("Northwind HR", "hr@northwind.example", "Updated PTO policy",
             "The handbook now gives 25 days of paid time off. Carry-over is capped at 5 days.", 50, true),
            ("Tailspin Bank", "noreply@tailspin.example", "Your statement is ready",
             "Your November statement is available in online banking.", 80, true),
        ]
        return rows.enumerated().map { index, row in
            MailMessageSummary(rowID: Int64(index + 1), messageID: "harness-\(index + 1)@example",
                               senderName: row.0, senderAddress: row.1, subject: row.2, snippet: row.3,
                               date: now.addingTimeInterval(-row.4 * 3_600), isRead: row.5, mailbox: inbox,
                               recipients: [MailParticipant(name: "Sam Lee", address: "sam@northwind.example")])
        }
    }

    static let bodies: [String: MailBody] = [
        "harness-1@example": MailBody(text: """
            Hi Sam,

            Can we move the Q1 budget review to Thursday at 2pm? Finance needs the final numbers by Wednesday night, \
            so please send your team's line items before then.

            Thanks,
            Priya
            """),
        "harness-2@example": MailBody(text: """
            Hello,

            Attached is the renewal offer for unit 4B. Rent goes up 3% from 1 March. Please reply by the 20th if you \
            want to renew for another twelve months.

            Leo Marsh
            Fabrikam Property
            """),
    ]

    static func events(around now: Date) -> [CalendarEvent] {
        let calendar = Calendar.current
        let today = calendar.startOfDay(for: now)
        func at(_ day: Int, _ hour: Int, _ minute: Int = 0) -> Date {
            calendar.date(byAdding: DateComponents(day: day, hour: hour, minute: minute), to: today) ?? today
        }
        return [
            CalendarEvent(id: "harness-standup", title: "Team standup", start: at(0, 9, 30), end: at(0, 9, 45),
                          calendarName: "Work", calendarColor: 0x3B82F6),
            CalendarEvent(id: "harness-budget", title: "Q1 budget review", start: at(0, 14), end: at(0, 15),
                          calendarName: "Work", calendarColor: 0x3B82F6, location: "Room 3"),
            CalendarEvent(id: "harness-dentist", title: "Dentist", start: at(1, 8, 30), end: at(1, 9, 15),
                          calendarName: "Personal", calendarColor: 0x22C55E),
            CalendarEvent(id: "harness-crit", title: "Design crit", start: at(2, 10), end: at(2, 11),
                          calendarName: "Work", calendarColor: 0x3B82F6),
            CalendarEvent(id: "harness-lunch", title: "Lunch with Ana", start: at(2, 12, 30), end: at(2, 13, 30),
                          calendarName: "Personal", calendarColor: 0x22C55E, location: "Bolhão"),
            CalendarEvent(id: "harness-offsite", title: "Offsite", start: at(3, 0), end: at(4, 0), isAllDay: true,
                          calendarName: "Work", calendarColor: 0x3B82F6),
            CalendarEvent(id: "harness-gym", title: "Gym", start: at(-1, 18), end: at(-1, 19),
                          calendarName: "Personal", calendarColor: 0x22C55E),
        ]
    }
}
#endif
