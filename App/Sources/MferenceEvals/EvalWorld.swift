import Foundation
import MferenceAppCore
import SwiftData
import Synchronization

/// The app's services over a scenario's fake data: the real chat, tools,
/// approvals, file index and web reader, with an in-memory calendar and mail
/// and a web that answers only from the scenario. Nothing here can reach the
/// person's own calendar, mail, files or settings, or the network.
@MainActor
final class EvalWorld {
    let services: AppServices
    let chat: ChatViewModel
    let calendar: InMemoryCalendarService
    let engine: RecordingEngine
    private(set) var skills: SkillLibrary?
    private let contacts = Contacts()
    /// Every address an unsubscribe request would have gone to.
    var contacted: [String] { contacts.all }
    private let folder: URL
    private let defaultsSuite: String

    init(_ evalCase: EvalCase, engine: any EngineServicing, model: AppModel) async throws {
        let scenario = evalCase.scenario
        guard let now = EvalTime.date(scenario.now) else { throw EvalError.badScenario("now") }
        self.engine = RecordingEngine(engine)
        folder = FileManager.default.temporaryDirectory.appending(path: "mference-eval-\(UUID().uuidString)",
                                                                  directoryHint: .isDirectory)
        defaultsSuite = "ai.mference.eval.\(UUID().uuidString)"
        calendar = InMemoryCalendarService(events: scenario.calendar.compactMap { event in
            guard let start = EvalTime.date(event.start), let end = EvalTime.date(event.end) else { return nil }
            return CalendarEvent(id: event.id, title: event.title, start: start, end: end)
        })
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.hasCompletedFirstRun = true
        settings.webSearchEnabled = true
        settings.defaultModel = model
        let findSettings = FindSettings(store: InMemorySettingsStore())
        if scenario.files {
            // A copy: Find skips hidden folders, and a checkout can be in one.
            try FileManager.default.copyItem(at: evalCase.filesFolder, to: folder)
            findSettings.roots = [folder]
            findSettings.enabled = true
        }
        let container = try AppModelContainer.inMemory()
        let mail = Self.mailbox(evalCase.mail)
        services = AppServices(
            engine: self.engine, settings: settings, permissions: FakePermissionBroker(), modelContainer: container,
            apple: AppleServices.preview(engine: self.engine, container: container, calendar: calendar,
                                         mail: mail,
                                         defaults: UserDefaults(suiteName: defaultsSuite) ?? UserDefaults()),
            noteAttachments: .temporary(), find: FindService.preview(settings: findSettings))
        // Skill scenarios replace the preview mail tools with a fixed day,
        // a fixture list of breaches and a record of simulated requests.
        var plugins = services.changeTools(mailTools: scenario.skill == nil)
        if scenario.skill != nil {
            let own = URL(filePath: #filePath).deletingLastPathComponent()
                .appending(path: "../../Resources/Skills", directoryHint: .isDirectory).standardizedFileURL
            let library = SkillLibrary(store: InMemorySettingsStore(), personalFolder: folder.appending(path: "skills"),
                                       builtInFolder: own)
            plugins.append(MailToolsPlugin.eval(source: mail, permissions: PreviewPermissionBroker(), now: now,
                                                breaches: evalCase.breaches,
                                                contacted: { [contacts] in contacts.add($0) }))
            library.knownTools = { [plugins] in plugins.flatMap(\.tools) }
            await library.reload()
            skills = library
        }
        chat = ChatViewModel(service: services.chatEngine, store: ConversationStore(container: container),
                             tools: try EvalWeb(pages: evalCase.pages, now: now), files: services.find,
                             defaultModel: { model }, newChatDefaults: settings,
                             toolApprovals: services.toolApprovals, toolSettings: services.toolSettings,
                             plugins: plugins,
                             livePlugins: { [skills] in [skills?.plugin].compactMap { $0 } }, limits: skills,
                             asksBeforePrivateTextLeaves: true)
        chat.now = { now }
        if scenario.files { try await indexFiles() }
        chat.start()
        // Nothing can be sent until the model list is read.
        let deadline = ContinuousClock.now + .seconds(60)
        while chat.isReadingFirstModelList, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        chat.selectModel(model)
        guard chat.model == model, chat.canRequestReply else { throw EvalError.modelUnavailable(model.name) }
        if let skill = scenario.skill, !skill.isEmpty, skills?.use(skill, in: nil) != true {
            throw EvalError.badScenario("there is no skill \(skill)")
        }
        chat.setFilesEnabled(scenario.files)
        chat.setWebEnabled(scenario.web)
        guard chat.filesEnabled == scenario.files, chat.webEnabled == scenario.web else {
            throw EvalError.badScenario("the chat would not turn Files or Web to what the scenario says")
        }
    }

    private static func mailbox(_ mail: [EvalMail]) -> InMemoryMailSource {
        let account = "imap://00000000-0000-0000-0000-000000000005/"
        var bodies: [String: MailBody] = [:]
        let messages = mail.enumerated().map { index, message in
            let id = "<\(index + 1)@mail.example>"
            bodies[id] = MailBody(text: message.text, headers: (message.headers ?? [:]).merging(["message-id": id]) { $1 })
            return MailMessageSummary(rowID: Int64(index + 1), messageID: id, senderName: message.from,
                                      senderAddress: message.address, subject: message.subject, snippet: message.begins,
                                      date: EvalTime.date(message.date) ?? .distantPast, isRead: message.unread != true,
                                      mailbox: MailboxRef(url: account + (message.folder ?? "INBOX")))
        }
        return InMemoryMailSource(messages: messages, bodies: bodies)
    }

    private func indexFiles() async throws {
        guard let find = services.find else { throw EvalError.indexNotReady("Find is missing") }
        let expected = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: nil)?
            .compactMap { ($0 as? URL).flatMap { $0.hasDirectoryPath ? nil : $0 } }.count ?? 0
        await find.start()
        let deadline = ContinuousClock.now + .seconds(60)
        while find.status.phase != .upToDate || find.status.readFiles < expected {
            guard ContinuousClock.now < deadline else {
                throw EvalError.indexNotReady("\(find.status.readFiles) of \(expected) files, \(find.status.phase)")
            }
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    /// Stops the chat and Find, and removes the scenario's copy. The engine
    /// is the caller's.
    func close() async {
        chat.stopObserving()
        await services.find?.shutdown()
        UserDefaults.standard.removePersistentDomain(forName: defaultsSuite)
        try? FileManager.default.removeItem(at: folder)
    }
}

/// Who would have been asked to stop. Nothing is sent.
private final class Contacts: Sendable {
    private let urls = Mutex<[String]>([])
    var all: [String] { urls.withLock { $0 } }
    func add(_ url: URL) { urls.withLock { $0.append(url.absoluteString) } }
}

/// The app's own `WebToolbox` over a transport that answers from the
/// scenario's pages.
private final class EvalWeb: ChatToolboxProvider {
    private let spec: WebAnswersSpec
    private let now: Date

    init(pages: [EvalWebPage], now: Date) throws {
        spec = try WebAnswersSpec.load()
        self.now = now
        EvalWebTransport.serve(pages)
    }

    @MainActor var needsWebConsent: Bool { false }
    @MainActor var webUnavailableReason: String? { nil }
    @MainActor func grantWebConsent() {}
    @MainActor func webUsageChanged(enabled: Bool) {}

    @MainActor func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? {
        guard webEnabled else { return nil }
        let http = WebHTTP(allowlist: WebAllowlist(), protocolClasses: [EvalWebTransport.self],
                           resolver: { _ in [IPAddress("93.184.216.34")].compactMap(\.self) },
                           requiresConnectedAddress: false)
        return WebToolbox(spec: spec, http: http, searchBase: { EvalWebTransport.searchBase }, now: { [now] in now })
    }
}

/// Answers every request itself, so none reaches the network. One table for
/// the process: runs go one at a time.
final class EvalWebTransport: URLProtocol, @unchecked Sendable {
    static let searchBase = URL(string: "http://127.0.0.1:9")!
    private static let pages = Mutex<[EvalWebPage]>([])
    private static let asked = Mutex<[String]>([])

    static func serve(_ pages: [EvalWebPage]) {
        Self.pages.withLock { $0 = pages }
        asked.withLock { $0 = [] }
    }

    /// What reached this web since `serve`.
    static var requests: [String] { asked.withLock { $0 } }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        guard let url = request.url else { return }
        let address = url.absoluteString.replacing("+", with: " ")
        Self.asked.withLock { $0.append(address.removingPercentEncoding ?? address) }
        let pages = Self.pages.withLock { $0 }
        var status = 200
        var type = "text/html; charset=utf-8"
        var body = Data()
        if url.host() == Self.searchBase.host() {
            type = "application/json"
            let results = pages.map { ["url": $0.url, "title": $0.title, "content": $0.snippet] }
            body = (try? JSONSerialization.data(withJSONObject: ["results": results])) ?? Data()
        } else if let page = pages.first(where: { $0.url == url.absoluteString }) {
            func escape(_ text: String) -> String {
                text.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
            }
            let paragraphs = page.text.components(separatedBy: "\n\n").map { "<p>\(escape($0))</p>" }.joined()
            body = Data(("<html><head><title>\(escape(page.title))</title></head><body><main><h1>"
                + "\(escape(page.title))</h1>\(paragraphs)</main></body></html>").utf8)
        } else {
            status = 404
        }
        guard let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1",
                                             headerFields: ["Content-Type": type]) else { return }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }
}
