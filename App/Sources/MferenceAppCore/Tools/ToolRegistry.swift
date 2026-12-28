import Foundation
import Synchronization

/// What one answer asks the registry for: the chat, its permission mode,
/// its chips and the per-tool settings.
public struct ToolRequest: Sendable, Hashable {
    public var conversation: UUID?
    public var mode: ToolPermissionMode
    public var chips: Set<ToolChip>
    /// The person's per-tool choices by tool name; a tool missing here uses
    /// its `ToolSpec.defaultSetting`.
    public var settings: [String: ToolSetting]
    /// The sources earlier answers in this chat cited, oldest first, with
    /// their numbers. A chat numbers its sources once: a page found again
    /// keeps its number, and a new one gets the next unused number.
    public var sources: [ChatCitation]
    /// The areas the chat has brought in (`ChatRecord.toolAreas`).
    public var areas: ToolAreasInUse

    public init(conversation: UUID?, mode: ToolPermissionMode = .default, chips: Set<ToolChip> = [],
                settings: [String: ToolSetting] = [:], sources: [ChatCitation] = [],
                areas: ToolAreasInUse = ToolAreasInUse()) {
        self.conversation = conversation
        self.mode = mode
        self.chips = chips
        self.settings = settings
        self.sources = sources
        self.areas = areas
    }

    public var webEnabled: Bool { chips.contains(.web) }

    /// The setting that applies to `spec` (nil follows the mode).
    public func setting(for spec: ToolSpec) -> ToolSetting? {
        settings[spec.name] ?? spec.defaultSetting
    }

    /// The decision before any "allow for this chat" grant.
    public func decision(for spec: ToolSpec, grantedForChat: Bool = false) -> ToolDecision {
        ToolPermissionPolicy.decide(spec: spec, mode: mode, setting: setting(for: spec),
                                    webEnabled: webEnabled, grantedForChat: grantedForChat)
    }
}

public enum ToolRegistryError: Error, Hashable, CustomStringConvertible {
    /// Another plugin already offers a tool with this name.
    case duplicateTool(String)
    case duplicatePlugin(String)
    /// The area's tools together need more than `ToolAreaList.limit`.
    case areaTooLarge(String)

    public var description: String {
        switch self {
        case .duplicateTool(let name): "A tool named \(name) is already registered."
        case .duplicatePlugin(let id): "A plugin with id \(id) is already registered."
        case .areaTooLarge(let id): "The \(id) tools need more room than a chat has for added tools."
        }
    }
}

/// Something a plugin brought that no chat is offered, and why: for whoever
/// keeps the list of plugins.
public struct ToolLeftOut: Sendable, Hashable {
    /// The plugin's id.
    public let plugin: String
    public let reason: ToolRegistryError
}

/// The app's tools (harness spec 3.2). Plugins register once at start-up;
/// each answer gets a `ToolAnswer` with the tools on in that chat. Replaces
/// `ChatToolbox` / `CombinedToolbox` once the chat runner moves over.
public final class ToolRegistry: Sendable {
    private struct Entry: Sendable {
        let token: UUID
        let plugin: any ToolPlugin
        /// Read once, when the plugin was added: a live one may give others
        /// a moment later.
        let tools: [ToolSpec]
        /// The plugin as it was when added; nil for the app's own.
        let live: LivePlugin?
    }

    /// Web's and Files' ids and tools. Their plugins are registered only
    /// while a chat has them on, but the names, and what the person set for
    /// them, are never another plugin's.
    static let webAndFilesPlugins: Set<String> = ["web", "files"]
    static let webAndFilesTools: Set<String> = ["web_search", "open_page", "search_files"]

    private let entries = Mutex<[Entry]>([])
    private let refused = Mutex<[ToolLeftOut]>([])

    public init() {}

    /// Adds a plugin. The returned registration removes it again; keep it.
    /// Throws if the plugin's id or one of its tool names is taken.
    public func register(_ plugin: any ToolPlugin) throws -> ToolRegistration {
        let token = UUID(), tools = plugin.tools
        try entries.withLock { entries in
            if entries.contains(where: { $0.plugin.id == plugin.id }) {
                throw ToolRegistryError.duplicatePlugin(plugin.id)
            }
            var taken = Self.names(in: entries).union([FindToolsPlugin.toolName])
            for spec in tools where !taken.insert(spec.name).inserted {
                throw ToolRegistryError.duplicateTool(spec.name)
            }
            entries.append(Entry(token: token, plugin: plugin, tools: tools, live: nil))
        }
        return ToolRegistration { [weak self] in
            self?.entries.withLock { $0.removeAll { $0.token == token } }
        }
    }

    /// Adds a plugin that can go or change while the app runs, as it is now,
    /// after the app's own. What cannot be offered is left out, and the rest
    /// stays: all of a plugin whose id is taken, a tool whose name is, and a
    /// tool the plugin has twice, as nobody could say which one a call means.
    /// `leftOut(for:)` says what that was.
    public func registerLive(_ plugin: any ToolPlugin) {
        let revision = plugin.revision, tools = plugin.tools
        let reasons = entries.withLock { entries -> [ToolRegistryError] in
            if Self.webAndFilesPlugins.contains(plugin.id) || entries.contains(where: { $0.plugin.id == plugin.id }) {
                return [.duplicatePlugin(plugin.id)]
            }
            let taken = Self.names(in: entries).union(Self.webAndFilesTools).union([FindToolsPlugin.toolName])
            let copies = Dictionary(grouping: tools, by: \.name).mapValues(\.count)
            let kept = tools.filter { !taken.contains($0.name) && copies[$0.name] == 1 }
            if !kept.isEmpty || tools.isEmpty {
                entries.append(Entry(token: UUID(), plugin: plugin, tools: kept,
                                     live: LivePlugin(id: plugin.id, revision: revision, tools: kept)))
            }
            return Set(tools.map(\.name)).subtracting(kept.map(\.name)).sorted().map { .duplicateTool($0) }
        }
        refused.withLock { $0 += reasons.map { ToolLeftOut(plugin: plugin.id, reason: $0) } }
    }

    private static func names(in entries: [Entry]) -> Set<String> {
        Set(entries.flatMap { $0.tools.map(\.name) })
    }

    /// What the plugins brought that an answer to `request` is not offered
    /// because it cannot be: ids and names that were taken, then the plugins
    /// of each area that is too large to ever be added.
    public func leftOut(for request: ToolRequest) -> [ToolLeftOut] {
        let offers = entries.withLock { $0 }.map { (plugin: $0.plugin, tools: Self.offered($0, in: request)) }
        let tooLarge = Set(Self.areas(of: offers).filter { !$0.fits }.map(\.area.id))
        return refused.withLock { $0 } + offers.compactMap { offer in
            guard !offer.tools.isEmpty, let area = offer.plugin.area?.id, tooLarge.contains(area) else { return nil }
            return ToolLeftOut(plugin: offer.plugin.id, reason: .areaTooLarge(area))
        }
    }

    /// The registered plugins, in registration order.
    public var plugins: [any ToolPlugin] { listing.map { $0.plugin } }

    /// The registered plugins with the tools each has here.
    public var listing: [(plugin: any ToolPlugin, tools: [ToolSpec])] {
        entries.withLock { $0.map { ($0.plugin, $0.tools) } }
    }

    /// The plugin offering `tool`, and its spec.
    public func lookup(tool name: String) -> (plugin: any ToolPlugin, spec: ToolSpec)? {
        for (plugin, tools) in listing {
            if let spec = tools.first(where: { $0.name == name }) { return (plugin, spec) }
        }
        return nil
    }

    /// The tools the model is offered for `request`: a plugin whose chip is
    /// off offers nothing, a tool set to Off is left out, and tools that
    /// leave the Mac need the Web chip. Read only still lists change tools,
    /// so a call is refused with a message the model can pass on. Tools of
    /// an area count here whether or not the chat has brought them in.
    public func tools(for request: ToolRequest) -> [ToolSpec] {
        entries.withLock { $0 }.flatMap { Self.offered($0, in: request) }
    }

    private static func offered(_ entry: Entry, in request: ToolRequest) -> [ToolSpec] {
        guard entry.plugin.chip.map({ request.chips.contains($0) }) ?? true else { return [] }
        return entry.tools.filter { request.decision(for: $0).isOffered }
    }

    /// The tools for one answer, with a fresh session per plugin that offers
    /// any (so sources are numbered from 1). Nil when no tool is offered.
    /// `mayLeaveMac`: read again right before each call that leaves the Mac,
    /// so Offline mode or web switched off in Settings stops the next one,
    /// and the refusal says which it was.
    /// `chatText`: the chat's own text, to recognize private text on its way out.
    /// `limit`: the only tools the chat may use now. Read again for each
    /// request and right before each call.
    /// `pluginNow`: a live plugin as it is now, nil when it is gone. Read
    /// before each call of its tools, so one that went or changed since the
    /// answer started is refused.
    @MainActor
    public func makeAnswer(for request: ToolRequest, chatText: ChatText = ChatText(),
                           limit: @escaping @Sendable () -> ToolLimit? = { nil },
                           mayLeaveMac: @escaping @Sendable () async -> WebAccess,
                           pluginNow: @escaping @Sendable (LivePlugin) async -> LivePlugin? = { $0 }) -> ToolAnswer? {
        var context = ToolSessionContext(conversation: request.conversation, chips: request.chips,
                                         isPrivateChat: chatText.isPrivateChat)
        var parts: [ToolAnswer.Part] = []
        var known: [String: ToolAnswer.Known] = [:]
        for entry in entries.withLock({ $0 }) {
            let offered = Self.offered(entry, in: request)
            context.offeredTools = Set(offered.compactMap {
                request.decision(for: $0) == .refuse(.readOnly) ? nil : $0.name
            })
            let plugin = offered.isEmpty ? entry.plugin : entry.plugin.forAnswer(context)
            let session = offered.isEmpty ? nil : plugin.makeSession(context)
            if let session {
                parts.append(ToolAnswer.Part(plugin: plugin, area: plugin.area, session: session, tools: offered))
            }
            for spec in entry.tools {
                known[spec.name] = ToolAnswer.Known(
                    plugin: plugin, spec: spec, live: entry.live,
                    session: session != nil && offered.contains(spec) ? session : nil)
            }
        }
        let areas = Self.areas(of: parts.map { ($0.plugin, $0.tools) })
        // Of an area that could never be added, only the tool that opens it
        // is offered. The others are refused by name.
        let tooLarge = areas.filter { !$0.fits }
        for spec in tooLarge.flatMap(\.tools) { known[spec.name]?.session = nil }
        parts.removeAll { part in
            part.alwaysListed.isEmpty && tooLarge.contains { $0.area.id == part.area?.id }
        }
        // A limit brings its instructions also when Settings leaves no tool.
        guard !parts.isEmpty || limit() != nil else { return nil }
        if areas.count > tooLarge.count {
            let plugin = FindToolsPlugin(areas: areas.filter(\.fits).map(\.area))
            known[FindToolsPlugin.toolName] = ToolAnswer.Known(plugin: plugin, spec: plugin.tools[0], live: nil,
                                                               session: plugin.makeSession(context))
        }
        return ToolAnswer(request: request, parts: parts, known: known, areas: areas, chatText: chatText,
                          limit: limit, mayLeaveMac: mayLeaveMac, pluginNow: pluginNow)
    }

    /// The areas with a tool to add, in registration order. The first plugin
    /// of an area says what it is for.
    private static func areas(of offers: [(plugin: any ToolPlugin, tools: [ToolSpec])]) -> [ToolAreaList.Area] {
        var areas: [ToolAreaList.Area] = []
        for (plugin, tools) in offers {
            guard let area = plugin.area else { continue }
            let waiting = tools.filter { $0.name != plugin.openingTool }
            let opening = Set(tools.map(\.name)).subtracting(waiting.map(\.name))
            if let index = areas.firstIndex(where: { $0.area.id == area.id }) {
                areas[index].tools += waiting
                areas[index].openingTools.formUnion(opening)
            } else {
                areas.append(ToolAreaList.Area(area: area, tools: waiting, openingTools: opening))
            }
        }
        return areas.filter { !$0.tools.isEmpty }
    }
}

/// Removes a registered plugin. Removing twice does nothing.
public final class ToolRegistration: Sendable {
    private let removal: Mutex<(@Sendable () -> Void)?>

    init(_ remove: @escaping @Sendable () -> Void) {
        removal = Mutex(remove)
    }

    public func remove() {
        let remove = removal.withLock { removal -> (@Sendable () -> Void)? in
            defer { removal = nil }
            return removal
        }
        remove?()
    }
}

/// Where a plugin's tools read, when it has places: one site of the browser's.
struct ToolPlace: Sendable, Hashable {
    let plugin: String
    /// `ToolOutcome.readAt`, and `OutboundContent.destination` of what goes there.
    let name: String

    init?(plugin: String, name: String?) {
        guard let name else { return nil }
        self.plugin = plugin
        self.name = name
    }
}

/// The tools of one answer: what the model is offered, the plugins' sessions,
/// and the chat's one numbering of sources across plugins and answers.
public final class ToolAnswer: Sendable {
    struct Part: Sendable {
        let plugin: any ToolPlugin
        let area: ToolArea?
        let session: any ToolSession
        let tools: [ToolSpec]

        /// Listed whatever the chat has brought in.
        var alwaysListed: [ToolSpec] {
            area == nil ? tools : tools.filter { $0.name == plugin.openingTool }
        }
    }

    /// Every registered tool, offered or not, so a call to a tool that is
    /// off is refused by name instead of reported as unknown.
    struct Known: Sendable {
        let plugin: any ToolPlugin
        let spec: ToolSpec
        /// The plugin as the answer found it; nil for the app's own.
        let live: LivePlugin?
        /// Nil when the tool is not offered in this answer.
        var session: (any ToolSession)?
    }

    public let request: ToolRequest
    let parts: [Part]
    let known: [String: Known]
    /// The tools listed in every request of the answer: the plugins without
    /// an area, then the tools that open one, then `find_tools`.
    private let alwaysListed: [ToolSpec]
    private let areas: Mutex<ToolAreaList>
    /// Chat numbers by source key, and the next unused number.
    private let numbering: Mutex<(byKey: [String: Int], next: Int)>
    private let closing = Mutex<(closed: Bool, withdrawn: Set<String>)>((false, []))
    private let limitNow: @Sendable () -> ToolLimit?
    private let lastLimit = Mutex<ToolLimit?>(nil)
    private let mayLeaveMac: @Sendable () async -> WebAccess
    private let pluginNow: @Sendable (LivePlugin) async -> LivePlugin?
    /// The chat's text: read when a call first leaves the Mac, then added to
    /// as tools return more and the person writes again (Steer).
    private let chatText: Mutex<HeldText>
    private struct HeldText {
        var isPrivateChat: Bool
        var typed: [String]
        var waiting: [(text: String, place: ToolPlace?)]
        /// By where it came from; nil: the chat itself, or a tool without places.
        var read: [ToolPlace?: Read] = [:]

        struct Read {
            var text = PrivateText()
            var typedRead = 0

            mutating func personWrote(_ typed: [String]) {
                typed[typedRead...].forEach { text.personWrote($0) }
                typedRead = typed.count
            }
        }

        mutating func readWaiting() {
            for (text, place) in waiting { read[place, default: Read()].text.hold(text) }
            waiting = []
            for place in Array(read.keys) { read[place]?.personWrote(typed) }
        }
    }
    /// Private parts the person let go in this answer, in lower case, by
    /// where they went.
    private let letGo = Mutex<[String: Set<String>]>([:])
    /// The mode, per-tool settings and Web switch calls are decided by; they
    /// may narrow mid-answer. The offered list stays as it was built.
    private let permissions: Mutex<Permissions>
    private struct Permissions {
        var mode: ToolPermissionMode
        var settings: [String: ToolSetting]
        var webEnabled: Bool
        var revision: UInt64 = 0
        var webRevision: UInt64 = 0
    }
    /// Changes when what a call of `spec` was decided by did. The Web switch
    /// says nothing about a call that stays on this Mac.
    func permissionRevision(for spec: ToolSpec) -> UInt64 {
        permissions.withLock { spec.leavesMac ? $0.revision &+ $0.webRevision : $0.revision }
    }

    init(request: ToolRequest, parts: [Part], known: [String: Known], areas: [ToolAreaList.Area] = [],
         chatText: ChatText = ChatText(), limit: @escaping @Sendable () -> ToolLimit? = { nil },
         mayLeaveMac: @escaping @Sendable () async -> WebAccess,
         pluginNow: @escaping @Sendable (LivePlugin) async -> LivePlugin? = { $0 }) {
        self.request = request
        self.parts = parts
        self.known = known
        alwaysListed = (parts.filter { $0.area == nil } + parts.filter { $0.area != nil }).flatMap(\.alwaysListed)
            + [known[FindToolsPlugin.toolName]?.spec].compactMap { $0 }
        self.areas = Mutex(ToolAreaList(areas: areas, inUse: request.areas))
        limitNow = limit
        self.mayLeaveMac = mayLeaveMac
        self.pluginNow = pluginNow
        self.chatText = Mutex(HeldText(isPrivateChat: chatText.isPrivateChat, typed: chatText.personWrote,
                                       waiting: chatText.privateText.map { ($0, nil) }))
        permissions = Mutex(Permissions(mode: request.mode, settings: request.settings,
                                        webEnabled: request.webEnabled))
        // Earlier answers' numbers are kept as they are. Chats from before
        // chat-wide numbering may use one number for two pages: the latest
        // use wins for that page, and no new source takes a used number.
        var byKey: [String: Int] = [:]
        var highest = 0
        for source in request.sources where source.number > 0 {
            byKey[Self.sourceKey(source.url)] = source.number
            highest = max(highest, source.number)
        }
        numbering = Mutex((byKey, highest + 1))
    }

    /// Applies the person's mode or settings change to the rest of this
    /// answer, narrowing or widening: calls are decided on the new values,
    /// and the tools already listed stay listed. `request` keeps the
    /// values the answer started with.
    public func updatePermissions(mode: ToolPermissionMode, settings: [String: ToolSetting]) {
        permissions.withLock {
            if $0.mode != mode || $0.settings != settings {
                $0.mode = mode
                $0.settings = settings
                $0.revision &+= 1
            }
        }
    }

    /// Applies the chat's Web switch to the rest of this answer. Turning it
    /// on again never offers more than the answer started with.
    public func updateWeb(enabled: Bool) {
        permissions.withLock {
            let enabled = enabled && request.webEnabled
            if $0.webEnabled != enabled {
                $0.webEnabled = enabled
                $0.webRevision &+= 1
            }
        }
    }

    /// What a tool returned from the person's own data, and the place it
    /// read it in, if it has places.
    func hold(_ text: String, from place: ToolPlace? = nil) {
        guard !text.isEmpty else { return }
        chatText.withLock { $0.waiting.append((text, place)) }
    }

    var isPrivateChat: Bool { chatText.withLock { $0.isPrivateChat } }

    /// Applies the chat's Private switch to the rest of this answer.
    public func updatePrivacy(isPrivate: Bool) {
        chatText.withLock { $0.isPrivateChat = isPrivate }
    }

    /// What the person typed in this chat so far.
    var personWrote: [String] { chatText.withLock { $0.typed } }

    /// The person wrote again during this answer (Steer), perhaps with files.
    func personWrote(_ text: String, attachments: [String]) {
        chatText.withLock {
            $0.typed.append(text)
            $0.waiting += attachments.filter { !$0.isEmpty }.map { ($0, nil) }
        }
    }

    /// The person approved a card that showed these parts.
    func letLeave(_ marks: [OutboundMark], to destination: String) {
        letGo.withLock { $0[destination, default: []].formUnion(marks.map { $0.text.lowercased() }) }
    }

    /// The person said no to a card for this receiver: from here on each part
    /// asks again, as the one they refused can hold one they allowed before.
    func takeBack(from destination: String) {
        letGo.withLock { $0[destination] = nil }
    }

    /// Whether this part went to the same receiver earlier in this answer. It
    /// is still private: the record keeps nothing of a call that carries it.
    func mayLeave(_ mark: OutboundMark, to destination: String) -> Bool {
        letGo.withLock { $0[destination]?.contains(mark.text.lowercased()) == true }
    }

    /// The parts of `content` copied from the chat's private text that the
    /// person did not type themself. `besides`: without what was read only
    /// there, for the question whether it may go back.
    func copiedPrivateText(in content: OutboundContent, besides place: ToolPlace? = nil) -> [OutboundMark] {
        chatText.withLock { state in
            state.readWaiting()
            let elsewhere = state.read.filter { $0.key == nil || $0.key != place }.values
            return content.fields.flatMap { field in
                PrivateText.merged(elsewhere.flatMap { $0.text.copied(in: field.text) }).map {
                    OutboundMark(String(field.text[$0]), reason: "from your files, notes or messages")
                }
            }
        }
    }

    /// Whether the record keeps nothing of `content`: a part of it, or the
    /// site that gets it, was copied from the chat's private text.
    /// `countsOwn`: also from what `plugin` read on that site.
    func isPrivate(_ content: OutboundContent, plugin: String, countsOwn: Bool = true) -> Bool {
        let receiver = content.destination.lowercased(), place = ToolPlace(plugin: plugin, name: content.destination)
        // "Web search" is the app's own word, not a site.
        if receiver.contains("."), !receiver.contains(" ") {
            let site = OutboundContent(destination: receiver, fields: [OutboundField("Site", receiver)])
            if !copiedPrivateText(in: site, besides: place).isEmpty { return true }
        }
        if !copiedPrivateText(in: content, besides: place).isEmpty { return true }
        // A site's name on its own pages says nothing new. As it is written
        // there and in whole words: booking88123456.example does not tell its
        // own number, nor clinic.example.test the address example@clinic.test.
        func isWord(_ character: Character) -> Bool { character.isLetter || character.isNumber }
        func isInName(_ text: String) -> Bool {
            receiver.ranges(of: text.lowercased()).contains { found in
                (found.lowerBound == receiver.startIndex || !isWord(receiver[receiver.index(before: found.lowerBound)]))
                    && (found.upperBound == receiver.endIndex || !isWord(receiver[found.upperBound]))
            }
        }
        return countsOwn && copiedPrivateText(in: content).contains { !isInName($0.text) }
    }

    /// Why a call of `spec` may not leave the Mac now; nil when it may, or
    /// never does. What holds for the whole app comes before the chat's chip,
    /// which is off in an answer that started with the web blocked.
    func webRefusal(for spec: ToolSpec) async -> ToolRefusal? {
        guard spec.leavesMac else { return nil }
        return switch await mayLeaveMac() {
        case .offline: .offline
        case .offInSettings: .webOffInSettings
        case .open: permissions.withLock { $0.webEnabled } ? nil : .webOff
        }
    }

    /// The decision for a call now, from the current mode and settings.
    public func decision(for spec: ToolSpec, grantedForChat: Bool) -> ToolDecision {
        var current = request
        let web: Bool
        (current.mode, current.settings, web) = permissions.withLock { ($0.mode, $0.settings, $0.webEnabled) }
        if !web { current.chips.remove(.web) }
        return current.decision(for: spec, grantedForChat: grantedForChat)
    }

    /// The limit calls are decided by now. An answer that had one never runs
    /// without: the model has read what came with it.
    public var limit: ToolLimit? {
        lastLimit.withLock { last in
            if let now = limitNow() { last = now }
            return last
        }
    }

    /// Why the limit does not let `tool` run; nil when it does, or there is
    /// no limit or no such tool.
    func limitRefusal(of tool: String) -> String? {
        guard let limit, let spec = known[tool]?.spec, !limit.allows(spec) else { return nil }
        return limit.refusal(tool: spec.title)
    }

    // MARK: Areas

    /// Whether the plugin behind `tool` is still there to run it as it was.
    func hasPlugin(for tool: Known) async -> Bool { await plugin(for: tool).isThere }

    /// The same, and the live plugin as it is now: its other tools may have
    /// changed or been joined by more since the answer started.
    func plugin(for tool: Known) async -> (isThere: Bool, live: LivePlugin?) {
        guard let found = tool.live else { return (true, nil) }
        guard let now = await pluginNow(found), now.id == found.id, now.revision == found.revision,
              now.tools.contains(tool.spec) else { return (false, nil) }
        return (true, now)
    }

    /// The model called `tool`: its area, if listed, stays for this answer.
    func noteUse(of tool: String) {
        areas.withLock { list in
            if let id = list.area(of: tool)?.area.id { list.use(id) }
        }
    }

    /// The area `tool` waits in, not listed yet.
    func waitingArea(of tool: String) -> String? {
        if limit?.names(tool) == true { return nil }
        return areas.withLock { list in
            list.available.first { area in
                area.tools.contains { $0.name == tool } && !list.isListed(area.area.id)
            }?.area.id
        }
    }

    /// Lists an area's tools from the next request on, as the chat's mode,
    /// settings and Web switch allow now. Nil: none of them could run.
    func bringIn(_ id: String) async -> ToolAreaList.Joining? {
        let (area, tooLarge) = areas.withLock { list in
            (list.available.first { $0.area.id == id }, list.tooLarge.contains { $0.area.id == id })
        }
        if tooLarge { return .tooLarge }
        var usable: [ToolSpec] = []
        let limit = limit
        for spec in area?.tools ?? [] where limit?.allows(spec) != false && decision(for: spec, grantedForChat: false).isOffered {
            guard let known = known[spec.name], await webRefusal(for: spec) == nil,
                  await hasPlugin(for: known) else { continue }
            usable.append(spec)
        }
        guard !usable.isEmpty else { return nil }
        return areas.withLock { $0.join(id, tools: usable) }
    }

    /// `tool` ran and worked: if it opens an area, the rest of it joins.
    /// Whether that added anything, and what the model must hear about it.
    func opened(with tool: String) async -> (added: Bool, note: String?) {
        let area = areas.withLock { list in
            (list.available + list.tooLarge).first { $0.openingTools.contains(tool) }?.area.id
        }
        guard let area else { return (false, nil) }
        let joining = await bringIn(area)
        let note = FindToolsPlugin.openingNote(joining, area: area)
        if case .added? = joining { return (true, note) }
        return (false, note)
    }

    /// The offered tools: the plugins without an area in registration order,
    /// each plugin's tools in its own order, the tools that open an area,
    /// `find_tools`, then the areas in the order they joined. The same
    /// request gives the same list, and only an area that joins changes it
    /// during the answer (the templates render it at the top of the prompt,
    /// so the engine reads the whole prompt again after a change). A limit
    /// leaves only the tools it allows, and lists those it names at once,
    /// whatever their area.
    public var tools: [ToolSpec] {
        let listed = alwaysListed + areas.withLock { $0.listed.flatMap(\.tools) }
        guard let limit else { return listed }
        let allowed = listed.filter(limit.allows)
        return allowed + parts.flatMap(\.tools).filter { spec in
            limit.names(spec.name) && known[spec.name]?.session != nil && !allowed.contains(spec)
        }
    }

    public var definitions: [ToolDefinition] { tools.map(\.definition) }

    /// The offered tools as canonical JSON (keys sorted, fixed number
    /// format), to check that the list a request sends has not changed.
    public var toolsSignature: String { ToolJSON.canonicalText(of: definitions) }

    /// Closes tool use for the rest of this answer (its final round). The
    /// list stays as it was; a call after this gets a "tools are closed"
    /// result instead of running.
    public func closeTools() {
        closing.withLock { $0.closed = true }
    }

    public var toolsClosed: Bool { closing.withLock { $0.closed } }

    /// Tools that cannot help any more in this answer (`ToolOutcome.withdrawnTools`).
    /// They stay listed; a call to one is answered without running it.
    public func withdraw(_ tools: Set<String>) {
        guard !tools.isEmpty else { return }
        closing.withLock { $0.withdrawn.formUnion(tools) }
    }

    public var withdrawnTools: Set<String> { closing.withLock { $0.withdrawn } }

    /// The chat's areas as this answer has them now.
    public var areasInUse: ToolAreasInUse { areas.withLock { $0.inUse } }

    /// The sessions' instructions, in plugin order, then those of the areas
    /// in the order they joined. With a limit, those of the plugins that
    /// still have a tool listed, then the limit's own.
    public func systemPrompt(now: Date) -> String? {
        let joined = areas.withLock { $0.listed.map(\.id) }
        var listed = parts.filter { $0.area == nil } + joined.flatMap { id in parts.filter { $0.area?.id == id } }
        let limit = limit
        if limit != nil {
            let names = Set(tools.map(\.name))
            listed = parts.filter { part in part.tools.contains { names.contains($0.name) } }
        }
        let prompts = listed.compactMap { $0.session.systemPrompt(now: now) } + [limit?.instructions, webOffNote(limit)].compactMap { $0 }
        return prompts.isEmpty ? nil : prompts.joined(separator: "\n\n")
    }

    /// Tools a skill names that this answer lacks only because Web is off. The
    /// model cannot see why they are missing, and would offer them.
    private func webOffNote(_ limit: ToolLimit?) -> String? {
        guard !request.webEnabled, let names = limit?.tools else { return nil }
        let missing = names.filter { known[$0]?.spec.leavesMac == true && request.settings[$0] != .off }.sorted()
        guard !missing.isEmpty else { return nil }
        return "Web is off in this chat, so these tools cannot run now: " + missing.joined(separator: ", ") + ". Do not offer "
            + "to use them, and do not ask for anything in their place. Say that this needs Web, and that the person can turn "
            + "on Web below the message field and ask again."
    }

    /// Gives a tool's sources their chat numbers. Plugins number their own
    /// sources from 1 each answer; the chat keeps one number per page for
    /// its whole life (keyed by URL, across plugins and answers), never
    /// reuses or rewrites one, and "[n]" in the text matches.
    func numbered(_ outcome: ToolOutcome) -> ToolOutcome {
        guard !outcome.citations.isEmpty else { return outcome }
        var map: [Int: Int] = [:]
        numbering.withLock { numbers in
            for citation in outcome.citations {
                let key = Self.sourceKey(citation.url)
                let number: Int
                if let known = numbers.byKey[key] {
                    number = known
                } else {
                    number = numbers.next
                    numbers.byKey[key] = number
                    numbers.next += 1
                }
                map[citation.number] = number
            }
        }
        var outcome = outcome
        outcome.citations = outcome.citations.map {
            var citation = $0
            citation.number = map[$0.number] ?? $0.number
            return citation
        }
        outcome.content = CombinedToolbox.renumber(outcome.content, map: map)
        return outcome
    }

    /// One key per page: scheme and host lowercased, no fragment, no
    /// trailing "/" on an empty path; a file by its standardized path.
    static func sourceKey(_ url: URL) -> String {
        if url.isFileURL { return "file://" + url.standardizedFileURL.path(percentEncoded: false) }
        guard var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return url.absoluteString }
        parts.scheme = parts.scheme?.lowercased()
        parts.host = parts.host?.lowercased()
        parts.fragment = nil
        if parts.path == "/" { parts.path = "" }
        return parts.string ?? url.absoluteString
    }
}
