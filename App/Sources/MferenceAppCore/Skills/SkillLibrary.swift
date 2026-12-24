import Foundation
import Observation
import Synchronization

/// The skills on this Mac: Mference's own, and the folders the person added.
/// An added skill is off until the person has seen it and turned it on, and
/// goes off again when any of its files changes. It also keeps which chat
/// uses which skill, and limits that chat's tools to the skill's.
@MainActor
@Observable
public final class SkillLibrary {
    public enum State: Sendable, Hashable {
        case on, off
        /// Added, and never turned on.
        case new
        /// Its files are not the ones the person turned on.
        case changed
        /// It cannot be used; `Skill.problems` says why.
        case unusable
    }

    public struct Skill: Sendable, Hashable, Identifiable {
        public let folder: URL
        public let isBuiltIn: Bool
        /// Nil when there are problems.
        public let document: SkillDocument?
        public let problems: [SkillProblem]
        public let notes: [SkillNote]
        public let references: [String]
        public let fingerprint: String
        public internal(set) var state: State

        public var id: URL { folder }
        /// A folder that is no skill can have any name.
        public var name: String { document?.name ?? ToolPresentation.line(folder.lastPathComponent, limit: 60) }
        /// "trip-packing" as "Trip packing".
        public var title: String { SkillLibrary.title(of: name) }
    }

    /// What the person decided about a skill, by its name.
    private struct Choice: Codable {
        var on: Bool
        /// The files they saw when they turned it on.
        var fingerprint: String
    }

    /// A skill in use in a chat. The tools are kept with it: they still hold
    /// when its files change and it goes off, as the chat has read them.
    struct Use: Codable, Hashable {
        var skill: String
        var tools: [String]?
    }

    enum Key {
        static let choices = "skillChoices"
        static let uses = "skillsInChats"
    }

    /// Mference's own first, then the person's, by name. One of its own is
    /// here only while the app has every tool it needs.
    public private(set) var skills: [Skill] = []
    /// Whether the folders were read once. Until then `skills` says nothing.
    public private(set) var isLoaded = false
    /// Called after a skill or its use in a chat changed.
    @ObservationIgnored public var onChange: @MainActor () -> Void = {}
    /// Every tool a chat can have (`ChatViewModel.settingsRegistry()`).
    @ObservationIgnored public var knownTools: @MainActor () -> [ToolSpec] = { [] }

    /// Tests delete their folders instead of filling the person's Trash.
    @ObservationIgnored var trash: @Sendable (URL) throws -> Void = {
        try FileManager.default.trashItem(at: $0, resultingItemURL: nil)
    }

    @ObservationIgnored private let store: any SettingsStore
    @ObservationIgnored private let personalFolder: URL
    @ObservationIgnored private let builtInFolder: URL?
    @ObservationIgnored private var reloading: Task<Void, Never>?
    /// The names of Mference's own skills that wait for a tool.
    @ObservationIgnored private var waiting: Set<String> = []
    @ObservationIgnored private var choices: [String: Choice]
    private var uses: [UUID: Use]
    private var newChatUse: Use?
    /// The same for the threads tools run on (`limit(for:)`).
    @ObservationIgnored private nonisolated let limits = Mutex(Limits())

    private struct Limits: Sendable {
        var chats: [UUID: ToolLimit] = [:]
        var newChat: ToolLimit?
    }

    public init(store: any SettingsStore, personalFolder: URL = SkillLibrary.personalFolder, builtInFolder: URL? = nil) {
        self.store = store
        self.personalFolder = personalFolder
        self.builtInFolder = builtInFolder
        choices = Self.decode([String: Choice].self, store.object(forKey: Key.choices)) ?? [:]
        uses = Self.decode([UUID: Use].self, store.object(forKey: Key.uses)) ?? [:]
        updateLimits()
    }

    public nonisolated static var personalFolder: URL {
        AppStorageLocation.applicationSupport.appending(path: "Skills", directoryHint: .isDirectory)
    }

    // MARK: The list

    /// Reads the folders again. A skill whose files changed goes off here.
    /// One after the other: a look that started earlier never ends later.
    public func reload() async {
        let earlier = reloading
        let look = Task {
            await earlier?.value
            await readFolders()
        }
        reloading = look
        await look.value
    }

    private func readFolders() async {
        let folders = [builtInFolder, personalFolder]
        let found = await BlockingWork.run { folders.map { $0.map(Self.read) ?? [] } }
        var names: Set<String> = [], list: [Skill] = []
        waiting = []
        let known = Set(knownTools().map(\.name))
        for (index, folders) in found.enumerated() {
            for (url, read) in folders {
                var problems = read.problems
                if problems.isEmpty, let name = read.document?.name, !names.insert(name).inserted {
                    problems = [SkillProblem(.nameTaken, "There is already a skill named “\(name)”.")]
                }
                // Its name stays taken: the tools can come with an update.
                if index == 0, let own = read.document, !own.tools(known: known).unknown.isEmpty {
                    waiting.insert(own.name)
                    continue
                }
                list.append(Skill(folder: url, isBuiltIn: index == 0, document: problems.isEmpty ? read.document : nil,
                                  problems: problems, notes: read.notes, references: read.references,
                                  fingerprint: read.fingerprint, state: .unusable))
            }
        }
        skills = list
        isLoaded = true
        changed()
    }

    private nonisolated static func read(_ root: URL) -> [(URL, SkillFolder)] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        return names.sorted().filter { !$0.hasPrefix(".") }.compactMap { name in
            let folder = root.appending(path: name, directoryHint: .isDirectory)
            var isFolder: ObjCBool = false
            guard FileManager.default.fileExists(atPath: folder.path, isDirectory: &isFolder), isFolder.boolValue
            else { return nil }
            return (folder, SkillFolder(folder))
        }
    }

    public func skill(named name: String) -> Skill? { skills.first { $0.document?.name == name } }

    private func state(of skill: Skill) -> State {
        guard skill.document != nil else { return .unusable }
        guard let choice = choices[skill.name] else { return skill.isBuiltIn ? .on : .new }
        // Mference's own change only with the app.
        guard skill.isBuiltIn || choice.fingerprint == skill.fingerprint else { return .changed }
        return choice.on ? .on : .off
    }

    // MARK: On and off

    /// Why the skill cannot be turned on; nil when it can.
    public func reasonItStaysOff(_ skill: Skill) -> String? {
        guard let document = skill.document else { return skill.problems.first?.message }
        let tools = document.tools(known: Set(knownTools().map(\.name)))
        guard tools.known.isEmpty, !tools.unknown.isEmpty else { return nil }
        return "Mference has none of the tools it asks for: "
            + tools.unknown.prefix(5).map { ToolPresentation.line($0, limit: 60) }.joined(separator: ", ")
            + (tools.unknown.count > 5 ? " and \(tools.unknown.count - 5) more." : ".")
    }

    /// Turns on the skill as `skill` shows it. If its files changed since,
    /// the next look at them finds that.
    @discardableResult
    public func turnOn(_ skill: Skill) -> Bool {
        guard reasonItStaysOff(skill) == nil, skills.contains(where: { $0.id == skill.id }) else { return false }
        choices[skill.name] = Choice(on: true, fingerprint: skill.fingerprint)
        changed()
        return true
    }

    /// Also ends its use in every chat.
    public func turnOff(_ skill: Skill) {
        guard let current = skills.first(where: { $0.id == skill.id }), current.state == .on else { return }
        choices[skill.name] = Choice(on: false, fingerprint: current.fingerprint)
        endUse(of: skill.name)
        changed()
    }

    public enum AddError: Error, Hashable, Sendable {
        case problems([SkillProblem])
        case failed(String)
    }

    /// Copies the skill in `folder` to the person's skills, off until they
    /// turn it on.
    @discardableResult
    public func add(_ folder: URL) async throws(AddError) -> Skill {
        let read = await BlockingWork.run { SkillFolder(folder) }
        guard let name = read.document?.name else { throw .problems(read.problems) }
        await reload()
        guard !waiting.contains(name), !skills.contains(where: { $0.isBuiltIn && $0.name == name }) else {
            throw .problems([SkillProblem(.nameTaken, "“\(name)” is the name of one of Mference's own skills. Give "
                + "yours another name.")])
        }
        let root = personalFolder
        let taken = skills.contains { $0.document?.name == name || $0.folder.lastPathComponent == name }
        guard !taken else {
            throw .problems([SkillProblem(.nameTaken, "There is already a skill named “\(name)”. Remove it first.")])
        }
        // What was read is what is written. A name that starts with "." is
        // never listed, so half a skill is not either.
        let failure = await BlockingWork.run { () -> String? in
            let manager = FileManager.default, part = root.appending(path: ".adding-" + UUID().uuidString)
            defer { try? manager.removeItem(at: part) }
            do {
                for (path, data) in read.files {
                    let file = part.appending(path: path)
                    try manager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try data.write(to: file)
                }
                try manager.moveItem(at: part, to: root.appending(path: name))
                return nil
            } catch {
                return error.localizedDescription
            }
        }
        if let failure { throw .failed(failure) }
        // Not a decision about an earlier skill of the same name, and no
        // chat uses this one yet.
        choices[name] = nil
        endUse(of: name)
        await reload()
        guard let added = skill(named: name) else { throw .failed("The skill could not be read back.") }
        return added
    }

    /// Moves an added skill to the Trash. False when that failed.
    @discardableResult
    public func remove(_ skill: Skill) async -> Bool {
        guard !skill.isBuiltIn else { return false }
        let folder = skill.folder, trash = trash
        guard await BlockingWork.run({ (try? trash(folder)) != nil })
        else { return false }
        // An added skill's folder has its name, also when its files no longer
        // make a skill. Another skill with the name keeps what is its own.
        for name in Set([folder.lastPathComponent, skill.document?.name ?? folder.lastPathComponent])
        where !waiting.contains(name) && !skills.contains(where: { $0.id != skill.id && $0.document?.name == name }) {
            choices[name] = nil
            endUse(of: name)
        }
        await reload()
        return true
    }

    // MARK: Use in a chat

    /// The skill `chat` uses (nil: the new chat on screen), by name.
    public func skillInUse(in chat: UUID?) -> String? { use(in: chat)?.skill }

    /// The person picked `name` for `chat`, or nil to use none.
    @discardableResult
    public func use(_ name: String?, in chat: UUID?) -> Bool {
        var use: Use?
        if let name {
            guard let skill = skill(named: name), skill.state == .on else { return false }
            use = Use(skill: name, tools: skill.document?.allowedTools)
        }
        if let chat { uses[chat] = use } else { newChatUse = use }
        changed()
        return true
    }

    /// The model asked for `name`. It cannot swap the skill in use for one
    /// with other tools: only the person can.
    func begin(_ name: String, in chat: UUID?) -> Bool {
        if let current = use(in: chat) { return current.skill == name }
        return use(name, in: chat)
    }

    private func use(in chat: UUID?) -> Use? { chat.map { uses[$0] } ?? newChatUse }

    private func endUse(of name: String) {
        uses = uses.filter { $0.value.skill != name }
        if newChatUse?.skill == name { newChatUse = nil }
    }

    // MARK: Tools

    /// `use_skill` and `read_skill_file`; nil while no skill is on.
    public var plugin: SkillsPlugin? {
        let on = skills.filter { $0.state == .on }
        return on.isEmpty ? nil : SkillsPlugin(skills: on, library: self)
    }

    /// The skill's files as they are now, if they are the ones the person
    /// turned on. If not, the skill goes off.
    func files(of name: String) async -> SkillFolder? {
        guard let skill = skill(named: name), skill.state == .on else { return nil }
        let read = await BlockingWork.run { SkillFolder(skill.folder) }
        guard read.fingerprint == skill.fingerprint else {
            await reload()
            return nil
        }
        // The person may have turned it off meanwhile.
        guard self.skill(named: name)?.state == .on else { return nil }
        return read
    }

    // MARK: Keeping it

    private func changed() {
        for index in skills.indices { skills[index].state = state(of: skills[index]) }
        // The tools go with the instructions: those of the version that is on.
        for skill in skills where skill.state == .on {
            for (chat, use) in uses where use.skill == skill.name { uses[chat]?.tools = skill.document?.allowedTools }
            if newChatUse?.skill == skill.name { newChatUse?.tools = skill.document?.allowedTools }
        }
        store.set(Self.encode(choices), forKey: Key.choices)
        store.set(Self.encode(uses), forKey: Key.uses)
        updateLimits()
        onChange()
    }

    private func updateLimits() {
        let chats = uses.mapValues(limit), newChat = newChatUse.map(limit)
        limits.withLock { $0 = Limits(chats: chats, newChat: newChat) }
    }

    private func limit(of use: Use) -> ToolLimit {
        let skill = skill(named: use.skill).flatMap { $0.state == .on ? $0 : nil }
        return ToolLimit(source: "the skill “\(use.skill)”", tools: use.tools.map(Set.init),
                         alsoAllowed: skill?.references.isEmpty == false ? [SkillsPlugin.readFile] : [],
                         instructions: SkillsPlugin.instructions(use.skill, skill))
    }

    /// "trip-packing" as "Trip packing".
    public nonisolated static func title(of name: String) -> String {
        let words = name.replacingOccurrences(of: "-", with: " ")
        return words.prefix(1).uppercased() + words.dropFirst()
    }

    private static func encode(_ value: some Encodable) -> String? {
        (try? JSONEncoder().encode(value)).map { String(decoding: $0, as: UTF8.self) }
    }

    private static func decode<T: Decodable>(_ type: T.Type, _ value: Any?) -> T? {
        (value as? String).flatMap { try? JSONDecoder().decode(type, from: Data($0.utf8)) }
    }
}

extension SkillLibrary: ChatLimiting {
    public nonisolated func limit(for chat: UUID?) -> ToolLimit? {
        limits.withLock { limits in chat.map { limits.chats[$0] } ?? limits.newChat }
    }

    public func savedNewChat(as chat: UUID) {
        guard let use = newChatUse else { return }
        newChatUse = nil
        uses[chat] = use
        changed()
    }

    public func startedNewChat() {
        guard newChatUse != nil else { return }
        newChatUse = nil
        changed()
    }

    public func forgetChat(_ chat: UUID) {
        guard uses.removeValue(forKey: chat) != nil else { return }
        changed()
    }
}
