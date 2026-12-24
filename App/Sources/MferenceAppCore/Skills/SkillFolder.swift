import CryptoKit
import Foundation

/// A skill's folder, read once into memory: what the card shows, what is
/// saved and what the model reads all come from these bytes, so a file that
/// changes meanwhile cannot slip in between.
public struct SkillFolder: Sendable, Hashable {
    /// Every file by its path inside the folder. Names starting with "." are
    /// left out: Finder writes such files, and nobody would see them there.
    let files: [String: Data]
    /// Nil when there are problems.
    public let document: SkillDocument?
    public let problems: [SkillProblem]
    public let notes: [SkillNote]

    static let fileLimit = 200
    static let entryLimit = 1_000
    static let byteLimit = 5_000_000

    /// Files the model may ask for (`read_skill_file`), in order.
    public var references: [String] { files.keys.filter { Self.isIn("references/", $0) }.sorted() }
    /// Scripts are never run, and never shown to the model.
    public var hasScripts: Bool { files.keys.contains { Self.isIn("scripts/", $0) } }

    /// By byte: a mark after "/" makes one character with it.
    private static func isIn(_ folder: String, _ path: String) -> Bool { path.utf8.starts(with: folder.utf8) }

    /// Changes when any file does.
    public let fingerprint: String

    private static func fingerprint(of files: [String: Data]) -> String {
        var hash = SHA256()
        for path in files.keys.sorted() {
            let data = files[path] ?? Data()
            for part in [Data(path.utf8), data] {
                withUnsafeBytes(of: UInt64(part.count).littleEndian) { hash.update(bufferPointer: $0) }
                hash.update(data: part)
            }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Reads the skill in `folder`. Never throws: what is wrong is in `problems`.
    public init(_ folder: URL) {
        var reader = Reader(root: folder)
        reader.read("")
        files = reader.files
        fingerprint = Self.fingerprint(of: reader.files)
        var problems = reader.problems, notes: [SkillNote] = []
        guard let file = files["SKILL.md"] else {
            if problems.isEmpty {
                problems = [SkillProblem(.noSkillFile, "There is no file named SKILL.md in this folder.")]
            }
            (document, self.problems, self.notes) = (nil, problems, [])
            return
        }
        let (read, faults) = SkillDocument.read(file)
        problems += faults
        // The card shows only the instructions, so the person would not see
        // it here either. What is not text the model cannot read.
        for path in files.keys.filter({ Self.isIn("references/", $0) }).sorted() {
            guard let text = files[path].flatMap({ String(data: $0, encoding: .utf8) }),
                  let line = SkillDocument.lineWithHiddenCharacters(SkillDocument.withoutWindowsMarks(text))
            else { continue }
            problems.append(SkillProblem(.hiddenCharacters, "Line \(line) of “\(path)” has characters nobody can see. "
                + "They could hide instructions, so remove them."))
        }
        if let read {
            for target in Self.links(in: read.instructions) {
                switch Self.path(of: target) {
                case nil:
                    problems.append(SkillProblem(.linkLeavesFolder, "The instructions link to “\(target)”, which is "
                        + "outside the skill's folder."))
                case let path? where !Self.isIn("references/", path) || files[path] == nil:
                    notes.append(SkillNote(.unreadableLink, "The instructions link to “\(target)”, which Mference "
                        + "can't read. Only files under references/ can be read."))
                default: break
                }
            }
            if read.name != folder.lastPathComponent {
                notes.append(SkillNote(.folderName, "The folder should have the skill's name, “\(read.name)”."))
            }
            if files.keys.contains(where: { Self.isIn("scripts/", $0) }) {
                notes.append(SkillNote(.scripts, "Includes scripts. Mference doesn't run them."))
            }
        }
        document = problems.isEmpty ? read : nil
        self.problems = problems
        self.notes = notes
    }

    /// Where the Markdown links of `text` go, web addresses and places in the
    /// same page aside.
    private static func links(in text: String) -> [String] {
        // [text](place), [text](<a place>), [text]: place, <file:place> and
        // href="place".
        let forms = #/
            \]\(\s*(?:<([^<>\n]*)>|((?:[^\s()]|\([^\s()]*\))+))
            | (?m:^)[\ ]{0,3}\[[^\]\n]+\]:[\ \t]*<?([^\s>]+)
            | <([Ff][Ii][Ll][Ee]:[^>\s]*)>
            | (?:href|src)\s*=\s*["']?([^"'\s>]+)
            /#
        return text.matches(of: forms).compactMap { match in
            let found = match.output
            return (found.1 ?? found.2 ?? found.3 ?? found.4 ?? found.5).map(String.init)
        }.filter { target in
            guard !target.isEmpty, target.first != "#" else { return false }
            guard let scheme = target.prefixMatch(of: /([A-Za-z][A-Za-z0-9+.\-]*):/) else { return true }
            return scheme.output.1.lowercased() == "file"
        }
    }

    /// The path a link names inside the folder; nil when it leaves it.
    static func path(of link: String) -> String? {
        let bare = String(link.prefix { $0 != "#" && $0 != "?" })
        guard let path = bare.removingPercentEncoding, !path.hasPrefix("/"), !path.hasPrefix("~"),
              !path.lowercased().hasPrefix("file:"), !path.contains("\\") else { return nil }
        var parts: [Substring] = []
        for part in path.split(separator: "/") where part != "." {
            if part != ".." {
                parts.append(part)
            } else if parts.popLast() == nil {
                return nil
            }
        }
        return parts.joined(separator: "/")
    }

    /// Walks the folder. A link is read as the file it points to when that
    /// is inside the folder, and is a problem otherwise.
    private struct Reader {
        let root: URL
        var files: [String: Data] = [:]
        var problems: [SkillProblem] = []
        private var bytes = 0
        private var entries = 0

        init(root: URL) { self.root = root.resolvingSymlinksInPath() }

        /// Whether to go on: not after there is too much.
        @discardableResult
        mutating func read(_ folder: String) -> Bool {
            let manager = FileManager.default
            let names: [String]
            do {
                names = try manager.contentsOfDirectory(atPath: root.appending(path: folder).path)
            } catch {
                if !folder.isEmpty {
                    problems.append(.unreadable(folder))
                } else if (error as? CocoaError)?.code == .fileReadNoPermission {
                    problems.append(SkillProblem(.notText, "This folder can't be read."))
                }
                return true
            }
            for name in names.sorted() where name.utf8.first != UInt8(ascii: ".") {
                entries += 1
                guard entries <= SkillFolder.entryLimit else {
                    problems.append(SkillProblem(.tooManyFiles, "The folder has more than 1,000 files and folders."))
                    return false
                }
                // Not shown, and nothing of it is read.
                guard !SkillDocument.hidesText(inName: name) else {
                    let place = folder.isEmpty ? "the skill's folder" : "“\(folder)”"
                    problems.append(SkillProblem(.hiddenCharacters, "A name in \(place) has characters nobody can see. "
                        + "Rename it."))
                    continue
                }
                let path = folder.isEmpty ? name : folder + "/" + name
                var url = root.appending(path: path)
                var type = (try? manager.attributesOfItem(atPath: url.path))?[.type] as? FileAttributeType
                if type == .typeSymbolicLink {
                    url = url.resolvingSymlinksInPath()
                    type = (try? manager.attributesOfItem(atPath: url.path))?[.type] as? FileAttributeType
                    guard type == .typeRegular, url.path.hasPrefix(root.path + "/") else {
                        problems.append(SkillProblem(.linkLeavesFolder, "“\(path)” is a link to something outside the "
                            + "skill's folder, or to another folder. Put the file itself there."))
                        continue
                    }
                }
                if type == .typeDirectory {
                    guard read(path) else { return false }
                } else if type == .typeRegular {
                    guard add(url, as: path) else { return false }
                } else if type == nil {
                    problems.append(.unreadable(path))
                }
            }
            return true
        }

        private mutating func add(_ url: URL, as path: String) -> Bool {
            guard files.count < SkillFolder.fileLimit else {
                problems.append(SkillProblem(.tooManyFiles, "The folder has more than 200 files."))
                return false
            }
            let room = SkillFolder.byteLimit - bytes
            guard let handle = try? FileHandle(forReadingFrom: url) else {
                problems.append(.unreadable(path))
                return true
            }
            defer { try? handle.close() }
            let data: Data
            do {
                // Nil at the end of the file: it is empty.
                data = try handle.read(upToCount: room + 1) ?? Data()
            } catch {
                problems.append(.unreadable(path))
                return true
            }
            guard data.count <= room else {
                problems.append(SkillProblem(.tooLarge, "The folder is larger than 5 MB."))
                return false
            }
            bytes += data.count
            files[path] = data
            return true
        }
    }
}
