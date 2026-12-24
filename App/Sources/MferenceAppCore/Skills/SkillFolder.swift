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
    static let depthLimit = 20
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
            guard let data = files[path], let read = String(data: data, encoding: .utf8) else { continue }
            let text = SkillDocument.withoutWindowsMarks(read), name = path.lowercased()
            if let line = SkillDocument.lineWithHiddenCharacters(text) {
                problems.append(SkillProblem(.hiddenCharacters, "Line \(line) of “\(path)” has characters nobody can "
                    + "see. They could hide instructions, so remove them."))
            }
            if name.hasSuffix(".md") || name.hasSuffix(".markdown"),
               let outside = Self.links(in: text).first(where: { Self.path(of: $0, in: path) == nil }) {
                problems.append(SkillProblem(.linkLeavesFolder, "“\(path)” links to “\(outside)”, which is outside "
                    + "the skill's folder."))
            }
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
    /// same page aside. By hand and in one pass: a pattern took a minute for
    /// a large file. `LINK` in Scripts/check_skill.py finds the same.
    static func links(in text: String) -> [String] {
        let bytes = Array(text.utf8), end = bytes.count
        var found: [String] = [], at = 0
        func isSpace(_ byte: UInt8) -> Bool { byte == 0x20 || (0x09...0x0D).contains(byte) }
        func skip(_ start: Int, while isPart: (UInt8) -> Bool) -> Int {
            var index = start
            while index < end, isPart(bytes[index]) { index += 1 }
            return index
        }
        func starts(_ index: Int, _ word: StaticString) -> Bool {
            guard index + word.utf8CodeUnitCount <= end else { return false }
            return (0..<word.utf8CodeUnitCount).allSatisfy { bytes[index + $0] | 0x20 == word.utf8Start[$0] | 0x20 }
        }
        func has(_ index: Int, _ sign: Unicode.Scalar) -> Bool { index < end && bytes[index] == UInt8(ascii: sign) }

        /// The place named by the link that starts at `at`, and where it ends.
        func link() -> (place: Range<Int>, end: Int)? {
            switch bytes[at] {
            case UInt8(ascii: "]") where has(at + 1, "("):
                // [text](<a place>) and [text](place), with (pairs) in it.
                let start = skip(at + 2, while: isSpace)
                if has(start, "<") {
                    let close = skip(start + 1) { $0 != 0x3C && $0 != 0x3E && $0 != 0x0A }
                    if has(close, ">") { return (start + 1..<close, close + 1) }
                }
                func isPlain(_ byte: UInt8) -> Bool { !isSpace(byte) && byte != 0x28 && byte != 0x29 }
                var index = skip(start, while: isPlain)
                while has(index, "(") {
                    let close = skip(index + 1, while: isPlain)
                    guard has(close, ")") else { break }
                    index = skip(close + 1, while: isPlain)
                }
                return index > start ? (start..<index, index) : nil
            case UInt8(ascii: "["), 0x20:
                // [text]: place, on a line of its own.
                guard at == 0 || bytes[at - 1] == 0x0A else { return nil }
                let open = skip(at) { $0 == 0x20 }
                guard open - at <= 3, has(open, "[") else { return nil }
                let close = skip(open + 1) { $0 != 0x5D && $0 != 0x0A }
                guard close > open + 1, has(close, "]"), has(close + 1, ":") else { return nil }
                func isPlain(_ byte: UInt8) -> Bool { !isSpace(byte) && byte != 0x3E }
                let start = skip(close + 2) { $0 == 0x20 || $0 == 0x09 }
                let bare = has(start, "<") ? start + 1 : start, last = skip(bare, while: isPlain)
                return last > bare ? (bare..<last, last) : bare > start ? (start..<bare, bare) : nil
            case UInt8(ascii: "<") where starts(at + 1, "file:"):
                let close = skip(at + 1) { !isSpace($0) && $0 != 0x3C && $0 != 0x3E }
                return has(close, ">") ? (at + 1..<close, close + 1) : nil
            case UInt8(ascii: "h"), UInt8(ascii: "H"), UInt8(ascii: "s"), UInt8(ascii: "S"):
                // href="place" and src="place".
                guard starts(at, "href") || starts(at, "src") else { return nil }
                let equals = skip(at + (starts(at, "href") ? 4 : 3), while: isSpace)
                guard has(equals, "=") else { return nil }
                var start = skip(equals + 1, while: isSpace)
                if has(start, "\"") || has(start, "'") { start += 1 }
                let last = skip(start) { !isSpace($0) && $0 != 0x22 && $0 != 0x27 && $0 != 0x3E }
                return last > start ? (start..<last, last) : nil
            default: return nil
            }
        }

        while at < end {
            guard let link = link() else {
                at += 1
                continue
            }
            at = link.end
            let place = bytes[link.place]
            guard let first = place.first, first != UInt8(ascii: "#") else { continue }
            let scheme = place.prefix { byte in
                (0x61...0x7A).contains(byte | 0x20) || (0x30...0x39).contains(byte) || [0x2B, 0x2D, 0x2E].contains(byte)
            }
            // Another scheme than "file" is a web address or the like.
            if (0x61...0x7A).contains(first | 0x20), scheme.endIndex < place.endIndex,
               place[scheme.endIndex] == UInt8(ascii: ":"), !starts(link.place.lowerBound, "file:") { continue }
            found.append(String(decoding: place, as: UTF8.self))
        }
        return found
    }

    /// The path a link in `file` names inside the skill's folder; nil when
    /// it leaves it. By byte: an accent after "/" makes one character with it.
    static func path(of link: String, in file: String = "SKILL.md") -> String? {
        let bare = link.utf8.prefix { $0 != UInt8(ascii: "#") && $0 != UInt8(ascii: "?") }
        guard let path = String(Substring(bare)).removingPercentEncoding.map({ Array($0.utf8) }),
              path.first != UInt8(ascii: "/"), path.first != UInt8(ascii: "~"), !path.contains(UInt8(ascii: "\\")),
              String(decoding: path.prefix(5), as: UTF8.self).lowercased() != "file:" else { return nil }
        var parts = Array(file.utf8).split(separator: UInt8(ascii: "/")).dropLast()
        for part in path.split(separator: UInt8(ascii: "/")) where !part.elementsEqual(".".utf8) {
            if !part.elementsEqual("..".utf8) {
                parts.append(part)
            } else if parts.popLast() == nil {
                return nil
            }
        }
        return parts.map { String(decoding: $0, as: UTF8.self) }.joined(separator: "/")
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
                    guard path.utf8.count(where: { $0 == UInt8(ascii: "/") }) < SkillFolder.depthLimit else {
                        problems.append(SkillProblem(.tooManyFiles, "The folder has more than 20 folders inside each "
                            + "other."))
                        return false
                    }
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
