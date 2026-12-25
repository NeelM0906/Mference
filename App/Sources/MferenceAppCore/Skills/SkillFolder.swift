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
            (document, self.problems, self.notes) = (nil, Array(problems.prefix(20)), [])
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
                problems.append(SkillProblem(.linkLeavesFolder, "“\(path)” links to “\(Self.short(outside))”, which is outside "
                    + "the skill's folder."))
            }
        }
        if let read {
            for target in Self.links(in: read.instructions) {
                switch Self.path(of: target) {
                case nil:
                    problems.append(SkillProblem(.linkLeavesFolder, "The instructions link to “\(Self.short(target))”, which is "
                        + "outside the skill's folder."))
                case let path? where !Self.isIn("references/", path) || files[path] == nil:
                    notes.append(SkillNote(.unreadableLink, "The instructions link to “\(Self.short(target))”, which Mference "
                        + "can't read. Only files under references/ can be read."))
                default: break
                }
            }
            notes = Array(notes.prefix(20))
            if read.name != folder.lastPathComponent {
                notes.append(SkillNote(.folderName, "The folder should have the skill's name, “\(read.name)”."))
            }
            if files.keys.contains(where: { Self.isIn("scripts/", $0) }) {
                notes.append(SkillNote(.scripts, "Includes scripts. Mference doesn't run them."))
            }
        }
        document = problems.isEmpty ? read : nil
        self.problems = Array(problems.prefix(20))
        self.notes = notes
    }

    /// Where the Markdown links of `text` go, web addresses, places in the same
    /// page and what stands in code aside. By hand and in one pass: a pattern took a minute for
    /// a large file. `LINK` in Scripts/check_skill.py finds the same.
    static func links(in text: String) -> [String] {
        let written = Array(text.utf8), bytes = withoutCode(written), end = bytes.count
        var found: [String] = [], at = 0
        func isSpace(_ byte: UInt8) -> Bool { byte == 0x20 || (0x09...0x0D).contains(byte) }
        func skip(_ start: Int, while isPart: (UInt8) -> Bool) -> Int {
            var index = start
            while index < end, isPart(bytes[index]) { index += 1 }
            return index
        }
        func has(_ index: Int, _ sign: Unicode.Scalar) -> Bool { index < end && bytes[index] == UInt8(ascii: sign) }
        func isFile(_ index: Int) -> Bool {
            index + 5 <= end && String(decoding: bytes[index..<index + 5], as: UTF8.self).lowercased() == "file:"
        }
        /// "<a place>": the place, when it starts at `start`.
        func inAngles(_ start: Int) -> Range<Int>? {
            guard has(start, "<") else { return nil }
            let close = skip(start + 1) { $0 != 0x3C && $0 != 0x3E && $0 != 0x0A }
            return has(close, ">") ? start + 1..<close : nil
        }

        /// The place named by the link that opens at `at`, and where its
        /// opening ends: a link inside another one is found too.
        func link() -> (place: Range<Int>, opening: Int)? {
            switch bytes[at] {
            case UInt8(ascii: "]") where has(at + 1, "("):
                // [text](<a place>) and [text](place), with (pairs) in it.
                let start = skip(at + 2, while: isSpace)
                if let place = inAngles(start) { return (place, at + 2) }
                func isPlain(_ byte: UInt8) -> Bool { !isSpace(byte) && byte != 0x28 && byte != 0x29 }
                var index = skip(start, while: isPlain)
                while has(index, "(") {
                    let close = skip(index + 1, while: isPlain)
                    guard has(close, ")") else { break }
                    index = skip(close + 1, while: isPlain)
                }
                return index > start && !has(start, "[") ? (start..<index, at + 2) : nil
            case UInt8(ascii: "["), 0x20:
                // [text]: place, on a line of its own, a title aside.
                guard at == 0 || bytes[at - 1] == 0x0A else { return nil }
                let open = skip(at) { $0 == 0x20 }
                guard open - at <= 3, has(open, "["), !has(open + 1, "^") else { return nil }
                let close = skip(open + 1) { $0 != 0x5D && $0 != 0x0A }
                guard close > open + 1, has(close, "]"), has(close + 1, ":") else { return nil }
                func isBlank(_ byte: UInt8) -> Bool { byte == 0x20 || byte == 0x09 }
                let start = skip(close + 2, while: isBlank), angles = inAngles(start)
                let place = angles ?? start..<skip(start) { !isSpace($0) }
                let after = skip(angles == nil ? place.upperBound : place.upperBound + 1, while: isBlank)
                guard angles != nil || (!place.isEmpty && !has(start, "<") && !has(start, "[")),
                      after == end || ["\"", "'", "(", "\n"].contains(where: { has(after, $0) }) else { return nil }
                return (place, close + 2)
            case UInt8(ascii: "<") where isFile(at + 1):
                let close = skip(at + 1) { !isSpace($0) && $0 != 0x3C && $0 != 0x3E }
                return has(close, ">") ? (at + 1..<close, at + 1) : nil
            default: return nil
            }
        }

        while at < end {
            guard let link = link() else {
                at += 1
                continue
            }
            at = link.opening
            // Code inside a place is part of the place.
            let place = written[link.place]
            guard let first = place.first, first != UInt8(ascii: "#") else { continue }
            let scheme = place.prefix { byte in
                (0x61...0x7A).contains(byte | 0x20) || (0x30...0x39).contains(byte) || [0x2B, 0x2D, 0x2E].contains(byte)
            }
            // Another scheme than "file" is a web address or the like.
            if (0x61...0x7A).contains(first | 0x20), scheme.endIndex < place.endIndex,
               place[scheme.endIndex] == UInt8(ascii: ":"), !isFile(link.place.lowerBound) { continue }
            found.append(String(decoding: place, as: UTF8.self))
        }
        return found
    }

    /// Code as a row of backticks: what a skill only shows is no link. Code is
    /// a block between fences, also inside a list or a quotation, and what
    /// begins and ends in one line.
    private static func withoutCode(_ text: [UInt8]) -> [UInt8] {
        let tick = UInt8(ascii: "`"), tilde = UInt8(ascii: "~")
        func isBlank(_ byte: UInt8) -> Bool { byte == 0x20 || byte == 0x09 }
        var bytes = text, fence: (sign: UInt8, count: Int)?, next = 0
        while next < text.count {
            let line = next..<(text[next...].firstIndex(of: 0x0A) ?? text.count)
            next = line.upperBound + 1
            var start = line.lowerBound
            while start < line.upperBound {
                if isBlank(text[start]) || text[start] == UInt8(ascii: ">") {
                    start += 1
                    continue
                }
                // "- " or "1. ". Inside a block it is code like the rest.
                let digits = text[start..<line.upperBound].prefix(10).prefix { (0x30...0x39).contains($0) }.count
                let mark = start + digits, marks = digits == 0 ? "-+*".utf8 : ".)".utf8
                guard fence == nil, digits < 10, mark + 1 < line.upperBound, marks.contains(text[mark]),
                      isBlank(text[mark + 1]) else { break }
                start = mark + 2
            }
            let sign = start < line.upperBound ? text[start] : 0
            let count = text[start..<line.upperBound].prefix { $0 == sign }.count
            let rest = text[(start + count)..<line.upperBound]
            var code = [line]
            if let open = fence {
                if sign == open.sign, count >= open.count, rest.allSatisfy({ isBlank($0) || $0 == 0x0D }) { fence = nil }
            } else if count >= 3, sign == tilde || (sign == tick && !rest.contains(tick)) {
                fence = (sign, count)
            } else {
                code = codeInLine(text[line])
            }
            for index in code.joined() { bytes[index] = tick }
        }
        return bytes
    }

    /// Where `code` stands in a line. Nowhere if a backtick is left over: code
    /// that goes on in the next line would turn what is code and what is not
    /// around.
    private static func codeInLine(_ line: ArraySlice<UInt8>) -> [Range<Int>] {
        let tick = UInt8(ascii: "`")
        var runs: [Range<Int>] = [], found: [Range<Int>] = [], at = line.startIndex
        while let start = line[at...].firstIndex(of: tick) {
            at = line[start...].firstIndex { $0 != tick } ?? line.endIndex
            runs.append(start..<at)
        }
        var index = 0
        while index < runs.count {
            var open = runs[index], before = open.lowerBound
            while before > line.startIndex, line[before - 1] == UInt8(ascii: "\\") { before -= 1 }
            // After a backslash it is only a sign.
            if !(open.lowerBound - before).isMultiple(of: 2) { open = open.dropFirst() }
            if !open.isEmpty {
                guard let close = runs[(index + 1)...].firstIndex(where: { $0.count == open.count }) else { return [] }
                found.append(open.lowerBound..<runs[close].upperBound)
                index = close
            }
            index += 1
        }
        return found
    }

    /// The path a link in `file` names inside the skill's folder; nil when
    /// it leaves it. By byte: an accent after "/" makes one character with it.
    static func path(of link: String, in file: String = "SKILL.md") -> String? {
        let bare = String(Substring(link.utf8.prefix { $0 != UInt8(ascii: "#") && $0 != UInt8(ascii: "?") }))
        let path = Array((bare.removingPercentEncoding ?? bare).utf8)
        guard path.first != UInt8(ascii: "/"), path.first != UInt8(ascii: "~"),
              String(decoding: path.prefix(5), as: UTF8.self).lowercased() != "file:" else { return nil }
        var parts = Array(file.utf8).split(separator: UInt8(ascii: "/")).dropLast()
        for part in path.split(whereSeparator: { $0 == UInt8(ascii: "/") || $0 == UInt8(ascii: "\\") })
        where !part.elementsEqual(".".utf8) {
            if !part.elementsEqual("..".utf8) {
                parts.append(part)
            } else if parts.popLast() == nil {
                return nil
            }
        }
        return parts.map { String(decoding: $0, as: UTF8.self) }.joined(separator: "/")
    }

    /// Enough of a link to find it again.
    private static func short(_ link: String) -> String {
        let start = String(String.UnicodeScalarView(link.unicodeScalars.prefix(100)))
        return start.utf8.count == link.utf8.count ? link : start + "…"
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
                        problems.append(SkillProblem(.linkLeavesFolder, "“\(path)” is a link to something that is not "
                            + "a file in the skill's folder. Put the file itself there."))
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
