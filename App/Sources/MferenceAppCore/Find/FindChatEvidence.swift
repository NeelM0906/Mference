import Foundation

/// Rank the strong Find matches for chat using only what the model can see.
/// No assumptions about the account holder, file owner or author.
struct FindChatEvidence {
    let file: FindResult
    let passage: String
    let additional: [String]
    let note: String
    let needsVerification: Bool
    let mentionsRevision: Bool
    private let priority: Int

    private static let markers: Set<String> = [
        "draft", "template", "placeholder", "specimen", "example", "sample",
    ]
    private static let roles: Set<String> = [
        "applicant", "beneficiary", "holder", "owner", "passenger", "patient", "recipient", "traveler", "traveller",
    ]
    private static let revisionTerms: Set<String> = [
        "change", "changed", "latest", "move", "moved", "replace", "replacement",
        "reschedule", "rescheduled", "revised", "revision", "update", "updated",
    ]

    private static func words(_ text: String) -> [String] {
        FindText.words(text.replacingOccurrences(of: "-", with: " ").replacingOccurrences(of: "’", with: "'"))
    }

    private init(_ file: FindResult, query: Set<String>, subject: [String]) {
        self.file = file
        let passage = file.passage.isEmpty
            ? String(file.hit.prefix(FilesToolbox.passageCharacters))
            : FindText.window(of: file.passage, matches: file.matches, best: file.bestMatch,
                              budget: FilesToolbox.passageCharacters)
        self.passage = passage
        let additional = file.otherPassages.map { other in
            FindText.window(of: other.text, matches: other.matches, best: other.bestMatch,
                            budget: other.nearestInMeaning ? FilesToolbox.passageCharacters
                                                           : FilesToolbox.otherPassageCharacters)
        }
        self.additional = additional
        var notes: [String] = []
        let noText = passage.isEmpty && additional.isEmpty
        if noText { notes.append("no passage") }
        let excerpts = [passage] + additional
        // A full name in a filename or split across separate excerpts does
        // not count as a mention. Even a mention cannot establish a role.
        let missing = !subject.isEmpty && !excerpts.contains { text in
            Self.words(text).contains(subject)
        }
        if !subject.isEmpty {
            notes.append(missing ? "requested name absent from excerpts" : "name mentioned, check role")
        }
        // A payer, sender or contact can be named on someone else's record.
        // Restrict this cue to roles explicitly requested and labelled in text.
        let roles = Self.roles.intersection(query)
        var matchingRole = false
        var otherRole = false
        if !missing, !subject.isEmpty, !roles.isEmpty {
            for line in excerpts.flatMap({ $0.split(whereSeparator: \.isNewline) }) {
                guard let colon = line.firstIndex(of: ":"),
                      let label = Self.words(String(line[..<colon])).last, roles.contains(label) else { continue }
                let value = Self.words(String(line[line.index(after: colon)...]))
                if value.starts(with: subject) { matchingRole = true }
                else if !value.isEmpty { otherRole = true }
            }
        }
        let roleMismatch = otherRole && !matchingRole
        if roleMismatch { notes.append("requested name missing from the role field") }
        // This is only a reason to inspect the wording. Neither modification
        // time nor a single revision phrase proves which terms are current.
        mentionsRevision = excerpts.contains { text in
            text.lowercased().contains(/\b(?:this replaces|supersedes|rescheduled (?:to|for)|moved (?:to|from)|revised date|corrected version)\b/)
        }
        if mentionsRevision { notes.append("revision language, check what changed") }
        // Label the observable filename cue, never assert a document's status.
        let marker = Self.words(file.url.deletingPathExtension().lastPathComponent)
            .first(where: Self.markers.contains)
        if let marker { notes.append("filename includes “\(marker)”") }
        note = notes.isEmpty ? "" : ", " + notes.joined(separator: ", ")
        needsVerification = missing || roleMismatch || noText || marker != nil
        let unsolicited = marker.map { !query.contains($0) && !query.contains($0 + "s") } ?? false
        let lookingForRevision = !subject.isEmpty || !query.isDisjoint(with: Self.revisionTerms)
        if noText { priority = 5 }
        else if missing || roleMismatch { priority = 4 }
        else if unsolicited { priority = 3 }
        else if mentionsRevision && lookingForRevision { priority = 0 }
        else if matchingRole { priority = 1 }
        else { priority = 2 }
    }

    /// A converted sibling (e.g. report.docx.md) may have a different byte
    /// hash. Collapse only repeated excerpts within one directory and stem.
    /// Keep changes to numbers, punctuation, names and additional pages.
    private var family: URL {
        let stem = file.url.deletingPathExtension()
        if file.kind == .text, FindKind.of(stem)?.filter == .documents {
            return stem.deletingPathExtension()
        }
        return stem
    }

    private var excerpts: Set<String> {
        Set(([passage] + additional).map { text in
            text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        })
    }

    static func select(_ hits: [FindResult], query: String, subject: String) -> [Self] {
        let terms = Set(words(query))
        let name = words(subject)
        // Swift's stable sort preserves Find's ranking within each group.
        let ranked = hits.map { Self($0, query: terms, subject: name) }.sorted { $0.priority < $1.priority }
        var selected: [Self] = []
        for item in ranked {
            if item.file.kind.filter == .documents, !item.passage.isEmpty,
               let index = selected.firstIndex(where: { other in
                   other.file.kind.filter == .documents && other.family == item.family
                       && other.file.url.pathExtension != item.file.url.pathExtension
                       && (other.excerpts.isSubset(of: item.excerpts) || item.excerpts.isSubset(of: other.excerpts))
               }) {
                if item.excerpts.count > selected[index].excerpts.count { selected[index] = item }
                continue
            }
            selected.append(item)
        }
        return Array(selected.prefix(FilesToolbox.resultsPerSearch))
    }
}
