import Foundation

extension ChatAttachment {
    /// A checkable fact about a code typed by the user. Never repeat a
    /// value from a file as an instruction or infer any of the other cells.
    public struct IdentifierCheck: Hashable, Sendable {
        public let code: String
        public let count: Int

        fileprivate let sheetRows: [Int]

        public var summary: String {
            guard !sheetRows.isEmpty else { return fact }
            let positions = sheetRows.map { String($0) }.joined(separator: ", ")
            let suffix = sheetRows.count < count ? ", …" : ""
            return fact + " Sheet rows \(positions)\(suffix) (header in row 1)."
        }

        fileprivate var fact: String {
            count == 0 ? "No exact match in the first column for \(code)."
                       : "\(code) matches \(count) rows in the first column."
        }
    }

    /// Match codes only in a complete, consistently shaped export. Skip
    /// codes from unrelated families, e.g. an order code in a staff list.
    public func identifierChecks(in question: String) -> [IdentifierCheck] {
        let ext = (filename as NSString).pathExtension.lowercased()
        guard kind == .document, !truncated, ext == "csv" || ext == "tsv",
              !question.isEmpty, question.utf8.count <= 32_768,
              text.utf8.count <= 512 * 1_024 else { return [] }

        let words = question.split { $0.isWhitespace || ",;:?!()[]{}‘’“”\"".contains($0) }
        let codes = words.compactMap { word -> (String, String)? in
            let code = String(word.last == "." ? word.dropLast() : word)
            return Self.codeFamily(code).map { (code, $0) }
        }
        guard !codes.isEmpty, codes.count <= 16 else { return [] }
        let requested = Set(codes.map { $0.0.uppercased() })
        guard let keys = firstColumn(separator: ext == "csv" ? "," : "\t", requested: requested) else { return [] }

        let unique = keys.counts.values.allSatisfy { $0 == 1 }
        var seen = Set<String>()
        return codes.compactMap { code, family in
            let id = code.uppercased()
            let count = keys.counts[id] ?? 0
            guard keys.families.contains(family), seen.insert(id).inserted,
                  count > 1 || (count == 0 && unique && keys.counts.count >= 2) else { return nil }
            return IdentifierCheck(code: code, count: count, sheetRows: keys.rows[id] ?? [])
        }
    }

    func identifierNote(in question: String, budget: Int) -> String? {
        guard text.count < budget else { return nil }
        let checks = identifierChecks(in: question)
        guard !checks.isEmpty else { return nil }
        var parts = ["Mference checked the complete table locally."]
        var instructions = [String]()
        let missing = checks.filter { $0.count == 0 }.map(\.code)
        if !missing.isEmpty {
            parts.append("No exact match in the first column for \(missing.joined(separator: ", ")).")
            instructions.append("Report those codes as absent. Longer codes and mentions in comments do not supply any details for them.")
        }
        let duplicates = checks.filter { $0.count > 1 }
        if !duplicates.isEmpty {
            parts += duplicates.map(\.fact)
            instructions.append("Report each match separately and explain the ambiguity.")
        }
        parts.append("Only for a lookup by first-column code, follow this guidance.")
        let note = (parts + instructions).joined(separator: " ")
        return note.count + 2 <= budget - text.count ? note : nil
    }

    private static func codeFamily(_ value: String) -> String? {
        guard (4...48).contains(value.utf8.count), value.first?.isLetter == true,
              value.last?.isNumber == true || value.last?.isLetter == true,
              value.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_" || $0 == "-") }),
              let number = value.firstIndex(where: \.isNumber) else { return nil }
        return value[..<number].uppercased()
    }

    /// Read only the first field but check the shape of every record. A
    /// line inside a quoted cell must never become a second identifier.
    private func firstColumn(separator: Character, requested: Set<String>)
        -> (counts: [String: Int], families: Set<String>, rows: [String: [Int]])? {
        var counts = [String: Int](), families = Set<String>()
        var rows = [String: [Int]]()
        var row = 1
        var width: Int?
        var cursor = text.startIndex
        while cursor != text.endIndex {
            var fields = 0
            var key = ""
            while true {
                let quoted = cursor != text.endIndex && text[cursor] == "\""
                if quoted { text.formIndex(after: &cursor) }
                let start = cursor
                var end = cursor
                if quoted {
                    while true {
                        guard let quote = text[cursor...].firstIndex(of: "\"") else { return nil }
                        end = quote
                        cursor = text.index(after: quote)
                        guard cursor != text.endIndex, text[cursor] == "\"" else { break }
                        text.formIndex(after: &cursor)
                    }
                } else {
                    while cursor != text.endIndex, text[cursor] != separator, !text[cursor].isNewline {
                        guard text[cursor] != "\"" else { return nil }
                        text.formIndex(after: &cursor)
                    }
                    end = cursor
                }
                if fields == 0 { key = text[start..<end].trimmingCharacters(in: .whitespaces) }
                fields += 1
                if cursor == text.endIndex { break }
                let delimiter = text[cursor]
                text.formIndex(after: &cursor)
                if delimiter.isNewline { break }
                guard delimiter == separator else { return nil }
            }
            guard fields >= 2 else { return nil }
            if let width {
                guard fields == width, let family = Self.codeFamily(key) else { return nil }
                // Count records, not line breaks inside quoted cells. Keep
                // only a few locations for the local notice, never cell text.
                row += 1
                let id = key.uppercased()
                counts[id, default: 0] += 1
                if requested.contains(id), counts[id, default: 0] <= 4 {
                    rows[id, default: []].append(row)
                }
                families.insert(family)
            } else {
                guard !key.isEmpty, Self.codeFamily(key) == nil else { return nil }
                width = fields
            }
        }
        return counts.isEmpty ? nil : (counts, families, rows)
    }
}
