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

    /// Source data only. Render as literal values, never as Markdown or instructions.
    public struct IdentifierRow: Hashable, Sendable {
        public let code: String
        /// Logical records, starting with the header at 1.
        public let sheetRow: Int
        /// Zero-based index into both headers and cells.
        public let keyColumn: Int
        public let headers: [String]
        public let cells: [String]
    }

    /// Return all requested records in question order or none if the source
    /// or binding is ambiguous. This does not decide the person's intent.
    public func identifierRows(in question: String) -> [IdentifierRow] {
        guard let (separator, codes) = identifierRequest(question, extra: "¿¡，、；：？！。「」『』"),
              !text.unicodeScalars.contains(where: { scalar in
                  switch scalar.value {
                  case 0...8, 11...12, 14...31, 127...159, 0x2028...0x202e, 0x2066...0x2069: true
                  default: false
                  }
              }) else { return [] }
        var requested = Set<String>()
        let order = codes.map { $0.0.uppercased() }.filter { requested.insert($0).inserted }
        var headers = [String]()
        var seen = [Int: Set<String>]()
        var duplicates = Set<Int>()
        var matches = [String: IdentifierRow]()
        var matchColumn: Int?
        var hasTwoRecords = false
        let complete = visitTable(separator: separator, firstOnly: false) { number, fields in
            if number == 1 {
                // Invisible format characters cannot distinguish columns.
                // Keep the original spelling for display and exact values.
                let labels = fields.map { field in
                    let visible = field.unicodeScalars.filter { !$0.properties.isDefaultIgnorableCodePoint }
                    return String(visible).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                }
                guard !labels.contains(""), Set(labels).count == labels.count,
                      labels.allSatisfy({ Self.codeFamily($0) == nil }),
                      Self.literalFields(fields) else { return false }
                headers = fields
                return true
            }
            // A second code column is ambiguous even if it has a different
            // family. Only keep candidate columns and the requested records.
            for i in fields.indices {
                let value = fields[i]
                guard Self.codeFamily(value) != nil else {
                    if seen[i] != nil { seen[i] = nil }
                    continue
                }
                let id = value.uppercased()
                if number == 2 || seen[i] != nil {
                    if !seen[i, default: []].insert(id).inserted { duplicates.insert(i) }
                }
                guard requested.contains(id) else { continue }
                guard matchColumn == nil || matchColumn == i, matches[id] == nil,
                      Self.literalFields(fields) else { return false }
                matchColumn = i
                matches[id] = IdentifierRow(code: value, sheetRow: number, keyColumn: i,
                                             headers: headers, cells: fields)
            }
            hasTwoRecords = number >= 3
            return !seen.isEmpty
        }
        guard complete, hasTwoRecords, let column = matchColumn, seen.count == 1, seen[column] != nil,
              !duplicates.contains(column), matches.count == order.count else { return [] }
        return order.compactMap { matches[$0] }
    }

    /// Do not promote control tokens, links or fenced content into the
    /// derived evidence. The attachment itself remains byte-for-byte intact.
    private static func literalFields(_ fields: [String]) -> Bool {
        fields.allSatisfy { value in
            !value.contains(where: { "[]<>".contains($0) }) && !value.contains("~~~")
                && !value.contains("\u{0060}")
        }
    }

    private func identifierRequest(_ question: String, extra: String = "")
        -> (Unicode.Scalar, [(String, String)])? {
        let ext = (filename as NSString).pathExtension.lowercased()
        guard kind == .document, !truncated, ext == "csv" || ext == "tsv",
              !question.isEmpty, question.utf8.count <= 32_768,
              text.utf8.count <= 512 * 1_024 else { return nil }

        let words = question.split { $0.isWhitespace || ",;:?!()[]{}‘’“”\"".contains($0) || extra.contains($0) }
        let codes = words.compactMap { word -> (String, String)? in
            let code = String(word.last == "." ? word.dropLast() : word)
            return Self.codeFamily(code).map { (code, $0) }
        }
        guard !codes.isEmpty, codes.count <= 16 else { return nil }
        return (ext == "csv" ? "," : "\t", codes)
    }

    /// Match codes only in a complete, consistently shaped export. Skip
    /// codes from unrelated families, e.g. an order code in a staff list.
    public func identifierChecks(in question: String) -> [IdentifierCheck] {
        guard let (separator, codes) = identifierRequest(question) else { return [] }
        let requested = Set(codes.map { $0.0.uppercased() })
        guard let keys = firstColumn(separator: separator, requested: requested) else { return [] }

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

    private func firstColumn(separator: Unicode.Scalar, requested: Set<String>)
        -> (counts: [String: Int], families: Set<String>, rows: [String: [Int]])? {
        var counts = [String: Int](), families = Set<String>()
        var rows = [String: [Int]]()
        let complete = visitTable(separator: separator, firstOnly: true) { number, fields in
            let key = fields[0].trimmingCharacters(in: .whitespaces)
            if number == 1 { return !key.isEmpty && Self.codeFamily(key) == nil }
            guard let family = Self.codeFamily(key) else { return false }
            let id = key.uppercased()
            counts[id, default: 0] += 1
            if requested.contains(id), counts[id, default: 0] <= 4 {
                rows[id, default: []].append(number)
            }
            families.insert(family)
            return true
        }
        return !complete || counts.isEmpty ? nil : (counts, families, rows)
    }

    /// Stream logical records. Validate the full shape even for a first-column
    /// notice. Doubled quotes are escapes, not the end of a quoted cell.
    private func visitTable(separator: Unicode.Scalar, firstOnly: Bool,
                            visit: (Int, [String]) -> Bool) -> Bool {
        let input = text.unicodeScalars
        var cursor = input.startIndex
        var number = 0
        var width: Int?
        while cursor != input.endIndex {
            var fields = [String]()
            var count = 0
            while true {
                guard firstOnly || count < 64 else { return false }
                let quoted = cursor != input.endIndex && input[cursor] == "\""
                if quoted { input.formIndex(after: &cursor) }
                let start = cursor
                var end = cursor
                var escaped = false
                if quoted {
                    while true {
                        guard let quote = input[cursor...].firstIndex(of: "\"") else { return false }
                        end = quote
                        cursor = input.index(after: quote)
                        guard cursor != input.endIndex, input[cursor] == "\"" else { break }
                        escaped = true
                        input.formIndex(after: &cursor)
                    }
                } else {
                    while cursor != input.endIndex, input[cursor] != separator,
                          input[cursor] != "\r", input[cursor] != "\n" {
                        guard input[cursor] != "\"" else { return false }
                        input.formIndex(after: &cursor)
                    }
                    end = cursor
                }
                if !firstOnly || count == 0 {
                    let value = String(input[start..<end])
                    fields.append(escaped ? value.replacingOccurrences(of: "\"\"", with: "\"") : value)
                }
                count += 1
                if cursor == input.endIndex { break }
                let delimiter = input[cursor]
                input.formIndex(after: &cursor)
                if delimiter == "\r" {
                    if cursor != input.endIndex, input[cursor] == "\n" { input.formIndex(after: &cursor) }
                    break
                }
                if delimiter == "\n" { break }
                guard delimiter == separator else { return false }
            }
            guard count >= 2, width == nil || count == width else { return false }
            width = count
            number += 1
            guard visit(number, fields) else { return false }
        }
        return number > 1
    }
}
