import Foundation

extension SelectedEvidence {
    public enum Operation: Sendable {
        case sum
        /// Last data row minus first data row, without sorting.
        case delta
    }

    public enum CalculationError: LocalizedError, Equatable, Sendable {
        case partialSource, malformedTable, missingColumn, ambiguousColumn
        case invalidNumber(row: Int)
        case insufficientRows, precisionLoss, noMatch

        public var errorDescription: String? {
            switch self {
            case .partialSource: "Select the complete table before calculating."
            case .malformedTable: "Check the table header, quoting and column count in each row."
            case .missingColumn: "Choose an existing column by its full name."
            case .ambiguousColumn: "Give the selected column a unique name."
            case .invalidNumber(let row): "Use a plain decimal number in row \(row), counting the header as row 1."
            case .insufficientRows: "Select at least one data row for a sum or two for a change."
            case .precisionLoss: "The result exceeds the available decimal precision."
            case .noMatch: "No rows matched the exact value. Check capitalization and spaces."
            }
        }
    }

    public struct TableFilter: Sendable {
        let column: String
        let value: String

        public init(column: String, value: String) {
            self.column = column
            self.value = value
        }
    }

    public struct Calculation: Sendable {
        public let value: Decimal
        /// Logical record numbers, counting the header as 1. Quoted
        /// multiline fields do not change the numbering.
        public let rows: [Int]
    }

    public static func calculate(_ operation: Operation, column: String, in source: SelectedSource)
        throws(CalculationError) -> Decimal {
        try calculation(operation, column: column, in: source, matching: nil).value
    }

    /// One complete CSV, TSV or single column with a header. Validate the
    /// shape of all records and each included value. Never execute formulas.
    public static func calculation(_ operation: Operation, column: String, in source: SelectedSource,
                                   matching filter: TableFilter?) throws(CalculationError) -> Calculation {
        guard !source.isPartial else { throw .partialSource }
        var table = Table(input: source.text[...])
        let header = try table.nextRow()
        func position(_ column: String) throws(CalculationError) -> Int {
            let name = columnName(column)
            let matches = header.indices.filter { columnName(header[$0]) == name }
            guard !name.isEmpty, let index = matches.first else { throw .missingColumn }
            guard matches.count == 1 else { throw .ambiguousColumn }
            return index
        }
        let index = try position(column)
        let key: Int? = if let filter { try position(filter.column) } else { nil }

        var row = 1
        var rows = [Int]()
        var first = Decimal.zero
        var last = Decimal.zero
        var sum = Decimal.zero
        while !table.input.isEmpty {
            let fields = try table.nextRow()
            row += 1
            guard fields.count == header.count else { throw .malformedTable }
            if let key, let filter, !fields[key].utf8.elementsEqual(filter.value.utf8) { continue }
            let cell = fields[index].trimmingCharacters(in: .whitespaces)
            guard cell.utf8.count <= 40, cell.wholeMatch(of: /[+-]?[0-9]+(?:\.[0-9]+)?/) != nil,
                  cell.filter(\.isNumber).count <= 38,
                  let value = Decimal(string: cell, locale: Locale(identifier: "en_US_POSIX")) else {
                throw .invalidNumber(row: row)
            }
            if rows.isEmpty { first = value }
            rows.append(row)
            last = value
            if case .sum = operation {
                var previous = sum
                guard NSDecimalAdd(&sum, &previous, &last, .plain) == .noError else { throw .precisionLoss }
            }
        }
        guard !rows.isEmpty else { throw filter == nil ? .insufficientRows : .noMatch }
        if case .sum = operation { return Calculation(value: sum, rows: rows) }
        guard rows.count >= 2 else { throw .insufficientRows }
        var delta = Decimal.zero
        guard NSDecimalSubtract(&delta, &last, &first, .plain) == .noError else { throw .precisionLoss }
        return Calculation(value: delta, rows: [rows[0], rows[rows.count - 1]])
    }

    private static func columnName(_ string: String) -> String {
        let visible = string.unicodeScalars.filter { !$0.properties.isDefaultIgnorableCodePoint }
        return String(visible).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Keep CSV boundaries distinct from thousands separators when reviewing
    /// numbers. Quoted commas and commas inside TSV cells remain literal.
    static func separatingTableCells(in text: String) -> String {
        guard text.contains(",") else { return text }
        var table = Table(input: text[...])
        guard let first = try? table.nextRow(), table.separator == "," else { return text }
        var rows = [first.joined(separator: "\t")]
        while !table.input.isEmpty {
            guard let row = try? table.nextRow(), row.count == first.count else { return text }
            rows.append(row.joined(separator: "\t"))
        }
        // A lone labeled record such as "North,1,234" is ambiguous.
        // Keep the cells separate but preserve ordinary grouped prose.
        if rows.count == 1 {
            guard first.count >= 3, first[0].last?.isLetter == true,
                  first.dropFirst().allSatisfy({ $0.wholeMatch(of: /[0-9]+/) != nil }) else { return text }
        }
        return rows.joined(separator: "\n")
    }

    /// Infer a delimiter only outside quoted header fields. A Swift Character
    /// treats CRLF as one newline. Preserve empty fields, including trailing ones.
    private struct Table {
        var input: Substring
        var separator: Character?
        var readingHeader = true

        mutating func nextRow() throws(CalculationError) -> [String] {
            var fields = [String]()
            while true {
                var field = ""
                if input.first == "\"" {
                    input.removeFirst()
                    while true {
                        guard let character = input.popFirst() else { throw .malformedTable }
                        if character == "\"" {
                            if input.first != "\"" { break }
                            input.removeFirst()
                        }
                        field.append(character)
                    }
                } else {
                    while let character = input.first, !character.isNewline,
                          character != "\t", character != "," || (!readingHeader && separator == "\t") {
                        guard character != "\"" else { throw .malformedTable }
                        field.append(input.removeFirst())
                    }
                }
                fields.append(field)
                guard let delimiter = input.popFirst(), !delimiter.isNewline else {
                    readingHeader = false
                    return fields
                }
                guard delimiter == "," || delimiter == "\t" else { throw .malformedTable }
                if readingHeader, separator == nil { separator = delimiter }
                guard delimiter == separator else { throw .malformedTable }
            }
        }
    }
}
