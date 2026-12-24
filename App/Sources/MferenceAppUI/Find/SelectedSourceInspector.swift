import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Inspect only the snapshot that was used. Searching never narrows the
/// table passed to the calculator or changes the original line numbers.
struct SelectedSourceInspector: View {
    let source: SelectedSource
    let archived: Bool
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var numbered = true
    @State private var column = ""
    @State private var filtering = false
    @State private var filterColumn = ""
    @State private var filterValue = ""
    @State private var result: String?

    static let size = CGSize(width: FindMetrics.setupMaxWidth, height: FindMetrics.setupMaxWidth)
    var status: String { archived ? "Saved copy · The original hasn’t been checked." : "Selected excerpt" }

    struct Line {
        let number: Int
        let text: String
    }

    func lines(matching query: String) -> [Line] {
        source.text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            .enumerated().compactMap { offset, text in
                let literal = String(text)
                guard query.isEmpty || literal.localizedCaseInsensitiveContains(query) else { return nil }
                return Line(number: offset + 1, text: literal)
            }
    }

    private var filter: SelectedEvidence.TableFilter? {
        filtering ? .init(column: filterColumn, value: filterValue) : nil
    }

    func calculation(_ operation: SelectedEvidence.Operation, column: String,
                     matching filter: SelectedEvidence.TableFilter? = nil) -> String {
        do {
            let receipt = try SelectedEvidence.calculation(operation, column: column, in: source, matching: filter)
            let label = switch operation {
            case .sum: "Sum"
            case .delta: "Last minus first"
            }
            let answer = label + " = " + NSDecimalNumber(decimal: receipt.value).stringValue
            guard filter != nil else { return answer }
            let visible = receipt.rows.prefix(12).map(String.init).joined(separator: ", ")
            let remainder = receipt.rows.count > 12 ? " … (\(receipt.rows.count) total)" : ""
            return answer + " · Rows " + visible + remainder
        } catch {
            return error.localizedDescription
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack {
                Text(verbatim: source.title).font(MFFont.title).accessibilityAddTraits(.isHeader)
                Spacer()
                Button("Close") { dismiss() }.buttonStyle(.mfSecondary).keyboardShortcut(.cancelAction)
            }
            Text(verbatim: "\(source.kind.rawValue.capitalized) · \(source.locator)")
                .font(MFFont.callout).foregroundStyle(MFColor.secondary)
            Text(status).font(MFFont.calloutEmphasis)
            if source.isPartial {
                Text("Partial excerpt. Some content is missing. Calculations require the complete table.")
                    .foregroundStyle(MFColor.preview)
            }
            HStack {
                TextField("Filter excerpt lines", text: $query)
                    .onChange(of: query) { if !query.isEmpty { numbered = true } }
                Toggle("Line numbers", isOn: $numbered).disabled(!query.isEmpty)
            }
            Divider()
            MFScroll {
                if !numbered && query.isEmpty {
                    Text(verbatim: source.text).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    let matches = lines(matching: query)
                    LazyVStack(alignment: .leading, spacing: MFSpacing.s) {
                        if matches.isEmpty { Text("No matching lines.").foregroundStyle(MFColor.secondary) }
                        ForEach(matches, id: \.number) { line in
                            HStack(alignment: .firstTextBaseline, spacing: MFSpacing.m) {
                                Text("\(line.number)").monospacedDigit().foregroundStyle(MFColor.secondary)
                                    .frame(minWidth: FindMetrics.stepNumber, alignment: .trailing)
                                    .accessibilityLabel("Excerpt line \(line.number)")
                                Text(verbatim: line.text).textSelection(.enabled)
                            }
                        }
                    }
                }
            }
            if !source.isPartial && (source.kind == .file || source.kind == .text) {
                Divider()
                Toggle("Match an exact value in one column", isOn: $filtering)
                    .onChange(of: filtering) { result = nil }
                if filtering {
                    HStack {
                        TextField("Filter column", text: $filterColumn)
                            .onChange(of: Array(filterColumn.utf8)) { result = nil }
                        TextField("Exact cell value", text: $filterValue)
                            .onChange(of: Array(filterValue.utf8)) { result = nil }
                    }
                    Text("Case and spaces matter. Rows count CSV or TSV records, with the header as row 1.")
                        .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                } else {
                    Text("Calculate across all rows of a CSV or TSV table.").font(MFFont.callout)
                }
                HStack {
                    TextField("Numeric column", text: $column)
                        .onChange(of: column) { result = nil }
                    Button("Sum") { result = calculation(.sum, column: column, matching: filter) }
                    Button("Last minus first") { result = calculation(.delta, column: column, matching: filter) }
                }
                .buttonStyle(.mfSecondary)
                if let result { Text(verbatim: result).font(MFFont.bodyEmphasis).textSelection(.enabled) }
            }
        }
        .font(MFFont.body)
        .foregroundStyle(MFColor.ink)
        .padding(MFSpacing.roomy)
        .frame(width: Self.size.width, height: Self.size.height)
        .background(MFColor.surface)
    }
}
