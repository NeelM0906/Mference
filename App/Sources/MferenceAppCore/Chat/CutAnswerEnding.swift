import Foundation

/// An answer that reached the token cap stops wherever the cap fell, often
/// mid-sentence. The message keeps its "Cut off at the length limit" footer
/// but ends on its last complete sentence, list item or table row, not on a
/// dangling half-line.
public enum CutAnswerEnding {
    /// `text` without its unfinished last line: cut back to that line's last
    /// sentence end, or the line dropped (a table row always is), along with
    /// a heading or blank lines it leaves at the end. A code block left open
    /// is closed. Text that ends on a line break or a sentence end is kept as
    /// it is, and so is text the cut would leave empty.
    public static func trimmed(_ text: String) -> String {
        guard !text.hasSuffix("\n") else { return text }
        var lines = text.components(separatedBy: "\n")
        guard let last = lines.popLast() else { return text }
        let line = last.trimmingCharacters(in: .whitespaces)
        let isTableRow = line.hasPrefix("|")
        if isTableRow ? line.hasSuffix("|") : endsComplete(line) { return text }
        if !isTableRow, let end = lastSentenceEnd(in: last) { lines.append(String(last[..<end])) }
        // A heading or a blank line at the end introduced what was cut.
        while let tail = lines.last?.trimmingCharacters(in: .whitespaces), tail.isEmpty || tail.hasPrefix("#") {
            lines.removeLast()
        }
        guard lines.contains(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty }) else { return text }
        let fences = lines.filter { $0.trimmingCharacters(in: .whitespaces).hasPrefix("```") }.count
        return lines.joined(separator: "\n") + (fences % 2 == 1 ? "\n```" : "")
    }

    /// Ends on a sentence end, a closing bracket or quote, a code fence, or
    /// Markdown emphasis.
    private static func endsComplete(_ line: String) -> Bool {
        guard let last = line.last else { return true }
        return ".!?…:;)]\"'”’*`。！？".contains(last)
    }

    /// Just after the line's last sentence end (".", "!" or "?", with any
    /// source numbers after it) that is followed by a space.
    private static func lastSentenceEnd(in line: String) -> String.Index? {
        let pattern = /[.!?。！？](?:\[\d+\])*(?=\s)/
        return line.matches(of: pattern).last?.range.upperBound
    }
}
