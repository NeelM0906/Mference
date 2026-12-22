import Foundation

/// Presentation only. Construct literal text runs so a model cannot supply
/// a URL, image, or HTML to SwiftUI's Markdown renderer.
enum SelectedAnswerText {
    static func render(_ answer: String, sourceCount: Int) -> AttributedString {
        var result = AttributedString()
        var start = answer.startIndex
        var opening: Range<String.Index>?
        for stars in answer.matches(of: #/\*+/#) {
            guard stars.output == "**", answer[..<stars.range.lowerBound].last != "\\" else {
                opening = nil
                continue
            }
            if let left = opening {
                let inside = answer[left.upperBound..<stars.range.lowerBound]
                if inside.first?.isWhitespace == false, inside.last?.isWhitespace == false,
                   !inside.contains(where: \.isNewline) {
                    result += citations(answer[start..<left.lowerBound], sourceCount: sourceCount)
                    var strong = citations(inside, sourceCount: sourceCount)
                    strong.inlinePresentationIntent = .stronglyEmphasized
                    result += strong
                    start = stars.range.upperBound
                    opening = nil
                    continue
                }
            }
            opening = stars.range
        }
        result += citations(answer[start...], sourceCount: sourceCount)
        return result
    }

    private static func citations(_ text: Substring, sourceCount: Int) -> AttributedString {
        var result = AttributedString()
        var start = text.startIndex
        // Consume link-shaped text as a whole, including any ordinals in
        // its label or destination. Only the second alternative has a capture.
        let markers = #/\[(?:[^\[\]\r\n]|\[[0-9]+\])*\]\([^\r\n)]*\)|\[([1-9][0-9]*)\]/#
        for match in text.matches(of: markers) {
            guard let digits = match.1, let number = Int(digits), number <= sourceCount else { continue }
            // Exclude escapes, nested brackets, images, inline links,
            // reference links and link definitions.
            if let before = text[..<match.range.lowerBound].last, "!\\[]`".contains(before) { continue }
            if let after = text[match.range.upperBound...].first, "([]:`".contains(after) { continue }
            result += AttributedString(String(text[start..<match.range.lowerBound]))
            var label = AttributedString(String(match.0))
            label.link = URL(string: "mference-source:\(number)")
            result += label
            start = match.range.upperBound
        }
        result += AttributedString(String(text[start...]))
        return result
    }
}
