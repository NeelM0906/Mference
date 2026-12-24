import Foundation

/// Keys and tokens that say what they are by how they start.
enum KeyFormats {
    private struct Format {
        let start: String
        /// How many characters follow, at least.
        let length: Int
        /// Characters the rest may have beside letters and digits.
        var others = ""
    }

    private static let formats = [
        Format(start: "AKIA", length: 16), Format(start: "ASIA", length: 16),                    // AWS
        Format(start: "ghp_", length: 36), Format(start: "gho_", length: 36),                    // GitHub
        Format(start: "ghu_", length: 36), Format(start: "ghs_", length: 36),
        Format(start: "ghr_", length: 36), Format(start: "github_pat_", length: 40, others: "_"),
        Format(start: "glpat-", length: 20, others: "-_"),                                       // GitLab
        Format(start: "sk-", length: 20, others: "-_"),                                          // OpenAI, Anthropic
        Format(start: "sk_live_", length: 16), Format(start: "sk_test_", length: 16),            // Stripe
        Format(start: "rk_live_", length: 16), Format(start: "rk_test_", length: 16),
        Format(start: "whsec_", length: 24),
        Format(start: "xoxb-", length: 20, others: "-"), Format(start: "xoxp-", length: 20, others: "-"),  // Slack
        Format(start: "xoxa-", length: 20, others: "-"), Format(start: "xoxs-", length: 20, others: "-"),
        Format(start: "xoxe-", length: 20, others: "-"), Format(start: "xapp-", length: 20, others: "-"),
        Format(start: "AIza", length: 35, others: "-_"), Format(start: "GOCSPX-", length: 28, others: "-_"),  // Google
        Format(start: "hf_", length: 30),                                                        // Hugging Face
        Format(start: "npm_", length: 36), Format(start: "pypi-AgE", length: 50, others: "-_"),
        Format(start: "dop_v1_", length: 64), Format(start: "shpat_", length: 32),               // DigitalOcean, Shopify
        Format(start: "SG.", length: 60, others: "-_."),                                         // SendGrid
        Format(start: "eyJ", length: 40, others: "-_."),                                         // JSON web tokens
    ]

    static func find(in text: String) -> [Range<String.Index>] {
        var found = privateKeyBlocks(in: text)
        for word in text.split(whereSeparator: { !isPart($0) }) where word.count >= 20 {
            var index = word.startIndex
            while index < word.endIndex {
                if let end = keyEnd(in: word[index...]) {
                    found.append(index..<end)
                    index = end
                }
                // A key may follow a name: "token-ghp_...".
                guard let next = word[index...].firstIndex(where: { "-_.".contains($0) }) else { break }
                index = word.index(after: next)
            }
        }
        return found
    }

    private static func isPart(_ character: Character) -> Bool {
        character.isASCII && (character.isLetter || character.isNumber || "-_.".contains(character))
    }

    private static func keyEnd(in text: Substring) -> String.Index? {
        for format in formats where text.hasPrefix(format.start) {
            let body = text.dropFirst(format.start.count).prefix {
                $0.isLetter || $0.isNumber || format.others.contains($0)
            }
            guard body.count >= format.length else { continue }
            let parts = body.split(separator: ".")
            let isKey = switch format.start {
            case "sk-": hasRandomPart(body)
            case "SG.": parts.map(\.count) == [22, 43]
            case "eyJ": parts.count == 3
            default: true
            }
            if isKey { return body.endIndex }
        }
        return nil
    }

    /// Sixteen letters and digits in a row, with both in them. Words joined by
    /// dashes ("sk-learn-tutorial-for-beginners-2026") have no such part.
    private static func hasRandomPart(_ body: Substring) -> Bool {
        body.split { !($0.isLetter || $0.isNumber) }.contains { part in
            part.count >= 16 && part.contains(where: \.isLetter) && part.contains(where: \.isNumber)
        }
    }

    /// "-----BEGIN RSA PRIVATE KEY-----" to its end line, or to the end of the
    /// text when that is missing.
    private static func privateKeyBlocks(in text: String) -> [Range<String.Index>] {
        text.ranges(of: "-----BEGIN ").compactMap { begin in
            let title = text[begin.upperBound...].prefix { $0 != "-" && !$0.isNewline }
            guard title.hasSuffix("PRIVATE KEY") else { return nil }
            let ending = text[title.endIndex...].firstRange(of: "-----END \(title)-----")
            return begin.lowerBound..<(ending?.upperBound ?? text.endIndex)
        }
    }
}
