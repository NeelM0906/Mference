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
    ]

    static func find(in text: String) -> [Range<String.Index>] {
        var found: [Range<String.Index>] = []
        var rest = text[...]
        // A key may end where a block starts: "...mN5q-----BEGIN".
        for block in privateKeyBlocks(in: text) {
            found += wordKeys(in: rest[..<block.lowerBound])
            found.append(block)
            rest = rest[block.upperBound...]
        }
        return found + wordKeys(in: rest)
    }

    private static func wordKeys(in text: Substring) -> [Range<String.Index>] {
        var found: [Range<String.Index>] = []
        for word in text.split(whereSeparator: { !isPart($0) }) where word.count >= 20 {
            let dots = Array(word[...(word.lastIndex { $0 != "." } ?? word.startIndex)].indices.filter { word[$0] == "." }.suffix(2))
            var index = word.startIndex
            while index < word.endIndex {
                if let end = keyEnd(in: word[index...], lastDots: dots) {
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

    /// The end of a key that starts `text`. What it reads before it says no is
    /// bounded, so a text made of nothing but starts takes no longer.
    private static func keyEnd(in text: Substring, lastDots: [String.Index]) -> String.Index? {
        if text.hasPrefix("sk-") { return dashedKeyEnd(text) }
        if text.hasPrefix("SG.") { return sendGridKeyEnd(text) }
        if text.hasPrefix("eyJ") { return webTokenEnd(text, lastDots: lastDots) }
        for format in formats where text.hasPrefix(format.start) {
            let body = text.dropFirst(format.start.count).prefix {
                $0.isLetter || $0.isNumber || format.others.contains($0)
            }
            if body.count >= format.length { return body.endIndex }
        }
        return nil
    }

    /// OpenAI, Anthropic and others: "sk-", then sixteen letters and digits in
    /// a row, with both in them, near the start. Words joined by dashes
    /// ("sk-learn-tutorial-for-beginners-2026") have no such part.
    private static func dashedKeyEnd(_ text: Substring) -> String.Index? {
        var rest = text.dropFirst(3)
        for _ in 0..<12 {
            let part = rest.prefix { $0.isLetter || $0.isNumber }
            if part.count >= 16, part.contains(where: \.isLetter), part.contains(where: \.isNumber) {
                return rest.prefix { $0 != "." }.endIndex
            }
            rest = rest[part.endIndex...]
            guard rest.first == "-" || rest.first == "_" else { return nil }
            rest = rest.dropFirst()
        }
        return nil
    }

    /// "SG.", 22 characters, a dot and 43 more.
    private static func sendGridKeyEnd(_ text: Substring) -> String.Index? {
        let key = text.prefix(3 + 22 + 1 + 43)
        return key.count == 69 && key.split(separator: ".").map(\.count) == [2, 22, 43] ? key.endIndex : nil
    }

    /// A web token: JSON, a dot and more. Either it has three parts or more, as
    /// a signed one and a session cookie, or its JSON names an algorithm or a
    /// key, as in one that was cut short.
    private static func webTokenEnd(_ text: Substring, lastDots: [String.Index]) -> String.Index? {
        let dots = lastDots.filter { $0 > text.startIndex }
        guard dots.count >= 2 || !dots.isEmpty && namesAnAlgorithm(text), let last = text.lastIndex(where: { $0 != "." }),
              text.distance(from: text.startIndex, to: last) >= 40 else { return nil }
        return text.index(after: last)
    }

    private static func namesAnAlgorithm(_ text: Substring) -> Bool {
        let header = text.prefix(1_024).prefix { $0 != "." }
        let base64 = String(header.prefix(header.count / 4 * 4)).replacing("-", with: "+").replacing("_", with: "/")
        guard let data = Data(base64Encoded: base64) else { return false }
        let json = String(decoding: data, as: UTF8.self)
        return ["\"alg\"", "\"enc\"", "\"typ\"", "\"kid\"", "\"x5c\""].contains { json.contains($0) }
    }

    /// "-----BEGIN RSA PRIVATE KEY-----" to its end line, or to the end of the
    /// text when that is missing. PGP's too.
    private static func privateKeyBlocks(in text: String) -> [Range<String.Index>] {
        var found: [Range<String.Index>] = []
        var rest = text[...]
        while let begin = rest.firstRange(of: "-----BEGIN ") {
            let title = rest[begin.upperBound...].prefix { $0 != "-" && !$0.isNewline }
            rest = rest[title.endIndex...]
            guard title.contains("PRIVATE KEY") else { continue }
            guard let ending = rest.firstRange(of: "-----END \(title)-----") else {
                return found + [begin.lowerBound..<text.endIndex]
            }
            found.append(begin.lowerBound..<ending.upperBound)
            rest = rest[ending.upperBound...]
        }
        return found
    }
}
