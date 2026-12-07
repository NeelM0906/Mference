import Foundation

/// Text helpers shared by indexing and search: words, chunks, the prose
/// gate and snippets.
public enum FindText {
    /// Characters per chunk and the overlap between neighbours (about 450
    /// and 50 tokens; DigUp's measured setting).
    public static let chunkCharacters = 1_800
    public static let chunkOverlap = 200
    /// Chunks kept per file at most.
    public static let maxChunksPerFile = 5_000

    /// Lowercased words (letters, digits, apostrophes and inner hyphens).
    public static func words(_ text: String) -> [String] {
        var words: [String] = []
        var current = ""
        for scalar in text.lowercased().unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) || scalar == "'" || scalar == "-" {
                current.unicodeScalars.append(scalar)
            } else if !current.isEmpty {
                words.append(current.trimmingCharacters(in: CharacterSet(charactersIn: "'-")))
                current = ""
            }
        }
        if !current.isEmpty { words.append(current.trimmingCharacters(in: CharacterSet(charactersIn: "'-"))) }
        return words.filter { !$0.isEmpty }
    }

    /// The query's searchable words: no stop words, no duplicates, in order.
    public static func queryWords(_ text: String) -> [String] {
        var seen = Set<String>()
        return words(text).filter { !stopWords.contains($0) && seen.insert($0).inserted }
    }

    public static let stopWords: Set<String> = [
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "about", "at", "by", "from", "is",
        "are", "was", "were", "be", "it", "its", "this", "that", "these", "those", "my", "our", "your", "me", "we",
        "i", "you", "what", "which", "where", "when", "how", "who", "file", "files", "find", "show", "any", "all",
        "some", "there", "has", "have", "had", "do", "does", "did", "can", "could", "should", "would", "into",
        "than", "then", "so", "if", "not", "no", "as", "up", "out", "one",
    ]

    /// Splits text into overlapping chunks at paragraph, then sentence, then
    /// word boundaries.
    public static func chunks(_ text: String, size: Int = chunkCharacters, overlap: Int = chunkOverlap,
                              limit: Int = maxChunksPerFile) -> [String] {
        let cleaned = normalizeWhitespace(text)
        guard !cleaned.isEmpty else { return [] }
        guard cleaned.count > size else { return [cleaned] }
        var chunks: [String] = []
        var start = cleaned.startIndex
        while start < cleaned.endIndex, chunks.count < limit {
            let hardEnd = cleaned.index(start, offsetBy: size, limitedBy: cleaned.endIndex) ?? cleaned.endIndex
            var end = hardEnd
            if hardEnd < cleaned.endIndex {
                let window = cleaned[start..<hardEnd]
                let minimum = cleaned.index(start, offsetBy: size / 2)
                if let cut = window.range(of: "\n\n", options: .backwards), cut.upperBound > minimum {
                    end = cut.upperBound
                } else if let cut = lastSentenceEnd(in: window), cut > minimum {
                    end = cut
                } else if let cut = window.lastIndex(where: \.isWhitespace), cut > minimum {
                    end = cleaned.index(after: cut)
                }
            }
            let chunk = cleaned[start..<end].trimmingCharacters(in: .whitespacesAndNewlines)
            if !chunk.isEmpty { chunks.append(chunk) }
            guard end < cleaned.endIndex else { break }
            // Step back by the overlap, to the start of a word.
            var next = cleaned.index(end, offsetBy: -overlap, limitedBy: start) ?? end
            if next <= start { next = end }
            while next < end, !cleaned[next].isWhitespace, next > start,
                  !cleaned[cleaned.index(before: next)].isWhitespace {
                next = cleaned.index(after: next)
            }
            start = next
        }
        return chunks
    }

    private static func lastSentenceEnd(in window: Substring) -> String.Index? {
        var index = window.endIndex
        while index > window.startIndex {
            index = window.index(before: index)
            let character = window[index]
            if character == "." || character == "!" || character == "?" || character == "。" || character == "।" {
                let after = window.index(after: index)
                if after == window.endIndex || window[after].isWhitespace { return after }
            }
        }
        return nil
    }

    /// Collapses runs of spaces and tabs, keeps paragraph breaks.
    public static func normalizeWhitespace(_ text: String) -> String {
        var lines: [String] = []
        var blank = 0
        for line in text.replacingOccurrences(of: "\r\n", with: "\n").split(separator: "\n",
                                                                               omittingEmptySubsequences: false) {
            let trimmed = line.split(whereSeparator: { $0 == " " || $0 == "\t" || $0 == "\u{00A0}" })
                .joined(separator: " ")
            if trimmed.isEmpty {
                blank += 1
                if blank == 1, !lines.isEmpty { lines.append("") }
            } else {
                blank = 0
                lines.append(trimmed)
            }
        }
        return lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Whether a chunk is prose worth a meaning vector: at least 20% letters
    /// and 4 words. Number dumps and stubs stay searchable by words only, so
    /// they cannot win generic queries (DigUp's prose gate).
    public static func isProse(_ text: String) -> Bool {
        let scalars = text.unicodeScalars
        guard !scalars.isEmpty else { return false }
        let letters = scalars.filter { CharacterSet.letters.contains($0) }.count
        return Double(letters) / Double(scalars.count) >= 0.2 && words(text).count >= 4
    }

    /// Picks the passage to show from a chunk: the sentence (or line) that
    /// shares most words with the query, with a little context either side.
    public static func snippet(of chunk: String, queryWords: [String],
                               maxHit: Int = 180, context: Int = 60) -> (before: String, hit: String, after: String) {
        let text = chunk.replacingOccurrences(of: "\n", with: " ")
        let sentences = sentenceRanges(text)
        guard !sentences.isEmpty else { return ("", String(text.prefix(maxHit)), "") }
        let query = Set(queryWords.map { stem($0) })
        var best = sentences[0]
        var bestScore = -1
        for range in sentences {
            let found = Set(words(String(text[range])).map { stem($0) })
            let score = query.intersection(found).count
            if score > bestScore {
                best = range
                bestScore = score
            }
        }
        var hit = String(text[best]).trimmingCharacters(in: .whitespaces)
        if hit.count > maxHit { hit = String(hit.prefix(maxHit)) + "…" }
        let beforeStart = text.index(best.lowerBound, offsetBy: -context, limitedBy: text.startIndex) ?? text.startIndex
        var before = String(text[beforeStart..<best.lowerBound])
        if beforeStart > text.startIndex { before = "…" + before.drop(while: { !$0.isWhitespace }) }
        let afterEnd = text.index(best.upperBound, offsetBy: context, limitedBy: text.endIndex) ?? text.endIndex
        var after = String(text[best.upperBound..<afterEnd])
        if afterEnd < text.endIndex { after = String(after.reversed().drop(while: { !$0.isWhitespace }).reversed()) + "…" }
        return (before.trimmingCharacters(in: .whitespaces).isEmpty ? "" : before,
                hit, after.trimmingCharacters(in: .whitespaces).isEmpty ? "" : after)
    }

    // MARK: Matches within a passage

    /// Characters of a chunk the chat tool sends per file: a window around
    /// the best match (a chunk is up to `chunkCharacters`).
    public static let windowCharacters = 1_200

    /// Sentence spans as character offsets, trimmed of whitespace. A span
    /// ends at sentence punctuation before a space (any full-width stop), at
    /// a blank line, or at the end of a line in capitals (a heading).
    static func spans(_ chars: [Character]) -> [Range<Int>] {
        var spans: [Range<Int>] = []
        var start = 0
        var lineStart = 0
        func close(_ end: Int) {
            var lower = start, upper = end
            while lower < upper, chars[lower].isWhitespace { lower += 1 }
            while upper > lower, chars[upper - 1].isWhitespace { upper -= 1 }
            if lower < upper { spans.append(lower..<upper) }
            start = end
        }
        var index = 0
        while index < chars.count {
            let character = chars[index]
            let next = index + 1
            if "。！？।॥".contains(character) || (".!?".contains(character)
                && (next == chars.count || chars[next].isWhitespace)) {
                close(next)
            } else if character == "\n" {
                // A heading: a cased line with capitals and no lowercase.
                let line = chars[lineStart..<index]
                let heading = line.contains(where: \.isUppercase) && !line.contains(where: \.isLowercase)
                if heading || (next < chars.count && chars[next] == "\n") { close(index) }
                lineStart = next
            }
            index = next
        }
        close(chars.count)
        return spans
    }

    /// The sentences of `text` that hold query words, in reading order, and
    /// the best of them (most query words; the first on a tie). While typing
    /// the last word also matches as a prefix.
    public static func passageMatches(in text: String, queryWords: [String], lastIsPrefix: Bool = false)
        -> (matches: [FindPassageMatch], best: Int?) {
        guard !queryWords.isEmpty, !text.isEmpty else { return ([], nil) }
        let chars = Array(text)
        // Hyphenated query words count each part ("covid-19" is two words to the index).
        var stems: [String] = []
        for word in queryWords {
            for term in matchTerms(word, whole: false) where !stems.contains(term) { stems.append(term) }
        }
        let prefix = lastIsPrefix ? queryWords.last : nil
        var matches: [FindPassageMatch] = []
        var best: Int?
        for span in spans(chars) {
            let found = words(String(chars[span]))
            let foundStems = Set(found.flatMap { matchTerms($0, whole: true) })
            var score = 0
            for (offset, wanted) in stems.enumerated() {
                if foundStems.contains(wanted) {
                    score += 1
                } else if let prefix, offset == stems.count - 1, found.contains(where: { $0.hasPrefix(prefix) }) {
                    score += 1
                }
            }
            guard score > 0 else { continue }
            if best.map({ score > matches[$0].score }) ?? true { best = matches.count }
            matches.append(FindPassageMatch(range: span, score: score))
        }
        return (matches, best)
    }

    /// Characters after the best match kept with it: the lines that follow
    /// a matched sentence often hold its figures ("Up to $150 per day.").
    static let tailCharacters = 300

    /// At most `budget` characters of `text` around its best match: the
    /// window that holds the most matched words (the best match and what
    /// follows it to the end of its paragraph, up to `tailCharacters`,
    /// always in it, nearer the middle on a tie), cut at sentence starts and
    /// ends where it can and at words otherwise, with "…" where text was
    /// left out. Without a match it is the start of the text.
    public static func window(of text: String, matches: [FindPassageMatch], best: Int?,
                              budget: Int = windowCharacters) -> String {
        let chars = Array(text)
        let count = chars.count
        guard count > budget, budget > 0 else { return text }
        let matched = best.flatMap { matches.indices.contains($0) ? matches[$0].range : nil } ?? 0..<0
        guard matched.upperBound <= count else { return String(chars.prefix(budget)) + "…" }
        let sentences = spans(chars)
        let target = matched.isEmpty ? matched
            : matched.lowerBound..<tailEnd(after: matched, chars: chars, sentences: sentences, budget: budget)
        var start: Int
        if target.count >= budget {
            start = target.lowerBound
        } else {
            // Centred on the match itself, moved on only as far as its tail needs.
            let centred = max(matched.lowerBound - (budget - matched.count) / 2, target.upperBound - budget)
            let candidates = [centred] + matches.flatMap { [$0.range.lowerBound, $0.range.upperBound - budget] }
            let middle = (matched.lowerBound + matched.upperBound) / 2
            var chosen = (start: 0, total: -1, distance: Int.max)
            for candidate in candidates {
                let low = min(max(candidate, 0), count - budget)
                let high = low + budget
                guard low <= target.lowerBound, high >= target.upperBound else { continue }
                let total = matches.filter { $0.range.lowerBound >= low && $0.range.upperBound <= high }
                    .reduce(0) { $0 + max($1.score, 1) }
                let distance = abs((low + high) / 2 - middle)
                if total > chosen.total || (total == chosen.total && distance < chosen.distance) {
                    chosen = (low, total, distance)
                }
            }
            start = chosen.start
        }
        var end = min(count, start + budget)
        // The matches inside bound how far the edges may move in.
        let inside = matches.map(\.range).filter { $0.lowerBound >= start && $0.upperBound <= end } + [target]
        let innerStart = max(start, min(end, inside.map(\.lowerBound).min() ?? start))
        let innerEnd = min(end, max(innerStart, inside.map(\.upperBound).max() ?? end))
        // An edge moves at most this far to a sentence boundary, else to a word.
        let sentenceReach = 160
        let reach = 40
        if start > 0 {
            let limit = min(innerStart, start + sentenceReach)
            if let sentence = sentences.first(where: { $0.lowerBound >= start && $0.lowerBound <= limit }) {
                start = sentence.lowerBound
            } else {
                var moved = start
                while moved < min(end - 1, start + reach), !chars[moved - 1].isWhitespace { moved += 1 }
                if chars[moved - 1].isWhitespace { start = moved }
                while start < end - 1, chars[start].isWhitespace { start += 1 }
            }
        }
        if end < count {
            let limit = max(innerEnd, end - sentenceReach)
            if let sentence = sentences.last(where: { $0.upperBound <= end && $0.upperBound >= limit }) {
                end = sentence.upperBound
            } else {
                var moved = end
                while moved > max(start + 1, end - reach), !chars[moved].isWhitespace { moved -= 1 }
                if chars[moved].isWhitespace { end = moved }
                while end > start + 1, chars[end - 1].isWhitespace { end -= 1 }
            }
        }
        while start < end - 1, chars[start].isWhitespace { start += 1 }
        while end > start + 1, chars[end - 1].isWhitespace { end -= 1 }
        let cutBefore = chars[..<start].contains { !$0.isWhitespace }
        let cutAfter = chars[end...].contains { !$0.isWhitespace }
        return (cutBefore ? "…" : "") + String(chars[start..<end]) + (cutAfter ? "…" : "")
    }

    /// Where the text that belongs with `matched` ends: the sentences after
    /// it up to a blank line or a heading, within `tailCharacters` and the
    /// budget; part of a long next sentence, cut at a word, when none fits.
    static func tailEnd(after matched: Range<Int>, chars: [Character], sentences: [Range<Int>], budget: Int) -> Int {
        // A third of a small window at most, so the text before the match keeps its share.
        let limit = min(chars.count, matched.upperBound + min(tailCharacters, budget / 3), matched.lowerBound + budget)
        var end = matched.upperBound
        for sentence in sentences where sentence.lowerBound >= matched.upperBound {
            if chars[end..<sentence.lowerBound].filter({ $0 == "\n" }).count >= 2 { break }
            guard sentence.upperBound <= limit else {
                // A long next sentence: as much of it as fits, cut at a word.
                if end == matched.upperBound, sentence.lowerBound < limit {
                    var cut = limit
                    while cut > sentence.lowerBound, !chars[cut - 1].isWhitespace, cut < chars.count,
                          !chars[cut].isWhitespace {
                        cut -= 1
                    }
                    if cut > sentence.lowerBound { end = cut }
                }
                break
            }
            end = sentence.upperBound
        }
        // The next section starts at a heading line, even inside a sentence span.
        var index = matched.upperBound
        var lineStart = matched.lowerBound
        while index < end {
            if chars[index] == "\n" {
                // A heading follows a finished line; a wrapped one continues its sentence.
                let previous = String(chars[lineStart..<index]).trimmingCharacters(in: .whitespaces)
                lineStart = index + 1
                guard previous.isEmpty || ".!?:".contains(previous.last ?? " ") else {
                    index += 1
                    continue
                }
                var stop = index + 1
                while stop < chars.count, chars[stop] != "\n" { stop += 1 }
                var after = min(stop + 1, chars.count)
                while after < chars.count, chars[after] != "\n" { after += 1 }
                let next = stop < chars.count ? chars[(stop + 1)..<after] : nil
                if isHeading(chars[(index + 1)..<stop], next: next) {
                    end = index
                    break
                }
            }
            index += 1
        }
        while end > matched.upperBound, chars[end - 1].isWhitespace { end -= 1 }
        return end
    }

    /// A line that starts a section: followed by body text that starts a
    /// sentence, short, with no
    /// closing punctuation (a colon at the end is fine), no amount and no
    /// figure beyond a section number ("4.2 Baggage delay", "SECTION 5"),
    /// and starting with a capital ("CLAIMS", "What is not covered",
    /// "Exclusions:"). Table rows ("12 Hours", "Excess: Nil", "NIL") are not.
    static func isHeading(_ line: ArraySlice<Character>, next: ArraySlice<Character>?) -> Bool {
        // Its body starts a sentence; a lowercase next line continues a wrapped one.
        guard let next, isBodyText(next), next.first(where: { !$0.isWhitespace })?.isUppercase == true else {
            return false
        }
        let text = String(line).trimmingCharacters(in: .whitespaces)
        guard let last = text.last, text.count <= 60, !".!?;,".contains(last),
              !text.contains(where: { "$€£¥%".contains($0) }) else { return false }
        var body = text
        if last == ":" { body.removeLast() }
        guard !body.contains(":") else { return false }
        let words = body.split(separator: " ")
        func isNumber(_ word: Substring) -> Bool {
            word.contains(where: \.isNumber) && word.allSatisfy { $0.isNumber || $0 == "." }
        }
        var rest = words[...]
        if let first = words.first, isNumber(first), first.contains(".") {
            rest = words.dropFirst()
        } else if words.count == 2, words[0].count >= 4, words[0].allSatisfy({ $0.isLetter && $0.isUppercase }),
                  isNumber(words[1]) {
            rest = words.prefix(1)
        }
        guard let lead = rest.first?.first, lead.isUppercase,
              rest.allSatisfy({ $0.allSatisfy { $0.isLetter || "-'’&/()".contains($0) } }),
              rest.reduce(0, { $0 + $1.filter(\.isLetter).count }) >= 4 else { return false }
        return true
    }

    /// A line of running text: lowercase letters, and a closing stop or the
    /// length of a wrapped line.
    static func isBodyText(_ line: ArraySlice<Character>) -> Bool {
        let text = String(line).trimmingCharacters(in: .whitespaces)
        guard text.contains(where: \.isLowercase), let last = text.last else { return false }
        return ".!?".contains(last) || text.count > 60
    }

    static func sentenceRanges(_ text: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var start = text.startIndex
        var index = text.startIndex
        while index < text.endIndex {
            let character = text[index]
            let next = text.index(after: index)
            if character == "." || character == "!" || character == "?" || character == "。",
               next == text.endIndex || text[next].isWhitespace {
                ranges.append(start..<next)
                start = next
            }
            index = next
        }
        if start < text.endIndex { ranges.append(start..<text.endIndex) }
        return ranges.filter { !text[$0].trimmingCharacters(in: .whitespaces).isEmpty }
    }

    /// A word as the passage matcher compares it: split at hyphens and
    /// apostrophes the way the index's tokenizer splits it (plus the whole
    /// word when `whole`), each part reduced by `matchStem`.
    static func matchTerms(_ word: String, whole: Bool) -> [String] {
        let parts = word.split(whereSeparator: { "-'’".contains($0) }).map(String.init)
        var terms = parts.count > 1 && whole ? [word] : []
        terms += parts.isEmpty ? [word] : parts
        return terms.map(matchStem)
    }

    /// Closer to the index's porter stemmer than `stem`, so a sentence the
    /// index matched is found again: "policies" and "policy", "employees"
    /// and "employee", "leaves" and "leave", "ruled" and "rule" agree.
    static func matchStem(_ word: String) -> String {
        var word = word
        if word.count > 4, word.hasSuffix("ies") {
            word = String(word.dropLast(3)) + "y"
        } else if word.hasSuffix("sses") {
            word = String(word.dropLast(2))
        } else if word.count > 3, word.hasSuffix("s"), !word.hasSuffix("ss"), !word.hasSuffix("us"),
                  !word.hasSuffix("is") {
            word = String(word.dropLast())
        }
        for suffix in ["ing", "ed"] where word.count > suffix.count + 2 && word.hasSuffix(suffix) {
            word = String(word.dropLast(suffix.count))
            break
        }
        if word.count > 3, word.hasSuffix("e") { word = String(word.dropLast()) }
        return word
    }

    /// A crude English stem (plural and -ing/-ed), for matching query words
    /// against text the way FTS5's porter tokenizer does, near enough.
    public static func stem(_ word: String) -> String {
        for suffix in ["ing", "ed", "es", "s"] where word.count > suffix.count + 2 && word.hasSuffix(suffix) {
            return String(word.dropLast(suffix.count))
        }
        return word
    }
}
