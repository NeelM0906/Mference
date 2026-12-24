import Foundation

/// Query rewriting before a search leaves the Mac (review #3): a question
/// about the latest or current state of something gets this year, so the
/// search engine is not steered by a small model's stale idea of "now".
public enum WebQuery {
    /// Words that ask for the present.
    nonisolated(unsafe) static let recency =
        /\b(latest|newest|most recent|recent|recently|current|currently|right now|nowadays|this year|upcoming|next|today|now)\b/
        .ignoresCase()
    /// A year the query already names.
    nonisolated(unsafe) static let year = /\b(19|20)\d{2}\b/

    /// What a search for `raw` sends, with a space between: one line of
    /// words, then the year when `withCurrentYear` adds it. Together at most
    /// `WebToolbox.maxQueryLength` characters. Nil when nothing is left to
    /// search for.
    public static func sent(for raw: String, now: Date) -> (words: String, year: String?)? {
        let raw = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return nil }
        let line = raw.split(whereSeparator: \.isNewline).joined(separator: " ")
        let words = String(line.prefix(WebToolbox.maxQueryLength)), sent = withCurrentYear(words, now: now)
        guard sent != words, let space = sent.lastIndex(of: " ") else { return (words, nil) }
        return (String(sent[..<space]), String(sent[sent.index(after: space)...]))
    }

    /// `query` with the current year appended when it asks for the latest,
    /// current or next of something and names no year.
    public static func withCurrentYear(_ query: String, now: Date, calendar: Calendar = .current) -> String {
        guard query.contains(recency), !query.contains(year) else { return query }
        let suffix = " \(calendar.component(.year, from: now))"
        let base = query.count + suffix.count > WebToolbox.maxQueryLength
            ? String(query.prefix(WebToolbox.maxQueryLength - suffix.count)) : query
        return base + suffix
    }
}

/// Which search results the app reads itself, and in what order (review
/// #3): social posts, video pages and documents it cannot read are left to
/// their snippets; reference and official sites go first; one page per site.
public enum WebSourceRank {
    /// Sites whose pages hold little readable text for a fetch (social
    /// posts, video, sign-in walls).
    static let skippedSites = ["facebook.com", "fb.com", "instagram.com", "tiktok.com", "twitter.com", "x.com",
                               "threads.net", "youtube.com", "youtu.be", "vimeo.com", "linkedin.com", "quora.com",
                               "reddit.com", "snapchat.com"]
    /// Reference works, official bodies and wire services.
    static let referenceSites = ["wikipedia.org", "britannica.com", "europa.eu", "who.int", "reuters.com",
                                 "apnews.com", "bbc.co.uk", "bbc.com", "nature.com"]
    static let referenceSuffixes = [".gov", ".edu", ".int", ".mil", ".gov.uk", ".ac.uk", ".gov.au", ".gc.ca",
                                    ".gouv.fr", ".bund.de"]
    /// Files the page reader does not read.
    static let skippedExtensions: Set<String> = ["pdf", "doc", "docx", "ppt", "pptx", "xls", "xlsx", "zip", "mp4",
                                                 "mp3", "mov", "jpg", "jpeg", "png", "gif"]

    static func host(_ url: URL) -> String {
        var host = (url.host() ?? "").lowercased()
        if host.hasPrefix("www.") { host.removeFirst(4) }
        return host
    }

    static func matches(_ host: String, _ site: String) -> Bool {
        host == site || host.hasSuffix("." + site)
    }

    /// Not worth fetching: left to its snippet.
    public static func isSkipped(_ url: URL) -> Bool {
        let host = host(url)
        if skippedSites.contains(where: { matches(host, $0) }) { return true }
        if host.split(separator: ".").contains("pinterest") { return true }
        return skippedExtensions.contains(url.pathExtension.lowercased())
    }

    /// A reference work, an official body or a wire service.
    public static func isReference(_ url: URL) -> Bool {
        let host = host(url)
        return referenceSites.contains { matches(host, $0) } || referenceSuffixes.contains { host.hasSuffix($0) }
    }

    /// The results worth reading, best first: reference sites ahead of the
    /// rest, otherwise in the search engine's order, one page per site.
    public static func readOrder(_ results: [WebSearchResult]) -> [WebSearchResult] {
        var seen: Set<String> = []
        let readable = results.filter { result in
            !isSkipped(result.url) && seen.insert(host(result.url)).inserted
        }
        return readable.filter { isReference($0.url) } + readable.filter { !isReference($0.url) }
    }
}

/// Picks the part of a page that answers the question (review #3): the
/// opening for context, then the passages that mention the question's
/// words, in page order with "…" where text was left out.
public enum PageExcerpt {
    static let stopwords: Set<String> = [
        "the", "and", "for", "with", "what", "who", "whom", "whose", "which", "when", "where", "why", "how", "are",
        "was", "were", "did", "does", "most", "this", "that", "these", "those", "from", "about", "into", "than",
        "then", "they", "them", "their", "there", "you", "your", "our", "its", "has", "have", "had", "can", "could",
        "should", "would", "will", "not", "but", "any", "all", "also", "just", "some", "such", "very", "much", "many",
        "else", "other", "is", "it", "of", "in", "on", "to", "a", "an", "or", "be", "by", "at", "as", "do", "me",
        "my", "i", "we", "he", "she",
    ]

    /// The words of `query` worth looking for, lowercased, in order, once each.
    public static func terms(from query: String) -> [String] {
        var terms: [String] = []
        for word in query.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }) {
            let term = String(word)
            let isNumber = term.allSatisfy(\.isNumber)
            guard isNumber ? term.count >= 2 : term.count >= 3, !stopwords.contains(term),
                  !terms.contains(term) else { continue }
            terms.append(term)
        }
        return terms
    }

    /// At most `limit` characters of `text`; `isTruncated` when some was left out.
    public static func select(_ text: String, terms: [String], limit: Int) -> (text: String, isTruncated: Bool) {
        guard text.count > limit else { return (text, false) }
        let pieces = split(text, chunk: max(80, min(600, limit / 3)))
        let lowered = pieces.map { $0.text.lowercased() }
        let scores = lowered.map { line in terms.filter { line.contains($0) }.count }
        var selected: Set<Int> = []
        var used = 0
        func take(_ index: Int) -> Bool {
            guard index >= 0, index < pieces.count, !selected.contains(index) else { return true }
            let cost = pieces[index].text.count + 3
            guard used + cost <= limit else { return false }
            selected.insert(index)
            used += cost
            return true
        }

        // The opening, for what the page is.
        var index = 0
        while index < pieces.count, used + pieces[index].text.count + 3 <= limit / 6 {
            _ = take(index)
            index += 1
        }
        // The passages that mention the most of the question, each with the
        // piece after it (and the one before, when it continues a line).
        let ranked = scores.indices.filter { scores[$0] > 0 }.sorted {
            scores[$0] != scores[$1] ? scores[$0] > scores[$1] : $0 < $1
        }
        for hit in ranked {
            if pieces[hit].continues { _ = take(hit - 1) }
            guard take(hit) else { continue }
            _ = take(hit + 1)
        }
        // Room left (or nothing matched): carry on from the opening.
        while index < pieces.count, take(index) { index += 1 }

        var output = ""
        var previous: Int?
        for index in selected.sorted() {
            if let previous, index == previous + 1 {
                output += pieces[index].continues ? " " : "\n"
            } else if index > 0 {
                output += output.isEmpty ? "…\n" : "\n…\n"
            }
            output += pieces[index].text
            previous = index
        }
        if let last = previous, last < pieces.count - 1 { output += "\n…" }
        if output.count > limit { output = String(output.prefix(limit)) }
        return (output, true)
    }

    /// Lines, with long ones cut at spaces into pieces of about `chunk`
    /// characters; `continues` marks a piece that goes on from the one before.
    static func split(_ text: String, chunk: Int) -> [(text: String, continues: Bool)] {
        var pieces: [(text: String, continues: Bool)] = []
        for line in text.split(whereSeparator: \.isNewline) {
            guard line.count > chunk else {
                pieces.append((String(line), false))
                continue
            }
            var current = ""
            var continues = false
            for word in line.split(separator: " ", omittingEmptySubsequences: true) {
                if !current.isEmpty, current.count + 1 + word.count > chunk {
                    pieces.append((current, continues))
                    current = ""
                    continues = true
                }
                if word.count > chunk {
                    // One unbroken run longer than a piece.
                    pieces.append((String(word.prefix(chunk)), continues || !current.isEmpty))
                    continues = true
                    continue
                }
                current += current.isEmpty ? String(word) : " " + word
            }
            if !current.isEmpty { pieces.append((current, continues)) }
        }
        return pieces
    }
}
