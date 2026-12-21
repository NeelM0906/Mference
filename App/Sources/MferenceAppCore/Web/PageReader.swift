import Foundation

/// One search result from SearXNG's JSON output.
public struct WebSearchResult: Sendable, Hashable, Codable {
    public var url: URL
    public var title: String
    public var content: String?
    /// Publication day reported by search, independent of when we read the page.
    public var publishedDay: String?

    public init(url: URL, title: String, content: String? = nil) {
        self.url = url
        self.title = title
        self.content = content
    }
}

/// Queries the local SearXNG (`/search?format=json`).
public struct SearXNGClient: Sendable {
    public let http: WebHTTP

    public init(http: WebHTTP) {
        self.http = http
    }

    public func search(_ query: String, base: URL, limit: Int = 8) async throws -> [WebSearchResult] {
        try await searchResponse(query, base: base, limit: limit).results
    }

    /// The results, and the engines that did not answer.
    public func searchResponse(_ query: String, base: URL, limit: Int = 8) async throws -> SearXNGResponse {
        var components = URLComponents(url: base.appending(path: "search"), resolvingAgainstBaseURL: false)!
        components.queryItems = [
            URLQueryItem(name: "q", value: query),
            URLQueryItem(name: "format", value: "json"),
            URLQueryItem(name: "safesearch", value: "0"),
            URLQueryItem(name: "language", value: "all"),
        ]
        guard let url = components.url else { throw WebError.searchUnavailable("bad query") }
        let (data, _) = try await http.get(url, accept: "application/json")
        return try Self.parseResponse(data, limit: limit)
    }

    /// SearXNG's answer: the results, and the engines that did not answer.
    public static func parseResponse(_ data: Data, limit: Int) throws -> SearXNGResponse {
        let results = try parse(data, limit: limit)
        // `[[name, reason], ...]`; read leniently, it only explains an empty answer.
        let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        let engines = (root?["unresponsive_engines"] as? [Any] ?? []).compactMap { entry -> SearXNGResponse.Engine? in
            guard let pair = entry as? [Any], let name = pair.first as? String else { return nil }
            return SearXNGResponse.Engine(name: name, reason: pair.dropFirst().first as? String ?? "")
        }
        return SearXNGResponse(results: results, unresponsiveEngines: engines)
    }

    /// The enabled engines that search the web, from SearXNG's `/config`.
    public func webEngines(base: URL) async throws -> Set<String> {
        let (data, _) = try await http.get(base.appending(path: "config"), accept: "application/json")
        return try Self.parseWebEngines(data)
    }

    /// From SearXNG's `/config`: the enabled engines in both "general" and
    /// "web". "General" alone also holds Wikipedia, Wikidata, and currency
    /// and dictionary engines that run only for queries they match.
    public static func parseWebEngines(_ data: Data) throws -> Set<String> {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let engines = root["engines"] as? [[String: Any]] else {
            throw WebError.searchUnavailable("SearXNG sent an unreadable configuration.")
        }
        return Set(engines.compactMap { engine -> String? in
            let categories = engine["categories"] as? [String] ?? []
            guard engine["enabled"] as? Bool == true, categories.contains("general"), categories.contains("web")
            else { return nil }
            return engine["name"] as? String
        })
    }

    public static func parse(_ data: Data, limit: Int) throws -> [WebSearchResult] {
        struct Response: Decodable {
            struct Item: Decodable {
                var url: String?
                var title: String?
                var content: String?
                var publishedDate: WebPublicationDay?
            }
            var results: [Item]
        }
        let response: Response
        do { response = try JSONDecoder().decode(Response.self, from: data) } catch {
            throw WebError.searchUnavailable("SearXNG sent an unreadable answer.")
        }
        var seen: Set<String> = []
        var results: [WebSearchResult] = []
        for item in response.results {
            guard let string = item.url, let url = URL(string: string), WebAllowlist.isWebURL(url),
                  let key = WebAllowlist.key(url), seen.insert(key).inserted else { continue }
            let title = (item.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let snippet = item.content?.trimmingCharacters(in: .whitespacesAndNewlines)
            var result = WebSearchResult(url: url, title: title.isEmpty ? (url.host() ?? string) : title,
                                         content: snippet.flatMap { WebEvidence.readable($0, title: title) })
            result.publishedDay = item.publishedDate?.day
            results.append(result)
            if results.count == limit { break }
        }
        return results
    }
}

/// One SearXNG search: its results, and the engines that did not answer
/// (SearXNG's `unresponsive_engines`: suspended for too many requests, a
/// CAPTCHA, access denied, a timeout).
public struct SearXNGResponse: Sendable, Hashable {
    public struct Engine: Sendable, Hashable {
        public var name: String
        public var reason: String
    }

    public var results: [WebSearchResult]
    public var unresponsiveEngines: [Engine]

    /// SearXNG's error texts for a provider refusing this Mac.
    static let refusals = ["captcha", "too many requests", "access denied"]

    /// The engines whose provider refused this Mac (a rate limit, a
    /// CAPTCHA, access denied). SearXNG reports the refusal itself, then
    /// "Suspended: " and the same text while it holds the engine back; it
    /// also holds engines back after a timeout or a network error
    /// ("Suspended: timeout"), and those are not refusals.
    public var refusingEngines: Set<String> {
        Set(unresponsiveEngines.filter { engine in
            var reason = Substring(engine.reason.lowercased())
            if reason.hasPrefix("suspended:") { reason = reason.dropFirst("suspended:".count) }
            let error = reason.trimmingCharacters(in: .whitespaces)
            return Self.refusals.contains(error)
        }.map(\.name))
    }

    /// Nothing came back because every engine that searches the web
    /// (`webEngines`, from SearXNG's `/config`) refused: the search
    /// providers are refusing this Mac, not merely finding nothing.
    public func isBlocked(webEngines: Set<String>) -> Bool {
        results.isEmpty && !webEngines.isEmpty && webEngines.isSubset(of: refusingEngines)
    }

    /// Nothing came back and every engine that searches the web failed,
    /// refusals or not (a timeout, a challenge page): the web was not
    /// checked, which is not the same as having nothing.
    public func webEnginesFailed(_ webEngines: Set<String>) -> Bool {
        results.isEmpty && !webEngines.isEmpty && webEngines.isSubset(of: Set(unresponsiveEngines.map(\.name)))
    }
}

/// A page reduced to readable text.
public struct ReadablePage: Sendable, Hashable {
    public var url: URL
    public var title: String?
    public var text: String
    /// The text was cut to the size limit.
    public var isTruncated: Bool
}

/// Fetches a page through `WebHTTP` (allowlist, bounded size) and extracts
/// its readable text. Extraction is done here rather than with WebKit or
/// `NSAttributedString` HTML import, because those load the page's images,
/// styles and scripts from other hosts, which the network allowlist forbids.
public struct PageReader: Sendable {
    public let http: WebHTTP
    /// Characters of text handed to the model per page.
    public let maxCharacters: Int

    public init(http: WebHTTP, maxCharacters: Int = 6_000) {
        self.http = http
        self.maxCharacters = maxCharacters
    }

    /// The page's opening `maxCharacters` characters.
    public func read(_ url: URL) async throws -> ReadablePage {
        let (title, text) = try await fetchText(url)
        return Self.bound(ReadablePage(url: url, title: title, text: text, isTruncated: false), to: maxCharacters)
    }

    /// At most `limit` characters of the page, chosen around `terms` (the
    /// question's words) when the page is longer (`PageExcerpt`).
    public func read(_ url: URL, focus terms: [String], limit: Int) async throws -> ReadablePage {
        let (title, text) = try await fetchText(url)
        guard !terms.isEmpty else {
            return Self.bound(ReadablePage(url: url, title: title, text: text, isTruncated: false), to: limit)
        }
        let excerpt = PageExcerpt.select(text, terms: terms, limit: limit)
        return ReadablePage(url: url, title: title, text: excerpt.text, isTruncated: excerpt.isTruncated)
    }

    private func fetchText(_ url: URL) async throws -> (title: String?, text: String) {
        let (data, response) = try await http.get(url, accept: "text/html,application/xhtml+xml,text/plain;q=0.8")
        let type = (response.value(forHTTPHeaderField: "Content-Type") ?? "text/html").lowercased()
        guard type.contains("html") || type.contains("text/plain") || type.contains("xml") else {
            throw WebError.unsupportedContent
        }
        let html = Self.decode(data, contentType: type)
        let extracted: (title: String?, text: String)
        if type.contains("text/plain") {
            extracted = (nil, Self.collapse(html))
        } else {
            extracted = try HTMLText.extract(html, checkCancellation: true)
        }
        guard let text = WebEvidence.readable(extracted.text, title: extracted.title) else {
            throw WebError.noReadableText
        }
        return (extracted.title, text)
    }

    static func decode(_ data: Data, contentType: String) -> String {
        if contentType.contains("charset=iso-8859-1") || contentType.contains("charset=latin1") {
            return String(data: data, encoding: .isoLatin1) ?? String(decoding: data, as: UTF8.self)
        }
        return String(decoding: data, as: UTF8.self)
    }

    static func bound(_ page: ReadablePage, to limit: Int) -> ReadablePage {
        guard page.text.count > limit else { return page }
        var page = page
        page.text = String(page.text.prefix(limit))
        page.isTruncated = true
        return page
    }

    static func collapse(_ text: String) -> String {
        text.split(whereSeparator: \.isNewline)
            .map { $0.split(whereSeparator: \.isWhitespace).joined(separator: " ") }
            .filter { !$0.isEmpty }
            .joined(separator: "\n")
    }
}

/// A small, forgiving HTML-to-text pass in one linear scan over the bytes:
/// drops scripts, styles and page chrome (nav, header, footer, aside, forms),
/// keeps block structure as line breaks, decodes entities, and prefers the
/// page's <main> or <article> when it has a substantial one. Input is capped
/// (`maxInputBytes`) and the scan checks for cancellation as it goes.
public enum HTMLText {
    /// HTML bytes examined per page (review finding 6).
    public static let maxInputBytes = 512 * 1024

    static let skipped: Set<String> = ["script", "style", "noscript", "svg", "nav", "header", "footer", "aside",
                                       "form", "template", "iframe", "select", "button"]
    static let blocks: Set<String> = ["br", "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section",
                                      "article", "blockquote", "pre", "table", "hr", "ul", "ol", "dl", "dd", "dt",
                                      "main", "figure", "figcaption"]

    public static func extract(_ html: String) -> (title: String?, text: String) {
        (try? extract(html, checkCancellation: false)) ?? (nil, "")
    }

    public static func extract(_ html: String, checkCancellation: Bool) throws -> (title: String?, text: String) {
        var examined = 0
        return try extract(html, checkCancellation: checkCancellation, examined: &examined)
    }

    /// `examined` counts every byte look-up the scan makes, so tests can
    /// check it stays linear in the input without timing it.
    public static func extract(_ html: String, checkCancellation: Bool,
                               examined: inout Int) throws -> (title: String?, text: String) {
        let bytes = Array(html.utf8.prefix(maxInputBytes))
        let count = bytes.count
        var output: [UInt8] = []
        output.reserveCapacity(min(count, 256 * 1024))
        var title: [UInt8] = []
        var inTitle = false
        var mainStart: Int?
        var mainEnd: Int?
        var mainDepth = 0
        var i = 0
        var nextCheck = 0

        func lower(_ byte: UInt8) -> UInt8 { (byte >= 65 && byte <= 90) ? byte + 32 : byte }
        func isNameByte(_ byte: UInt8) -> Bool {
            (byte >= 97 && byte <= 122) || (byte >= 65 && byte <= 90) || (byte >= 48 && byte <= 57) || byte == 45
        }
        func append(_ text: String) { output.append(contentsOf: text.utf8) }

        // Every branch below advances `i` past what it examined, so the scan
        // is linear; cancellation is checked every 64 KB of progress.
        while i < count {
            examined += 1
            if checkCancellation, i >= nextCheck {
                try Task.checkCancellation()
                nextCheck = i + 0x10000
            }
            let byte = bytes[i]
            guard byte == 60 /* < */ else {
                if inTitle { title.append(byte) } else { output.append(byte) }
                i += 1
                continue
            }
            // Comment: skip to "-->".
            if i + 3 < count, bytes[i + 1] == 33, bytes[i + 2] == 45, bytes[i + 3] == 45 {
                var j = i + 4
                while j + 2 < count, !(bytes[j] == 45 && bytes[j + 1] == 45 && bytes[j + 2] == 62) { j += 1; examined += 1 }
                i = min(j + 3, count)
                continue
            }
            // CDATA: skip to "]]>".
            if i + 8 < count, Array(bytes[(i + 1)...(i + 8)]) == Array("![CDATA[".utf8) {
                var j = i + 9
                while j + 2 < count, !(bytes[j] == 93 && bytes[j + 1] == 93 && bytes[j + 2] == 62) { j += 1; examined += 1 }
                i = min(j + 3, count)
                continue
            }
            // <!DOCTYPE ...>, other declarations and <?...?>: skip to ">".
            if i + 1 < count, bytes[i + 1] == 33 || bytes[i + 1] == 63 {
                var j = i + 2
                while j < count, bytes[j] != 62 { j += 1; examined += 1 }
                i = min(j + 1, count)
                continue
            }
            var j = i + 1
            let closing = j < count && bytes[j] == 47 /* / */
            if closing { j += 1 }
            var name: [UInt8] = []
            while j < count, isNameByte(bytes[j]), name.count < 16 {
                examined += 1
                name.append(lower(bytes[j]))
                j += 1
            }
            guard !name.isEmpty else {
                // A bare "<" in text ("a < b"): keep it and move on, without
                // looking for a ">" (that made "<<<<..." quadratic).
                if inTitle { title.append(byte) } else { output.append(byte) }
                i += 1
                continue
            }
            // Find the end of the tag, skipping quoted attribute values.
            var quote: UInt8 = 0
            while j < count {
                examined += 1
                let c = bytes[j]
                if quote != 0 { if c == quote { quote = 0 } }
                else if c == 34 || c == 39 { quote = c }
                else if c == 62 /* > */ { break }
                j += 1
            }
            let tagEnd = min(j + 1, count)
            let tag = String(decoding: name, as: UTF8.self)
            if !closing, skipped.contains(tag) {
                // Skip to the matching close tag (no nesting needed for these).
                let close = Array("</\(tag)".utf8)
                var k = tagEnd
                var found = count
                while k + close.count <= count {
                    examined += 1
                    if bytes[k] == 60 {
                        var matches = true
                        for (offset, expected) in close.enumerated() {
                            examined += 1
                            if lower(bytes[k + offset]) != expected {
                                matches = false
                                break
                            }
                        }
                        if matches { found = k; break }
                    }
                    k += 1
                }
                var after = found
                while after < count, bytes[after] != 62 { after += 1; examined += 1 }
                i = min(after + 1, count)
                output.append(32)
                continue
            }
            switch tag {
            case "title":
                inTitle = !closing
            case "main", "article":
                if !closing {
                    if mainStart == nil, mainDepth == 0 { mainStart = output.count }
                    mainDepth += 1
                } else if mainDepth > 0 {
                    mainDepth -= 1
                    if mainDepth == 0, mainEnd == nil { mainEnd = output.count }
                }
                append("\n")
            case "li":
                append(closing ? "\n" : "\n• ")
            case "td", "th":
                if closing { append(" | ") }
            default:
                if blocks.contains(tag) { append("\n") } else { output.append(32) }
            }
            i = tagEnd
        }

        var body = output
        if let start = mainStart {
            let end = mainEnd ?? output.count
            if end - start > 500 { body = Array(output[start..<end]) }
        }
        let text = PageReader.collapse(decodeEntities(String(decoding: body, as: UTF8.self)))
        let titleText = decodeEntities(String(decoding: title, as: UTF8.self))
            .split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return (titleText.isEmpty ? nil : titleText, text)
    }

    static let entities: [String: String] = [
        "amp": "&", "lt": "<", "gt": ">", "quot": "\"", "apos": "'", "nbsp": " ", "ndash": "–", "mdash": "—",
        "hellip": "…", "rsquo": "’", "lsquo": "‘", "rdquo": "”", "ldquo": "“", "copy": "©", "reg": "®",
        "trade": "™", "euro": "€", "pound": "£", "middot": "·", "times": "×",
    ]

    static func decodeEntities(_ text: String) -> String {
        guard text.contains("&") else { return text }
        var result = ""
        var index = text.startIndex
        while index < text.endIndex {
            if text[index] == "&", let semicolon = text[index...].prefix(10).firstIndex(of: ";") {
                let name = String(text[text.index(after: index)..<semicolon])
                var replacement: String?
                if name.hasPrefix("#x") || name.hasPrefix("#X") {
                    replacement = UInt32(name.dropFirst(2), radix: 16).flatMap(Unicode.Scalar.init).map { String(Character($0)) }
                } else if name.hasPrefix("#") {
                    replacement = UInt32(name.dropFirst()).flatMap(Unicode.Scalar.init).map { String(Character($0)) }
                } else {
                    replacement = entities[name.lowercased()]
                }
                if let replacement {
                    result += replacement
                    index = text.index(after: semicolon)
                    continue
                }
            }
            result.append(text[index])
            index = text.index(after: index)
        }
        return result
    }
}
