import Foundation

/// Ranks files for a query by words and meaning (pipeline board, query path).
///
/// Fusion follows what DigUp measured to beat reciprocal-rank fusion: a
/// file qualifies when its best passage is unusually close in meaning for
/// this query (z ≥ `meaningGate`, against the query's cosine spread over the
/// index) or when it holds at least half the query's words; its score is
/// `wMeaning·max(z, 0) + wWords·coverage^1.5`, plus small bonuses for a name
/// match and for the kind a query names ("screenshot", "pdf"). Results
/// under half the top score are folded as weaker matches, and copies with
/// the same text collapse into one.
public struct FindSearcher: Sendable {
    public let index: FindIndex
    public let embedder: (any FindTextEmbedding)?

    /// z-score a meaning hit needs to count on its own.
    public static let meaningGate: Float = 2.0
    /// Word coverage a file needs to count on words alone.
    public static let wordGate = 0.5
    /// A result under this fraction of the top score is folded away.
    public static let weakFraction = 0.5

    /// Strong meaning-only results (no query word in the passage) whose
    /// closest span is found by embedding the passage's sentences: the chat
    /// tool asks for it, so it reads the part that matched.
    public var meaningFocus: Int

    /// Results that may carry a passage from another page of their file
    /// (`FindResult.otherPassages`): the chat tool asks for it.
    public var otherPassages: Int

    public init(index: FindIndex, embedder: (any FindTextEmbedding)?, meaningFocus: Int = 0, otherPassages: Int = 0) {
        self.index = index
        self.embedder = embedder
        self.meaningFocus = meaningFocus
        self.otherPassages = otherPassages
    }

    /// Words only, for each keystroke: the last word is matched as a prefix.
    public func searchWords(_ query: FindQuery, now: Date = .now) async throws -> FindResults {
        try await search(query, vector: nil, lastIsPrefix: true, now: now)
    }

    /// Words and meaning. `vector` is the query's embedding when the caller
    /// already has it (embedded while typing); otherwise it is computed here.
    public func search(_ query: FindQuery, vector: [Float]? = nil, now: Date = .now) async throws -> FindResults {
        var vector = vector
        if vector == nil, let embedder, try await index.hasVectors {
            vector = try await embedder.embed(query: FindEmbeddingPrompts.query(query.text))
        }
        return try await search(query, vector: vector, lastIsPrefix: false, now: now)
    }

    private func search(_ query: FindQuery, vector: [Float]?, lastIsPrefix: Bool, now: Date) async throws
        -> FindResults {
        let started = Date()
        let words = FindText.queryWords(query.text)
        guard !words.isEmpty || vector != nil else { return FindResults(query: query.text, results: [],
                                                                         wordsOnly: vector == nil, seconds: 0) }
        // Queries made of ids and numbers lean on words.
        let idsOnly = !words.isEmpty && words.allSatisfy { $0.contains(where: \.isNumber) }
        let meaningWeight: Double = idsOnly ? 0.5 : 1
        let wordWeight: Double = idsOnly ? 4 : 2

        // Words: which files hold which query words, and the name matches.
        var wordsByFile: [Int64: Int] = [:]
        var nameFiles = Set<Int64>()
        for (offset, word) in words.enumerated() {
            let prefix = lastIsPrefix && offset == words.count - 1
            for file in try await index.filesContaining(word, isPrefix: prefix) { wordsByFile[file, default: 0] += 1 }
            nameFiles.formUnion(try await index.filesContaining(word, isPrefix: prefix, column: "name"))
        }

        // Meaning: the best passage per file.
        var meaning: [Int64: FindIndex.MeaningHit] = [:]
        if let vector {
            for hit in try await index.meaningHits(vector) where hit.z > (meaning[hit.fileID]?.z ?? -.infinity) {
                meaning[hit.fileID] = hit
            }
        }

        let kindHint = Self.kindNamed(in: words)
        var candidates = Set(wordsByFile.keys).union(meaning.keys)
        let files = try await index.files(ids: Array(candidates))
        let earliest = query.modified.earliest(now: now)
        candidates = candidates.filter { id in
            guard let file = files[id], file.state != .pending else { return false }
            if !query.kind.includes(file.kind) { return false }
            if let earliest, file.modified < earliest { return false }
            if let folder = query.folder.map({ FindPaths.normalize($0.resolvingSymlinksInPath().path) }),
               !(file.path == folder || file.path.hasPrefix(folder.hasSuffix("/") ? folder : folder + "/")) {
                return false
            }
            return true
        }

        struct Scored {
            var fileID: Int64
            var score: Double
            var z: Float?
            var coverage: Double
        }
        var scored: [Scored] = []
        for id in candidates {
            let coverage = words.isEmpty ? 0 : Double(wordsByFile[id] ?? 0) / Double(words.count)
            let z = meaning[id]?.z
            let meaningCounts = (z ?? 0) >= Self.meaningGate
            guard meaningCounts || coverage >= Self.wordGate || nameFiles.contains(id) else { continue }
            var score = meaningWeight * Double(max(z ?? 0, 0)) + wordWeight * pow(coverage, 1.5)
            if nameFiles.contains(id) { score += 0.5 }
            if let kindHint, files[id]?.kind.filter == kindHint {
                score += 1
            }
            scored.append(Scored(fileID: id, score: score, z: z, coverage: coverage))
        }
        scored.sort { $0.score > $1.score }

        // Passages for the top files.
        var results: [FindResult] = []
        var seenHashes: [String: Int] = [:]
        let top = scored.prefix(query.limit * 2)
        var chunkFor: [Int64: Int64] = [:]
        // Which passages of a file hold which query words: asked for, in
        // one batch, where a passage is chosen against meaning. Best effort:
        // without it the page nearest in meaning stands.
        var wordsInFile: [Int64: FindIndex.PageWords] = [:]
        var moved = Set<Int64>()
        var proposed: [Int64: (from: Int64, to: Int64)] = [:]
        let distinctTop = Self.distinctFiles(top.map(\.fileID), files: files, limit: query.limit)
        // Documents only: a picture, video or recording keeps its own match.
        // Chat only: it gets the page nearest in meaning back as a second
        // passage; the Find window opens on that page as it always has.
        let weighed = otherPassages == 0 ? [] : top.filter { distinctTop.contains($0.fileID) && $0.coverage > 0
            && ($0.z ?? 0) >= Self.meaningGate && meaning[$0.fileID] != nil
            && ![.image, .video, .audio].contains(files[$0.fileID]?.kind) }
        if !weighed.isEmpty, !Task.isCancelled {
            wordsInFile = (try? await index.wordsByChunk(fileIDs: weighed.map(\.fileID), words: words,
                                                         lastIsPrefix: lastIsPrefix)) ?? [:]
        }
        for item in top {
            let usesMeaning = (item.z ?? 0) >= Self.meaningGate
            if usesMeaning, let hit = meaning[item.fileID] {
                let chosen = hit.chunkID
                // A broad page (an overview) can be nearest in meaning while
                // another page holds the question's own, rarer words.
                // Only off a page of plain text: a scanned page keeps its place.
                if let found = wordsInFile[item.fileID], found.textPassages.contains(chosen) {
                    let scores = Self.pageScores(holding: found.holding, pages: found.passages)
                    if let better = Self.betterPage(than: chosen, holding: found.holding, scores: scores) {
                        proposed[item.fileID] = (from: chosen, to: better)
                    }
                }
                chunkFor[item.fileID] = chosen
            } else if let chunk = try await index.bestWordChunk(fileID: item.fileID, words: words,
                                                               lastIsPrefix: lastIsPrefix) {
                chunkFor[item.fileID] = chunk
            }
        }
        // A move stands only when the matcher finds the query on the page it
        // leaves, so that page, given back, has a match to centre on.
        if !proposed.isEmpty, !Task.isCancelled,
           let left = try? await index.chunks(ids: proposed.values.map(\.from)) {
            for (fileID, move) in proposed {
                guard let page = left[move.from], Self.matcherFinds(in: page.text, words: words) else { continue }
                chunkFor[fileID] = move.to
                moved.insert(fileID)
            }
        }
        let chunks = try await index.chunks(ids: Array(chunkFor.values))
        let topScore = top.first?.score ?? 0
        var fileOf: [Int64] = []
        for item in top {
            guard let file = files[item.fileID] else { continue }
            if let hash = file.contentHash, let existing = seenHashes[hash] {
                results[existing].copies += 1
                continue
            }
            guard results.count < query.limit else { break }
            let chunk = chunkFor[item.fileID].flatMap { chunks[$0] }
            let modality = chunk?.modality ?? .text
            let meant = (item.z ?? 0) >= Self.meaningGate
            var reasons: [FindMatchReason] = []
            if chunk?.fromOCR == true { reasons.append(.textInImage) }
            switch modality {
            case .image where meant: reasons.append(.picture)
            case .audio where meant: reasons.append(.sound)
            case .text where meant: reasons.append(.meaning)
            default: break
            }
            if item.coverage > 0, chunk?.fromOCR != true, modality == .text { reasons.append(.words) }
            if nameFiles.contains(item.fileID) { reasons.append(.name) }
            let text = modality == .text ? chunk?.text ?? "" : Self.describe(chunk, kind: file.kind)
            let snippet = text.isEmpty || modality != .text
                ? (before: "", hit: "", after: "") : FindText.snippet(of: text, queryWords: words)
            let found: (matches: [FindPassageMatch], best: Int?) = modality == .text
                ? FindText.passageMatches(in: text, queryWords: words, lastIsPrefix: lastIsPrefix) : ([], nil)
            if let hash = file.contentHash { seenHashes[hash] = results.count }
            fileOf.append(item.fileID)
            results.append(FindResult(url: file.url, kind: file.kind, modified: file.modified,
                                      location: chunk?.location, before: snippet.before, hit: snippet.hit,
                                      after: snippet.after, reasons: reasons, score: item.score,
                                      isWeak: item.score < topScore * Self.weakFraction, passage: text,
                                      time: modality == .text ? nil : chunk?.start,
                                      matches: found.matches, bestMatch: found.best))
            results[results.count - 1].fileVersion = FindFileVersion(file)
        }
        if otherPassages > 0, !words.isEmpty, !Task.isCancelled {
            // Text results only (a picture's OCR text is not another page).
            let candidates = results.indices.filter { offset in
                let result = results[offset]
                return !result.isWeak && result.time == nil && !result.passage.isEmpty
                    && chunkFor[fileOf[offset]].flatMap({ chunks[$0] })?.modality == .text
                    && chunkFor[fileOf[offset]].flatMap({ chunks[$0] })?.fromOCR == false
            }
            let eligible = Self.secondPassageResults(
                eligible: candidates, moved: Set(candidates.filter { moved.contains(fileOf[$0]) }), limit: otherPassages)
            let missing = eligible.map { fileOf[$0] }.filter { wordsInFile[$0] == nil }
            if !missing.isEmpty, let more = try? await index.wordsByChunk(fileIDs: missing, words: words,
                                                                            lastIsPrefix: lastIsPrefix) {
                wordsInFile.merge(more) { old, _ in old }
            }
            // Candidates in order: the page nearest in meaning when words
            // chose another, then the best page adding a query word.
            var picks: [(result: Int, chunks: [Int64])] = []
            for offset in eligible {
                let fileID = fileOf[offset]
                guard let primary = chunkFor[fileID], let found = wordsInFile[fileID] else { continue }
                let scores = Self.pageScores(holding: found.holding, pages: found.passages)
                var candidates: [Int64] = []
                if let nearest = meaning[fileID], nearest.chunkID != primary, nearest.z >= Self.meaningGate {
                    candidates.append(nearest.chunkID)
                }
                if let other = Self.otherPage(than: primary, holding: found.holding, scores: scores),
                   !candidates.contains(other) {
                    candidates.append(other)
                }
                if !candidates.isEmpty { picks.append((offset, candidates)) }
            }
            let others = picks.isEmpty || Task.isCancelled ? [:]
                : (try? await index.chunks(ids: picks.flatMap(\.chunks))) ?? [:]
            for pick in picks {
                for id in pick.chunks {
                    guard let chunk = others[id], chunk.modality == .text, !chunk.fromOCR,
                          !chunk.text.isEmpty else { continue }
                    let found = FindText.passageMatches(in: chunk.text, queryWords: words,
                                                        lastIsPrefix: lastIsPrefix)
                    let nearest = moved.contains(fileOf[pick.result]) && meaning[fileOf[pick.result]]?.chunkID == id
                    let other = FindOtherPassage(location: chunk.location, text: chunk.text, matches: found.matches,
                                                 bestMatch: found.best, nearestInMeaning: nearest)
                    // Chunks overlap: a passage whose best sentence is the first's adds nothing.
                    guard Self.keeps(other, beside: results[pick.result]) else { continue }
                    results[pick.result].otherPassages.append(other)
                    break
                }
            }
        }
        if meaningFocus > 0, let vector, let embedder {
            var focused = 0
            for offset in results.indices where focused < meaningFocus && !results[offset].isWeak {
                guard Self.wantsMeaningFocus(results[offset]) else { continue }
                guard !Task.isCancelled else { break }
                focused += 1
                // Best effort: a failure leaves the passage unfocused, never the search failed.
                if let match = try? await Self.meaningMatch(in: results[offset].passage, query: vector,
                                                            embedder: embedder) {
                    results[offset].matches = [match]
                    results[offset].bestMatch = 0
                }
            }
        }
        return FindResults(query: query.text, results: results, wordsOnly: vector == nil,
                           seconds: Date().timeIntervalSince(started))
    }

    /// Each passage of a file scored by the query words it holds, a word
    /// counting for more the fewer of the file's passages hold it (a word on
    /// every page, such as the document's own subject, counts for little).
    static func pageScores(holding: [Int64: Set<Int>], pages: Int) -> [Int64: Double] {
        var holders: [Int: Int] = [:]
        for words in holding.values { for word in words { holders[word, default: 0] += 1 } }
        let total = Double(max(pages, holding.count))
        return holding.mapValues { words in
            words.reduce(0) { $0 + log((total + 1) / (Double(holders[$1] ?? 0) + 0.5)) }
        }
    }

    /// The best-scoring passage other than `chosen`, best first on a tie by
    /// more words, then by position.
    private static func bestOther(than chosen: Int64, holding: [Int64: Set<Int>], scores: [Int64: Double])
        -> Int64? {
        holding.keys.filter { $0 != chosen }.max { left, right in
            let (l, r) = (scores[left] ?? 0, scores[right] ?? 0)
            if l != r { return l < r }
            let (lc, rc) = (holding[left]?.count ?? 0, holding[right]?.count ?? 0)
            if lc != rc { return lc < rc }
            return left > right
        }
    }

    /// A passage to show in place of `chosen` (the one nearest in meaning),
    /// when `chosen` is a broad page (it holds some query word, as an
    /// overview shares a document's vocabulary): the other must hold at
    /// least two query words, more of them than `chosen`, and score higher.
    /// A page holding none is a paraphrase's answer and stays; one shared
    /// word never outweighs meaning, so a one-word query keeps it too.
    static func betterPage(than chosen: Int64, holding: [Int64: Set<Int>], scores: [Int64: Double]) -> Int64? {
        let chosenCount = holding[chosen]?.count ?? 0, chosenScore = scores[chosen] ?? 0
        guard chosenCount > 0 else { return nil }
        let qualifying = holding.filter { id, words in
            id != chosen && words.count >= 2 && words.count > chosenCount
                && scores[id] ?? 0 > chosenScore
        }
        return bestOther(than: chosen, holding: qualifying, scores: scores)
    }

    /// A second passage worth reading beside `primary`: the best one that
    /// holds a query word `primary` lacks. A page with only the same words
    /// (every page of a long file can share them) adds nothing.
    static func otherPage(than primary: Int64, holding: [Int64: Set<Int>], scores: [Int64: Double]) -> Int64? {
        let primaryWords = holding[primary] ?? []
        let adding = holding.filter { $0.key != primary && !$0.value.isSubset(of: primaryWords) }
        return bestOther(than: primary, holding: adding, scores: scores)
    }

    /// The results that get a second passage: the first `limit` eligible,
    /// plus any moved off its page nearest in meaning (it gets that page back).
    static func secondPassageResults(eligible: [Int], moved: Set<Int>, limit: Int) -> [Int] {
        let first = Array(eligible.prefix(limit))
        return first + eligible.dropFirst(limit).filter { moved.contains($0) }
    }

    /// Whether the passage matcher finds a query word in `text` (the
    /// index's stemmer can match a form the matcher does not).
    static func matcherFinds(in text: String, words: [String]) -> Bool {
        !FindText.passageMatches(in: text, queryWords: words).matches.isEmpty
    }

    /// Whether `other` is worth sending beside `result`: the page nearest in
    /// meaning always is; another only when it does not repeat the first.
    static func keeps(_ other: FindOtherPassage, beside result: FindResult) -> Bool {
        other.nearestInMeaning || !repeats(other, of: result)
    }

    /// Whether `other`'s best sentence is the same text as `result`'s.
    static func repeats(_ other: FindOtherPassage, of result: FindResult) -> Bool {
        func sentence(_ text: String, _ matches: [FindPassageMatch], _ best: Int?) -> String? {
            guard let best, matches.indices.contains(best) else { return nil }
            let chars = Array(text), range = matches[best].range
            guard range.upperBound <= chars.count else { return nil }
            return String(chars[range])
        }
        guard let mine = sentence(other.text, other.matches, other.bestMatch) else { return false }
        return mine == sentence(result.passage, result.matches, result.bestMatch)
    }

    /// The first `limit` of `ids` with distinct content (copies collapse).
    static func distinctFiles(_ ids: [Int64], files: [Int64: FindIndex.FileRecord], limit: Int) -> Set<Int64> {
        var seen = Set<String>(), kept = Set<Int64>()
        for id in ids where kept.count < limit {
            guard let file = files[id] else { continue }
            if let hash = file.contentHash, !seen.insert(hash).inserted { continue }
            kept.insert(id)
        }
        return kept
    }

    /// Characters of a meaning span: about two sentences.
    public static let meaningSpanCharacters = 300

    /// A text result matched by meaning alone, too long to show or send
    /// whole without knowing where the meaning is.
    public static func wantsMeaningFocus(_ result: FindResult) -> Bool {
        result.matches.isEmpty && result.time == nil && result.reasons.contains(.meaning)
            && result.passage.count > meaningSpanCharacters * 2
    }

    /// The span of `passage` closest in meaning to the query: runs of whole
    /// sentences up to `meaningSpanCharacters`, embedded and compared with
    /// the query vector. Nil when the passage is one span, or when no span
    /// points the query's way at all (cosine 0 or less).
    public static func meaningMatch(in passage: String, query: [Float], embedder: any FindTextEmbedding)
        async throws -> FindPassageMatch? {
        let chars = Array(passage)
        var groups: [Range<Int>] = []
        for span in FindText.spans(chars) {
            if let last = groups.last, span.upperBound - last.lowerBound <= meaningSpanCharacters {
                groups[groups.count - 1] = last.lowerBound..<span.upperBound
            } else {
                groups.append(span)
            }
        }
        guard groups.count > 1 else { return nil }
        let vectors = try await embedder.embed(documents: groups.map {
            FindEmbeddingInput(title: nil, text: String(chars[$0]))
        })
        guard vectors.count == groups.count else { return nil }
        let wanted = FindVectors.prepare(query)
        var best: (range: Range<Int>, cosine: Float)?
        for (range, vector) in zip(groups, vectors) {
            let cosine = zip(wanted, FindVectors.prepare(vector)).reduce(Float(0)) { $0 + $1.0 * $1.1 }
            if cosine > (best?.cosine ?? 0) { best = (range, cosine) }
        }
        return best.map { FindPassageMatch(range: $0.range, score: 0) }
    }

    /// What a media match is, in words (the preview and chat's Files tool
    /// show it in place of a passage).
    static func describe(_ chunk: FindIndex.StoredChunk?, kind: FindKind) -> String {
        guard let chunk else { return "" }
        let at = chunk.location.map { " at \($0)" } ?? ""
        switch (chunk.modality, kind) {
        case (.image, .video): return "Matched what the video shows\(at)."
        case (.image, _): return "Matched what the picture shows."
        case (.audio, .video): return "Matched what the video sounds like\(at)."
        case (.audio, _): return "Matched what the recording sounds like\(at)."
        case (.text, _): return chunk.text
        }
    }

    /// The kind a query names, if any ("that screenshot with…" → images).
    static func kindNamed(in words: [String]) -> FindKindFilter? {
        for word in words {
            switch word {
            case "screenshot", "screenshots", "photo", "photos", "image", "images", "picture", "pictures", "scan":
                return .images
            case "video", "videos", "clip", "clips", "movie", "film", "footage", "recording", "recordings", "audio",
                 "song", "songs", "music", "podcast", "voice", "memo", "sound":
                return .media
            case "pdf", "pdfs", "document", "documents", "doc", "docs":
                return .documents
            case "slides", "slide", "deck", "presentation", "spreadsheet", "sheet", "sheets", "excel":
                return .slidesAndSheets
            case "code", "function", "swift", "python":
                return .code
            default:
                continue
            }
        }
        return nil
    }
}
