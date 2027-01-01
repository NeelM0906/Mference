import Foundation

/// The exact file identity for a downloadable GGUF. All parts must
/// verify before the app offers a model, including Swift-Qwen4's table.
public struct DownloadSource: Sendable, Hashable {
    public let model: AppModel
    public let repository: String
    public let revision: String
    public let fileName: String
    /// The installed name omits the repository's quantization subdirectory.
    public let localFileName: String
    public let sizeBytes: UInt64
    /// Lowercase hex.
    public let sha256: String
    public let licence: String
    /// The file's URL; `resolve` URLs redirect to Hugging Face's CDN.
    public let url: URL
    /// The model's other files, saved beside the main file. The main file is
    /// the one the engine lists the model by, so the download writes it last.
    public let parts: [Part]
    /// The parts an earlier release installed with the same main file. They
    /// keep working where they are on this Mac (`DownloadManager.selected`);
    /// a new download never fetches them.
    public let earlierParts: [Part]

    /// One more pinned file of a model, from its own repository and revision.
    public struct Part: Sendable, Hashable {
        /// The path in the repository.
        public let fileName: String
        /// The name it is saved under: the path's last component.
        public let localFileName: String
        public let sizeBytes: UInt64
        /// Lowercase hex.
        public let sha256: String
        public let url: URL

        public init(repository: String, revision: String, fileName: String, sizeBytes: UInt64, sha256: String,
                    url: URL? = nil) {
            self.fileName = fileName
            self.localFileName = String(fileName.split(separator: "/").last ?? Substring(fileName))
            self.sizeBytes = sizeBytes
            self.sha256 = sha256.lowercased()
            self.url = url ?? DownloadSource.resolveURL(repository: repository, revision: revision,
                                                        fileName: fileName)
        }
    }

    public init(model: AppModel, repository: String, revision: String, fileName: String, sizeBytes: UInt64,
                sha256: String, licence: String, url: URL? = nil, localFileName: String? = nil,
                parts: [Part] = [], earlierParts: [Part] = []) {
        self.model = model
        self.repository = repository
        self.revision = revision
        self.fileName = fileName
        self.localFileName = localFileName ?? fileName
        self.sizeBytes = sizeBytes
        self.sha256 = sha256.lowercased()
        self.licence = licence
        self.url = url ?? Self.resolveURL(repository: repository, revision: revision, fileName: fileName)
        self.parts = parts
        self.earlierParts = earlierParts
    }

    /// The same model with its earlier parts; nil when it has none.
    var earlier: DownloadSource? {
        guard !earlierParts.isEmpty else { return nil }
        return DownloadSource(model: model, repository: repository, revision: revision, fileName: fileName,
                              sizeBytes: sizeBytes, sha256: sha256, licence: licence, url: url,
                              localFileName: localFileName, parts: earlierParts)
    }

    /// Every part that can complete the main file, current ones first.
    var knownParts: [Part] { parts + earlierParts }

    static func resolveURL(repository: String, revision: String, fileName: String) -> URL {
        URL(string: "https://huggingface.co/\(repository)/resolve/\(revision)/\(fileName)")!
    }

    /// Every byte the download fetches: the main file and its parts.
    public var totalBytes: UInt64 { parts.reduce(sizeBytes) { $0 + $1.sizeBytes } }

    public static let product: [AppModel: DownloadSource] = [
        .gemma4_12b: gemma4_12b, .minicpm5_15b: minicpm5_15b, .swiftQwen4: swiftQwen4,
        .k2Horizon_3_7b: k2Horizon_3_7b, .museGlimmer30B: museGlimmer30B,
    ]

    /// The local encoder shares Gemma's installation and verification path.
    public static let imageUnderstanding: [AppModel: DownloadSource] = [
        .gemma4_12b: gemmaImageUnderstanding,
    ]

    /// Hosts a model download may reach (spec 4.4 (b)): Hugging Face and the
    /// CDN its `resolve` URLs redirect to. A host matches itself and its
    /// subdomains.
    public static let allowedHosts = ["huggingface.co", "hf.co"]

    /// Where the app puts downloads: `~/llm-models/gguf`, a directory the
    /// engine's discovery already scans.
    public static var defaultDestination: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "llm-models/gguf", directoryHint: .isDirectory)
    }

    static func isAllowed(host: String?, allowedHosts: [String]) -> Bool {
        guard let host = host?.lowercased() else { return false }
        return allowedHosts.contains { host == $0 || host.hasSuffix("." + $0) }
    }
}

/// The person's go-ahead for one download (L4: a model downloads only after
/// they approve). The UI makes one only from the confirmation dialog that
/// names the model and its size.
public struct DownloadApproval: Sendable, Hashable {
    public let source: DownloadSource
    public let approvedAt: Date

    public init(confirming source: DownloadSource, at date: Date = .now) {
        self.source = source
        self.approvedAt = date
    }
}
