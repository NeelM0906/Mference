import Foundation

/// Where a downloadable product model comes from: one pinned file with its
/// size and SHA-256 (the Hugging Face LFS object id), as recorded in
/// THIRD_PARTY_NOTICES.md, plus the other parts of a split GGUF (Qwen4).
/// Only the GGUF product models download from the app; native installs come
/// from `MferenceRepack`.
public struct DownloadSource: Sendable, Hashable {
    public let model: AppModel
    public let repository: String
    public let revision: String
    public let fileName: String
    /// The name the file is saved under; the repository's `fileName` unless
    /// that name is too generic to share a folder (Quick's projector) or the
    /// file sits in a folder of the repository (Qwen4).
    public let localFileName: String
    public let sizeBytes: UInt64
    /// Lowercase hex.
    public let sha256: String
    public let licence: String
    /// The file's URL; `resolve` URLs redirect to Hugging Face's CDN.
    public let url: URL
    /// The other parts of a split GGUF (llama.cpp's `-0000N-of-0000M`
    /// names), saved beside the main file. The main file is part 1, the one
    /// the engine lists the model by, so the download writes it last.
    public let parts: [Part]

    /// One more pinned file of a split GGUF, from the same repository and
    /// revision.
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
                parts: [Part] = []) {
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
    }

    static func resolveURL(repository: String, revision: String, fileName: String) -> URL {
        URL(string: "https://huggingface.co/\(repository)/resolve/\(revision)/\(fileName)")!
    }

    /// Every byte the download fetches: the main file and its parts.
    public var totalBytes: UInt64 { parts.reduce(sizeBytes) { $0 + $1.sizeBytes } }

    /// Quick: unsloth Qwen3.5-4B UD-Q4_K_XL (L1).
    public static let quick = DownloadSource(
        model: .quick, repository: "unsloth/Qwen3.5-4B-GGUF",
        revision: "e87f176479d0855a907a41277aca2f8ee7a09523",
        fileName: "Qwen3.5-4B-UD-Q4_K_XL.gguf", sizeBytes: 2_912_109_728,
        sha256: "b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7",
        licence: "Apache 2.0")

    /// Deep: ISTA-DASLab Qwen3.8-27B GSQ-RCO IQ3_S with the MTP head (L1).
    public static let deep = DownloadSource(
        model: .deep, repository: "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF",
        revision: "d562806dbafae37109975e970aae91b43e73b440",
        fileName: "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf", sizeBytes: 12_120_016_960,
        sha256: "58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f",
        licence: "Apache 2.0")

    /// Bonsai 2.5 27B: PrismML's ternary Qwen3.8-27B in llama.cpp's stock
    /// `Q2_0`, with the MTP head.
    public static let bonsai27b = DownloadSource(
        model: .bonsai27b, repository: "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        revision: "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
        fileName: "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf", sizeBytes: 7_912_178_944,
        sha256: "b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306",
        licence: "Apache 2.0")

    /// MiniCPM5 15B-A2.5B: bartowski's imatrix Q4_K_M of OpenBMB's MoE.
    public static let minicpm5_15b = DownloadSource(
        model: .minicpm5_15b, repository: "bartowski/MiniCPM5-15B-A2.5B-GGUF",
        revision: "8af4eab0f09d09d81cfcaaa5b6e6b85be3ee128a",
        fileName: "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", sizeBytes: 9_775_936_800,
        sha256: "ccf8adba767a0a9ab9314379fb6f0d73ccb099e65491879b9f7386a7f6100b27",
        licence: "Apache 2.0")

    /// Qwen4 35B-A3B: Unsloth's UD-IQ3_S in two parts, the trunk with its
    /// MTP head (part 1) and the per-layer token embedding table (part 2).
    public static let qwen4 = DownloadSource(
        model: .qwen4, repository: "unsloth/Qwen4-35B-A3B-GGUF",
        revision: "baa46a43ed24a6d0a8f058087cab2cae7f4e84cd",
        fileName: "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", sizeBytes: 18_288_935_008,
        sha256: "63ad2e3c3a7c34cc35d68f94e57a9de3b809831f869510fc2a31663874f21f74",
        licence: "Apache 2.0", localFileName: "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        parts: [Part(repository: "unsloth/Qwen4-35B-A3B-GGUF",
                     revision: "baa46a43ed24a6d0a8f058087cab2cae7f4e84cd",
                     fileName: "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf", sizeBytes: 11_520_258_240,
                     sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")])

    public static let product: [AppModel: DownloadSource] = [
        .quick: quick, .deep: deep, .bonsai27b: bonsai27b, .minicpm5_15b: minicpm5_15b, .qwen4: qwen4,
    ]

    /// Quick's image understanding: the vision projector of the same
    /// revision (`mmproj-F16.gguf`), saved under a name of its own so it can
    /// sit beside other models' projectors; the engine pairs it with Quick.
    public static let quickImageUnderstanding = DownloadSource(
        model: .quick, repository: "unsloth/Qwen3.5-4B-GGUF",
        revision: "e87f176479d0855a907a41277aca2f8ee7a09523",
        fileName: "mmproj-F16.gguf", sizeBytes: 672_423_616,
        sha256: "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
        licence: "Apache 2.0", localFileName: "Qwen3.5-4B-mmproj-F16.gguf")

    /// Deep's image understanding: the vision projector of the same revision.
    public static let deepImageUnderstanding = DownloadSource(
        model: .deep, repository: "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF",
        revision: "d562806dbafae37109975e970aae91b43e73b440",
        fileName: "mmproj-Qwen3.8-27B-BF16.gguf", sizeBytes: 931_146_528,
        sha256: "13cb7bebccbd04afc8f4090cb949ecf8937cdf7377c5799b1a0c594e7c0d3e16",
        licence: "Apache 2.0")

    /// Bonsai's image understanding: the Q8_0 vision projector of the same
    /// revision.
    public static let bonsai27bImageUnderstanding = DownloadSource(
        model: .bonsai27b, repository: "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        revision: "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
        fileName: "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf", sizeBytes: 629_246_976,
        sha256: "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903",
        licence: "Apache 2.0")

    /// The optional image-understanding add-ons, by the model they extend.
    /// They download through their own `DownloadManager` into the same folder
    /// as the models.
    public static let imageUnderstanding: [AppModel: DownloadSource] = [
        .quick: quickImageUnderstanding, .deep: deepImageUnderstanding,
        .bonsai27b: bonsai27bImageUnderstanding,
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

/// The person's go-ahead for one download (L4: Deep downloads only after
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
