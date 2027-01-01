import Foundation
import MferenceEngine

/// Resolve the engine's file identities here so the UI and installer use the
/// same pins. The offline installer carries the same two R4 files.
extension DownloadSource {
    private static func gemmaR4(_ file: ProductWeights.File) -> DownloadSource {
        DownloadSource(model: .gemma4_12b, repository: "LordNeel/Mference-Mezzo-12B-GGUF",
                       revision: "713e28af1d89f7c1554ec48d92773c3fd0e3acc5",
                       fileName: file.fileName, sizeBytes: file.sizeBytes, sha256: file.sha256,
                       licence: "Apache 2.0")
    }

    public static let gemma4_12b = gemmaR4(ProductWeights.gemmaR4)
    public static let gemmaImageUnderstanding = gemmaR4(ProductWeights.gemmaR4Vision)

    public static let minicpm5_15b: DownloadSource = {
        let file = ProductWeights.miniCPM15
        return DownloadSource(model: .minicpm5_15b, repository: "bartowski/MiniCPM5-15B-A2.5B-GGUF",
                              revision: "8af4eab0f09d09d81cfcaaa5b6e6b85be3ee128a",
                              fileName: file.fileName, sizeBytes: file.sizeBytes,
                              sha256: file.sha256, licence: "Apache 2.0")
    }()

    public static let swiftQwen4: DownloadSource = {
        let file = ProductWeights.swiftQwen4
        let table = ProductWeights.swiftQwen4CompactTable
        let earlierTable = ProductWeights.swiftQwen4Table
        let repo = "ukisai/Swift-Qwen4-35B-A3B-GGUF"
        let revision = "660ec6cb76afef682697c24d03c331ee2d9c0d05"
        return DownloadSource(model: .swiftQwen4, repository: repo, revision: revision,
                              fileName: "IQ2_S/" + file.fileName, sizeBytes: file.sizeBytes,
                              sha256: file.sha256, licence: "Apache 2.0", localFileName: file.fileName,
                              parts: [Part(repository: "kineticforge/Particle-Qwen4-35B-A3B-IQ2-Q1-PLE",
                                           revision: "a08bdcb1eb48f953a8c49869fe9cf86732978e04",
                                           fileName: table.fileName,
                                           sizeBytes: table.sizeBytes, sha256: table.sha256)],
                              earlierParts: [Part(repository: repo, revision: revision,
                                                  fileName: "IQ2_S/" + earlierTable.fileName,
                                                  sizeBytes: earlierTable.sizeBytes,
                                                  sha256: earlierTable.sha256)])
    }()

    public static let k2Horizon_3_7b: DownloadSource = {
        let file = ProductWeights.k2HorizonPareto
        return DownloadSource(model: .k2Horizon_3_7b, repository: "LordNeel/Mference-Pico-3.7B-GGUF",
                              revision: "c0804d59f182da8698079c08ea2ae0c8adbb94ff",
                              fileName: file.fileName, sizeBytes: file.sizeBytes,
                              sha256: file.sha256, licence: "Apache 2.0")
    }()

    public static let museGlimmer30B: DownloadSource = {
        let file = ProductWeights.museGlimmerExactQAD
        return DownloadSource(model: .museGlimmer30B, repository: "LordNeel/Mference-Alto-30B-GGUF",
                              revision: "e1acb714c8a8d504c0c7b0c8d11457086208e3d2",
                              fileName: file.fileName, sizeBytes: file.sizeBytes,
                              sha256: file.sha256, licence: "Apache 2.0")
    }()
}
