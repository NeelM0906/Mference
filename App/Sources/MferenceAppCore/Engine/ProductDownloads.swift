import Foundation
import MferenceEngine

/// Resolve the engine's file identities here so the UI and installer use the
/// same pins. The two R4 files travel in the offline installer. They have no
/// public download URL. A file URL is used only to verify a local copy.
extension DownloadSource {
    private static func included(_ file: ProductWeights.File) -> DownloadSource {
        DownloadSource(model: .gemma4_12b, repository: "Mference", revision: "v2-r4",
                       fileName: file.fileName, sizeBytes: file.sizeBytes, sha256: file.sha256,
                       licence: "Apache 2.0", url: defaultDestination.appending(path: file.fileName))
    }

    public static let gemma4_12b = included(ProductWeights.gemmaR4)
    public static let gemmaImageUnderstanding = included(ProductWeights.gemmaR4Vision)

    public static let minicpm5_15b: DownloadSource = {
        let file = ProductWeights.miniCPM15
        return DownloadSource(model: .minicpm5_15b, repository: "bartowski/MiniCPM5-15B-A2.5B-GGUF",
                              revision: "8af4eab0f09d09d81cfcaaa5b6e6b85be3ee128a",
                              fileName: file.fileName, sizeBytes: file.sizeBytes,
                              sha256: file.sha256, licence: "Apache 2.0")
    }()

    public static let swiftQwen4: DownloadSource = {
        let file = ProductWeights.swiftQwen4
        let table = ProductWeights.swiftQwen4Table
        let repo = "ukisai/Swift-Qwen4-35B-A3B-GGUF"
        let revision = "660ec6cb76afef682697c24d03c331ee2d9c0d05"
        return DownloadSource(model: .swiftQwen4, repository: repo, revision: revision,
                              fileName: "IQ2_S/" + file.fileName, sizeBytes: file.sizeBytes,
                              sha256: file.sha256, licence: "Apache 2.0", localFileName: file.fileName,
                              parts: [Part(repository: repo, revision: revision,
                                           fileName: "IQ2_S/" + table.fileName,
                                           sizeBytes: table.sizeBytes, sha256: table.sha256)])
    }()
}
