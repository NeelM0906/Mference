/// Immutable file identities shared by the catalog, the app and the offline installer.
/// A variant or quantization change requires a new identity and memory profile.
public enum ProductWeights {
    public struct File: Sendable, Hashable {
        public let fileName: String
        public let sizeBytes: UInt64
        public let sha256: String
    }

    public static let gemmaR4 = File(
        fileName: "gemma4-12b-mference-v2-r4-Q4_K_M.gguf", sizeBytes: 7_381_377_792,
        sha256: "353689371aa274a6f697d68e81894b2909449139fdc817c9c96b9fd15cd91fa5")
    public static let gemmaR4Vision = File(
        fileName: "gemma4-12b-mference-v2-r4-mmproj-F16.gguf", sizeBytes: 122_031_040,
        sha256: "c98c069a7979eebb2b76429876b0d907d0f4153a0ac73458dc6f12e1c79f45d6")
    public static let miniCPM15 = File(
        fileName: "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", sizeBytes: 9_775_936_800,
        sha256: "ccf8adba767a0a9ab9314379fb6f0d73ccb099e65491879b9f7386a7f6100b27")
    public static let swiftQwen4 = File(
        fileName: "Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf", sizeBytes: 14_020_075_488,
        sha256: "db810cf9580d04ed27683fe675c56eb771a469e1ece200b28391f2bb2a06aee0")
    public static let swiftQwen4Table = File(
        fileName: "Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf", sizeBytes: 11_520_258_240,
        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
    /// The smaller n-gram table, used with the same main file when
    /// `swiftQwen4Table` is not installed.
    public static let swiftQwen4CompactTable = File(
        fileName: "Qwen4-35B-A3B-PLE-Q1_0.gguf", sizeBytes: 2_880_064_704,
        sha256: "a741ec2df23849e89726c7a2bef845ca1b40c3db09e5a192106d5e4f7833926b")
    public static let k2HorizonPareto = File(
        fileName: "K2-Horizon-3.7B-Pareto-Q5_K_M.gguf", sizeBytes: 3_643_791_776,
        sha256: "460f86b87e23f4f2edc2e8d0a8ab757b4c994f4b2f314d29b3ae0db6e6a8854a")
    public static let museGlimmerExactQAD = File(
        fileName: "Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf", sizeBytes: 8_932_520_992,
        sha256: "75661a83ca8b5f466451957d69255d402f60f49ba0eec6c62f29532e22808b38")
}
