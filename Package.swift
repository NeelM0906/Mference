// swift-tools-version: 6.2
import PackageDescription

// llama.cpp (Sources/LlamaCpp) is built with the defines its CMake build uses
// on Apple arm64 with Metal on: CPU backend with llamafile, repack and
// Accelerate; no BLAS backend; Metal kernels compiled from source at device
// init. See Sources/LlamaCpp/vendoring/VENDORING.md.
let llamaCppDefines: [(String, String?)] = [
    ("GGML_USE_CPU", nil),
    ("GGML_USE_METAL", nil),
    ("GGML_USE_ACCELERATE", nil),
    ("ACCELERATE_NEW_LAPACK", nil),
    ("ACCELERATE_LAPACK_ILP64", nil),
    ("GGML_USE_LLAMAFILE", nil),
    ("GGML_USE_CPU_REPACK", nil),
    ("GGML_SCHED_MAX_COPIES", "4"),
    ("_DARWIN_C_SOURCE", nil),
    ("_XOPEN_SOURCE", "600"),
]
let llamaCppHeaderPaths = [
    "ggml/src", "ggml/src/ggml-cpu", "ggml/src/ggml-metal", "src", "common", "vendor", "tools/mtmd",
]
// Keep Clang's __FILE__ diagnostics useful without embedding the builder's
// checkout in a distributed executable. Debuggers keep the original paths.
let llamaCppSourceMap = "-fmacro-prefix-map=\(Context.packageDirectory)=."
// ggml-metal's Objective-C uses manual retain/release, so ARC (which SwiftPM
// enables for Objective-C) is off. Upstream's warnings are not ours to fix, so
// they are silenced for this target only, as upstream's own builds do.
let llamaCppCSettings: [CSetting] =
    llamaCppDefines.map { CSetting.define($0.0, to: $0.1) }
    + llamaCppHeaderPaths.map { CSetting.headerSearchPath($0) }
    + [.define("NDEBUG", .when(configuration: .release)), .unsafeFlags(["-fno-objc-arc", "-w"]),
       .unsafeFlags([llamaCppSourceMap], .when(configuration: .release))]
let llamaCppCXXSettings: [CXXSetting] =
    llamaCppDefines.map { CXXSetting.define($0.0, to: $0.1) }
    + llamaCppHeaderPaths.map { CXXSetting.headerSearchPath($0) }
    // SwiftPM defines DEBUG=1 in debug builds; mtmd-audio.cpp has a
    // `constexpr bool DEBUG`, so the macro is taken back for this target.
    + [.define("NDEBUG", .when(configuration: .release)), .unsafeFlags(["-w", "-UDEBUG"]),
       .unsafeFlags([llamaCppSourceMap], .when(configuration: .release))]

// macOS 26 / iOS 26 is the floor (maintainer decision, 2026-11-18); macOS 26
// runs on every Apple Silicon Mac. Shaders always compile at MSL 4.0.
let package = Package(
    name: "Mference",
    platforms: [
        .macOS(.v26),
        .iOS(.v26),
    ],
    products: [
        .library(name: "Mference", targets: ["Mference"]),
        .library(name: "MferenceEngine", targets: ["MferenceEngine"]),
        // The installer's library, so the Mac app installs native models
        // in-process. It does not depend on `Mference`.
        .library(name: "MferenceRepackCore", targets: ["MferenceRepackCore"]),
        .executable(name: "MferenceRepack", targets: ["MferenceRepack"]),
        .executable(name: "MferenceCLI", targets: ["MferenceCLI"]),
        .executable(name: "MferenceServer", targets: ["MferenceServer"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
        // Preserve canonical template bytes, including whitespace next to '{'.
        .package(path: "Vendor/swift-jinja"),
        .package(url: "https://github.com/apple/swift-nio.git", exact: "2.99.0"),
    ],
    targets: [
        .target(
            name: "Mference",
            dependencies: [
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Jinja", package: "swift-jinja"),
            ],
            path: "Sources/Mference",
            resources: [
                .copy("Metal"),
            ]
        ),
        .target(
            name: "MferenceRepackCore",
            path: "Sources/MferenceRepack/Core"
        ),
        .executableTarget(
            name: "MferenceRepack",
            dependencies: ["MferenceRepackCore"],
            path: "Sources/MferenceRepack/Command"
        ),
        .target(
            name: "MferenceCLICore",
            dependencies: ["Mference"],
            path: "Sources/MferenceCLI",
            exclude: ["Command"]
        ),
        .executableTarget(
            name: "MferenceCLI",
            dependencies: ["MferenceCLICore"],
            path: "Sources/MferenceCLI/Command"
        ),
        .target(
            name: "MferenceServerCore",
            dependencies: [
                "Mference",
                "MferenceEngine",
                .product(name: "NIOCore", package: "swift-nio"),
                .product(name: "NIOPosix", package: "swift-nio"),
                .product(name: "NIOHTTP1", package: "swift-nio"),
            ],
            path: "Sources/MferenceServer/Core"
        ),
        .executableTarget(
            name: "MferenceServer",
            dependencies: ["MferenceServerCore"],
            path: "Sources/MferenceServer/Command"
        ),
        .target(
            name: "MferenceEngine",
            dependencies: ["Mference", "LlamaCpp", .product(name: "Jinja", package: "swift-jinja")],
            path: "Sources/MferenceEngine"
        ),
        .target(
            name: "LlamaCpp",
            path: "Sources/LlamaCpp",
            exclude: ["vendoring"],
            resources: [
                .copy("ggml/src/ggml-metal/kernels"),
                .copy("ggml/src/ggml-metal/ggml-metal-impl.h"),
                .copy("ggml/src/ggml-common.h"),
            ],
            cSettings: llamaCppCSettings,
            cxxSettings: llamaCppCXXSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("Foundation"),
                .linkedFramework("Metal"),
            ]
        ),
        .target(
            name: "MferenceValidationSupport",
            dependencies: ["Mference"],
            path: "Sources/MferenceValidation/Support"
        ),
        .testTarget(
            name: "MferenceTestsCore",
            dependencies: ["Mference", "MferenceValidationSupport", "MferenceRepackCore", "MferenceCLICore",
                           .product(name: "Jinja", package: "swift-jinja")],
            path: "Tests/Mference/Core",
            resources: [.copy("Tokenization/Fixtures")]
        ),
        .testTarget(
            name: "JinjaCompatibilityTests",
            dependencies: [.product(name: "Jinja", package: "swift-jinja")],
            path: "Vendor/swift-jinja/Tests/JinjaTests"
        ),
        .testTarget(
            name: "MferenceRepackTests",
            dependencies: ["MferenceRepackCore"],
            path: "Tests/MferenceRepack/Core"
        ),
        .testTarget(
            name: "LlamaCppTests",
            dependencies: ["LlamaCpp"],
            path: "Tests/LlamaCpp"
        ),
        .testTarget(
            name: "MferenceServerTests",
            dependencies: [
                "MferenceServerCore",
                "MferenceEngine",
                .product(name: "NIOEmbedded", package: "swift-nio"),
            ],
            path: "Tests/MferenceServer",
            resources: [.copy("Fixtures")]
        ),
        .testTarget(
            name: "MferenceEngineTests",
            dependencies: ["MferenceEngine", "Mference"],
            path: "Tests/MferenceEngine"
        ),
    ],
    cLanguageStandard: .gnu11,
    cxxLanguageStandard: .gnucxx17
)
