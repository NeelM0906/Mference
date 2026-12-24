// swift-tools-version: 6.2
import PackageDescription

// This program installs the prebuilt app. It links neither Mference nor any
// third-party packages and requires no Xcode tools on the destination Mac.
let package = Package(
    name: "MferenceInstaller",
    platforms: [.macOS(.v26)],
    targets: [
        .executableTarget(name: "MferenceInstaller", swiftSettings: [.treatAllWarnings(as: .error)]),
        .testTarget(name: "InstallerTests", dependencies: ["MferenceInstaller"],
                    swiftSettings: [.treatAllWarnings(as: .error)]),
    ]
)
