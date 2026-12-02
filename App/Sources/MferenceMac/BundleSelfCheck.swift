import Foundation
import Security

/// `Mference --verify-bundle`: resolves the SwiftPM resource bundles the same
/// way their generated `Bundle.module` accessors do in an app
/// (`Bundle.main.resourceURL/<name>.bundle`) and checks the files the engine
/// opens at load time are there. `Scripts/bundle.sh` runs it on the assembled
/// app; it never touches Metal or a model.
enum BundleSelfCheck {
    struct Requirement {
        let bundleName: String
        /// Paths inside the bundle's resources that must exist.
        let paths: [String]
        /// Directories inside the bundle that must each hold at least one file
        /// with this extension.
        let nonEmpty: [(directory: String, fileExtension: String)]
    }

    static let requirements: [Requirement] = [
        // The engine's only resource folder since the retired families
        // (Gemma 4 included) were removed in 5655b3d0.
        Requirement(bundleName: "Mference_Mference", paths: ["Metal"],
                    nonEmpty: [("Metal", "metal")]),
        Requirement(bundleName: "Mference_LlamaCpp",
                    paths: ["kernels", "ggml-metal-impl.h", "ggml-common.h"],
                    nonEmpty: [("kernels", "metal")]),
    ]

    /// Returns the failures (empty when every bundle loads).
    static func run(resourceURL: URL? = Bundle.main.resourceURL,
                    requirements: [Requirement] = requirements) -> [String] {
        guard let resourceURL else { return ["Bundle.main.resourceURL is nil"] }
        var failures: [String] = []
        let files = FileManager.default
        for requirement in requirements {
            let url = resourceURL.appendingPathComponent(requirement.bundleName + ".bundle")
            guard let bundle = Bundle(url: url), let root = bundle.resourceURL else {
                failures.append("\(requirement.bundleName).bundle does not load from \(url.path)")
                continue
            }
            for path in requirement.paths where !files.fileExists(atPath: root.appendingPathComponent(path).path) {
                failures.append("\(requirement.bundleName).bundle is missing \(path)")
            }
            for (directory, fileExtension) in requirement.nonEmpty {
                let found = files.enumerator(at: root.appendingPathComponent(directory),
                                             includingPropertiesForKeys: nil)?
                    .contains { ($0 as? URL)?.pathExtension == fileExtension } ?? false
                if !found {
                    failures.append("\(requirement.bundleName).bundle has no .\(fileExtension) file under \(directory)")
                }
            }
        }
        return failures
    }

    /// The frameworks the executable loads at launch, in `Contents/Frameworks`.
    static let frameworks = ["Sparkle"]

    /// Checks each framework is in the app, loads as a bundle, has a valid
    /// signature, and is signed by the app's team (both nil for ad hoc and
    /// local signing). Returns the failures.
    static func runFrameworks(bundleURL: URL = Bundle.main.bundleURL,
                              frameworks: [String] = frameworks) -> [String] {
        let directory = bundleURL.appendingPathComponent("Contents/Frameworks")
        let appTeam = signature(of: bundleURL).team
        var failures: [String] = []
        for name in frameworks {
            let url = directory.appendingPathComponent(name + ".framework")
            guard FileManager.default.fileExists(atPath: url.path), Bundle(url: url) != nil else {
                failures.append("\(name).framework is missing from Contents/Frameworks")
                continue
            }
            let framework = signature(of: url)
            if !framework.isValid {
                failures.append("\(name).framework is not validly signed")
            } else if framework.team != appTeam {
                failures.append("\(name).framework is signed by team \(framework.team ?? "none"), the app by \(appTeam ?? "none")")
            }
        }
        return failures
    }

    /// Whether the code at `url` has a valid signature, and its team.
    static func signature(of url: URL) -> (isValid: Bool, team: String?) {
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code else {
            return (false, nil)
        }
        let isValid = SecStaticCodeCheckValidity(code, SecCSFlags(rawValue: kSecCSStrictValidate), nil) == errSecSuccess
        var info: CFDictionary?
        guard SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess,
              let info = info as? [String: Any] else {
            return (isValid, nil)
        }
        return (isValid, info[kSecCodeInfoTeamIdentifier as String] as? String)
    }
}
