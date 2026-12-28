import Foundation

extension OpenAgentFeatures {
    /// The Skills section, and skills in a chat ("/", "+" and the model's two
    /// skill tools).
    public static let skills = true
}

extension SkillLibrary {
    /// The app's one library. Nil while skills are not offered: then no
    /// folder is read and nothing is saved.
    static func offered(store: any SettingsStore, folder: URL = SkillLibrary.personalFolder,
                        ownFolder: URL? = SkillLibrary.ownFolder,
                        isOn: Bool = OpenAgentFeatures.skills) -> SkillLibrary? {
        isOn ? SkillLibrary(store: store, personalFolder: folder, builtInFolder: ownFolder) : nil
    }

    /// Mference's own skills, which `bundle.sh` puts into the app. Nil in a
    /// test, which is no app.
    static var ownFolder: URL? {
        guard let folder = Bundle.main.resourceURL?.appending(path: "Skills", directoryHint: .isDirectory),
              FileManager.default.fileExists(atPath: folder.path) else { return nil }
        return folder
    }
}
