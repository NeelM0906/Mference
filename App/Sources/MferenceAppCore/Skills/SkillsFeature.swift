import Foundation

extension OpenAgentFeatures {
    /// The Skills section, and skills in a chat ("/", "+" and the model's two
    /// skill tools).
    public static let skills = false
}

extension SkillLibrary {
    /// The app's one library. Nil while skills are not offered: then no
    /// folder is read and nothing is saved.
    static func offered(store: any SettingsStore, folder: URL = SkillLibrary.personalFolder,
                        isOn: Bool = OpenAgentFeatures.skills) -> SkillLibrary? {
        isOn ? SkillLibrary(store: store, personalFolder: folder) : nil
    }
}
