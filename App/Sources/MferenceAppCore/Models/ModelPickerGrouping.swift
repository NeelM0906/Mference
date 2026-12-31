import Foundation

/// One section per family, or a compact list ordered by size.
public enum ModelPickerGrouping: String, Sendable, Hashable, CaseIterable, Identifiable {
    case size
    case family

    /// The `UserDefaults` key the picker keeps the choice under.
    public static let storageKey = "modelPickerGrouping"

    public var id: String { rawValue }

    /// The switch's label ("By size").
    public var title: String {
        switch self {
        case .size: "By size"
        case .family: "By family"
        }
    }

    /// One picker section.
    public struct Section: Sendable, Hashable, Identifiable {
        public let title: String
        /// Small text after the title ("up to 4B"), or nil.
        public let hint: String?
        public let models: [AppModel]

        public var id: String { title }
    }

    public func sections(for models: [AppModel]) -> [Section] {
        let offered = Set(models)
        let layout: [(String, String?, [AppModel])] = switch self {
        case .size:
            [("Models", nil, AppModel.engineModels)]
        case .family:
            [(AppModel.gemma4_12b.name, nil, [.gemma4_12b]), ("MiniCPM", nil, [.minicpm5_15b]),
             ("Swift-Qwen", nil, [.swiftQwen4]), (AppModel.k2Horizon_3_7b.name, nil, [.k2Horizon_3_7b]),
             (AppModel.museGlimmer30B.name, nil, [.museGlimmer30B])]
        }
        return layout.compactMap { title, hint, members in
            let shown = members.filter(offered.contains)
            return shown.isEmpty ? nil : Section(title: title, hint: hint, models: shown)
        }
    }
}
