@testable import MferenceAppCore
import Testing

/// The picker ignores retired rows, duplicates and empty sections.
@Suite struct ModelPickerGroupingTests {
    @Test(arguments: ModelPickerGrouping.allCases)
    func everySupportedModelIsListedExactlyOnce(_ grouping: ModelPickerGrouping) {
        let listed = grouping.sections(for: AppModel.allCases + AppModel.engineModels).flatMap(\.models)
        #expect(listed.count == AppModel.engineModels.count)
        #expect(listed == AppModel.engineModels)
    }

    @Test func bySizeListsTheThreeCheckpointsInIncreasingOrder() {
        let sections = ModelPickerGrouping.size.sections(for: AppModel.allCases.reversed())
        #expect(sections.map(\.title) == ["Models"])
        #expect(sections.map(\.models) == [[.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B]])
        #expect(sections.allSatisfy { $0.hint == nil })
    }

    @Test func byFamilyHidesUnavailableFamilies() {
        let sections = ModelPickerGrouping.family.sections(for: AppModel.allCases)
        #expect(sections.map(\.title) == ["Gemma", "MiniCPM", "Swift-Qwen", "Pico", "Muse"])
        #expect(sections.map(\.models) == [[.gemma4_12b], [.minicpm5_15b], [.swiftQwen4], [.k2Horizon_3_7b],
                                           [.museGlimmer30B]])
        let two = ModelPickerGrouping.family.sections(for: [.apple, .quick, .swiftQwen4, .gemma4_12b])
        #expect(two.map(\.title) == ["Gemma", "Swift-Qwen"])
        #expect(ModelPickerGrouping.family.sections(for: [.minicpm5_1b, .apple]).isEmpty)
    }

    @Test func appleIsLeftOutWhileNotOfferedAndItsEmptySectionDropped() {
        let offered = AppModel.engineModels
        #expect(!ModelPickerGrouping.size.sections(for: offered).flatMap(\.models).contains(.apple))
        #expect(!ModelPickerGrouping.family.sections(for: offered).map(\.title).contains("Apple"))
    }

    @Test func onlyGemmaIsRecommended() {
        #expect(AppModel.allCases.filter { $0.group == .recommended } == [.gemma4_12b])
        #expect(ModelPickerGrouping(rawValue: "size") == .size)
        // The saved choice reads back as stored.
        #expect(ModelPickerGrouping(rawValue: "family") == .family)
        #expect(ModelPickerGrouping.allCases.map(\.title) == ["By size", "By family"])
    }
}
