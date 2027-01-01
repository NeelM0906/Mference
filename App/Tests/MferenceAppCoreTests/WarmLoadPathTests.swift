import Foundation
import MferenceEngine
import Testing
@testable import MferenceAppCore

@MainActor
@Suite struct WarmLoadPathTests {
    @Test(arguments: ["/fixture/private-parent/scratch/", "/Volumes/Private Transfer/transfer/",
                      "/Users/Private Name/Library/Application Support/Mference/", "~/llm-models/gguf/"])
    func loadFailureDoesNotPublishPrivateDirectories(_ root: String) throws {
        let files: [(AppModel, ProductWeights.File)] = [
            (.minicpm5_15b, ProductWeights.miniCPM15), (.swiftQwen4, ProductWeights.swiftQwen4),
            (.swiftQwen4, ProductWeights.swiftQwen4Table),
            (.swiftQwen4, ProductWeights.swiftQwen4CompactTable), (.gemma4_12b, ProductWeights.gemmaR4)
        ]
        for (model, file) in files {
            let failure = LlamaBackendError.modelLoadFailed(root + file.fileName)
            let details = try checkSurfaces(failure, model: model)
            #expect(details.contains(file.fileName))
            #expect(!details.contains("/"))
            #expect(!details.contains("Private"))
        }
    }

    @Test func unknownTransferFilenameStaysPrivate() throws {
        let path = "/Volumes/Project Drive/transfer/\nAda’s private import.gguf.part"
        let details = try checkSurfaces(.modelLoadFailed(path), model: .swiftQwen4)
        #expect(!details.contains("Project"))
        #expect(!details.contains("Ada"))
        #expect(!details.contains("/"))
        #expect(details.contains("model file"))
    }

    @Test func projectorOpeningAlsoCoversGeneration() throws {
        let file = ProductWeights.gemmaR4Vision.fileName
        let failure = LlamaBackendError.projectorFailed("could not load /Users/Private Name/\(file)")
        let details = try checkSurfaces(failure, model: .gemma4_12b)
        #expect(details.contains(file))
        #expect(!details.contains("/"))
        let mapped = EngineService.map(failure, stage: .generation) as? EngineServiceError
        #expect(mapped == .generationFailed(details))
    }

    @Test func unrelatedDetailsAndCancellationSurvive() throws {
        for failure in [LlamaBackendError.memoryUnavailable, .decodeFailed(-1),
                        .projectorFailed("could not load image metadata"),
                        .projectorFailed("invalid size 1/2"), .invalidChatTemplate("a/b")] {
            let details = try checkSurfaces(failure, model: .minicpm5_15b)
            #expect(details == failure.description)
        }
        #expect(EngineService.map(CancellationError(), stage: .load) is CancellationError)
        #expect(EngineService.status(EngineHostStatus()).lastLoadFailure == nil)
    }

    private func checkSurfaces(_ failure: LlamaBackendError, model: AppModel) throws -> String {
        let raw = String(describing: failure)
        var host = EngineHostStatus()
        host.lastLoadFailure = EngineLoadFailure(modelID: model.modelID, message: raw)
        let status = EngineService.status(host)
        #expect(status.lastLoadFailureModel == model)
        let details = try #require(status.lastLoadFailure)
        #expect(!details.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        let mapped = EngineService.map(failure, stage: .load)
        #expect((mapped as? EngineServiceError) == .loadFailed(details))
        #expect(ChatViewModel.message(for: mapped) == EngineServiceError.loadFailed(details).userMessage)
        #expect(host.lastLoadFailure?.message == raw)
        return details
    }
}
