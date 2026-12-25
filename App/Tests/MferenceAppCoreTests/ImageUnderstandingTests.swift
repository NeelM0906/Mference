import AppKit
import Foundation
@testable import MferenceAppCore
import MferenceEngine
import SwiftData
import Testing
import UniformTypeIdentifiers

/// Image handling through the model-free engine contract. Gemma ships
/// with a paired image encoder. If it is missing, OCR remains available.
@Suite(.serialized) struct ImageUnderstandingTests {
    static func png(width: Int = 64, height: Int = 48) throws -> Data {
        let context = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                             bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try #require(context.makeImage())
        let data = NSMutableData()
        let destination = try #require(CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        #expect(CGImageDestinationFinalize(destination))
        return data as Data
    }

    /// The prompt size the engine reports for one turn, which the fake
    /// engine grows by `FakeEngineModel.imageTokens` per picture it gets.
    static func promptTokens(_ engine: EngineService, images: [ChatImage]) async throws -> Int {
        let turn = ChatTurn(role: .user, content: "What is this?", images: images)
        for try await update in engine.generate(model: .gemma4_12b, turns: [turn], options: GenerationOptions()) {
            if case .prepared(let tokens, _) = update { return tokens }
        }
        Issue.record("no prepared update")
        return -1
    }

    // MARK: Engine contract

    @Test func picturesReachOnlyAModelThatSeesThem() async throws {
        let picture = ChatImage(data: try Self.png())
        let seeing = AppServices.fakeEngine(installed: [.gemma4_12b], seeing: [.gemma4_12b])
        let option = try #require(await seeing.models().first { $0.model == .gemma4_12b })
        #expect(option.seesImages)
        #expect(option.imageUnderstandingBytes == DownloadSource.gemmaImageUnderstanding.sizeBytes)
        let textOnly = try await Self.promptTokens(seeing, images: [])
        #expect(try await Self.promptTokens(seeing, images: [picture]) == textOnly + FakeEngineModel.imageTokens)
        #expect(try await Self.promptTokens(seeing, images: [picture, picture])
            == textOnly + 2 * FakeEngineModel.imageTokens)
        // Bytes ImageIO cannot read are left out rather than failing the turn.
        #expect(try await Self.promptTokens(seeing, images: [ChatImage(data: Data("not a picture".utf8))]) == textOnly)
        await seeing.shutdown()

        let blind = AppServices.fakeEngine(installed: [.gemma4_12b])
        #expect(await blind.models().first { $0.model == .gemma4_12b }?.seesImages == false)
        #expect(try await Self.promptTokens(blind, images: [picture]) == textOnly)
        await blind.shutdown()
    }

    @Test func onlyGemmaUsesTheIncludedImageEncoder() {
        #expect(AppModel.engineModels.filter(\.supportsImageUnderstanding) == [.gemma4_12b])
        // A spurious pairing in the catalog cannot give other models vision.
        let options = EngineService.options(catalog: AppServices.fakeCatalog(AppModel.engineModels,
                                                                            seeing: AppModel.engineModels),
                                            status: EngineHostStatus(), physicalMemory: 64 << 30)
        #expect(options.filter(\.seesImages).map(\.model) == [.gemma4_12b])
        #expect(options.filter { !$0.seesImages }.allSatisfy { $0.imageUnderstandingLocation == nil })
    }

    // MARK: What the model reads

    static let picture = ChatAttachment(filename: "sign.png", kind: .image, byteCount: 10, text: "NO PARKING",
                                        imageData: Data([1, 2, 3]))
    static let blank = ChatAttachment(filename: "cat.png", kind: .image, byteCount: 10, text: "",
                                      imageData: Data([4, 5]))

    @Test func aModelThatSeesGetsThePixelsAndTheText() {
        let seen = ChatAttachment.modelContent(message: "What does it say?", attachments: [Self.picture],
                                               budget: 1_000, seesImages: true)
        #expect(seen.contains("(An image, shown to you. The text read from it:)\nNO PARKING"))
        let blank = ChatAttachment.modelContent(message: "What is it?", attachments: [Self.blank],
                                                budget: 1_000, seesImages: true)
        #expect(blank.contains("(An image, shown to you. No text was found in it.)"))
        #expect(ChatAttachment.images(of: [Self.picture, Self.blank]).map(\.data) == [Data([1, 2, 3]), Data([4, 5])])

        // Without vision, Phase 1's wording, unchanged.
        let text = ChatAttachment.modelContent(message: "What is it?", attachments: [Self.blank], budget: 1_000)
        #expect(text.contains("(An image. No text was found in it, and this model cannot see images.)"))
        // A picture kept before Mference stored pixels is text only, even on a seeing model.
        var old = Self.blank
        old.imageData = nil
        #expect(ChatAttachment.modelContent(message: "?", attachments: [old], budget: 1_000, seesImages: true)
            .contains("this model cannot see images"))
    }

    @Test func attachmentsStoredBeforePhaseTwoStillDecode() throws {
        let json = #"[{"id":"6F9619FF-8B86-D011-B42D-00C04FC964FF","filename":"a.png","kind":"image","byteCount":3,"text":"","truncated":false}]"#
        let decoded = try JSONDecoder().decode([ChatAttachment].self, from: Data(json.utf8))
        #expect(decoded.first?.imageData == nil)
    }

    @Test @MainActor func historyTurnsCarryTheirPicturesOnlyForASeeingModel() throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let chat = try store.createConversation(model: .gemma4_12b, webEnabled: false, isPrivate: false, now: .now)
        _ = try store.append(to: chat, role: .user, content: "What is this?", now: .now) {
            $0.attachments = [Self.picture]
        }
        _ = try store.append(to: chat, role: .assistant, content: "A sign.", now: .now) { _ in }
        _ = try store.append(to: chat, role: .user, content: "And the colour?", now: .now) { _ in }

        let seen = store.turns(for: chat, seesImages: true)
        #expect(seen.first?.images == [ChatImage(data: Data([1, 2, 3]))])
        #expect(seen.dropFirst().allSatisfy { $0.images.isEmpty })
        #expect(store.turns(for: chat).allSatisfy { $0.images.isEmpty })
    }

    @Test func aReadPictureKeepsAScaledJPEG() async throws {
        let folder = try FindTempFolder()
        let big = try FindSpeedTests.textImage(folder.url.appending(path: "big.png"), lines: ["EXIT"])
        let reader = ChatAttachmentReader(extractor: InProcessFindExtractor(timeout: .seconds(60)))
        let attachment = try await reader.read(big).get()
        let data = try #require(attachment.imageData)
        let source = try #require(CGImageSourceCreateWithData(data as CFData, nil))
        #expect(CGImageSourceGetType(source) as String? == UTType.jpeg.identifier)
        let properties = try #require(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
        let width = try #require(properties[kCGImagePropertyPixelWidth] as? Int)
        #expect(width == 1_200)  // under imageSide: not enlarged

        let notes = try folder.write("notes.txt", "plain text")
        #expect(try await reader.read(notes).get().imageData == nil)
    }

    // MARK: The chat's offer

    @MainActor final class FakeOffering: ImageUnderstandingOffering {
        var hasOffered = false
        var downloads: [AppModel] = []
        func downloadBytes(for model: AppModel) -> UInt64? {
            DownloadSource.imageUnderstanding[model]?.sizeBytes
        }
        func download(_ model: AppModel) { downloads.append(model) }
    }

    @MainActor static func chat(options: [ModelOption], offering: FakeOffering) throws -> ChatViewModel {
        let service = ScriptedEngineService(options: options)
        let chat = ChatViewModel(service: service, store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 attachmentReader: ChatAttachmentReader(extractor: InProcessFindExtractor()),
                                 imageUnderstanding: offering)
        chat.start()
        return chat
    }

    @Test @MainActor func aMissingEncoderIsOfferedOnceAndThenExplained() async throws {
        let folder = try FindTempFolder()
        let sign = try FindSpeedTests.textImage(folder.url.appending(path: "sign.png"), lines: ["STOP"])
        let notes = try folder.write("notes.txt", "text")
        let offering = FakeOffering()
        let chat = try Self.chat(options: [ModelOption(model: .gemma4_12b, availability: .ready)], offering: offering)
        defer { chat.stopObserving() }
        await waitUntil { chat.option(for: .gemma4_12b)?.availability == .ready }
        #expect(!chat.seesImages)
        #expect(chat.imageCaption == "Images are read as text on this Mac")
        chat.attach([notes])
        #expect(chat.modelNote == nil && chat.imageUnderstandingOffer == nil)
        chat.attach([sign])
        await chat.waitForAttachments()
        #expect(chat.imageUnderstandingOffer?.model == .gemma4_12b)
        #expect(chat.modelNote == nil, "the offer says it")
        chat.declineImageUnderstandingOffer()
        #expect(offering.hasOffered && offering.downloads.isEmpty)
        #expect(chat.modelNote?.contains("text") == true)
        #expect(chat.modelNote?.contains("Settings > Models") == true)
        let chip = try #require(chat.pendingAttachments.first { $0.kind == .image })
        #expect(chip.attachment?.text.contains("STOP") == true)
        chat.removeAttachment(chip.id)
        #expect(chat.modelNote == nil)
    }

    @Test @MainActor func noOfferWhenTheModelSeesOrNeverCan() async throws {
        let folder = try FindTempFolder()
        let sign = try FindSpeedTests.textImage(folder.url.appending(path: "sign.png"), lines: ["STOP"])

        let seeingOffering = FakeOffering()
        let seeing = try Self.chat(options: [ModelOption(model: .gemma4_12b, availability: .ready, seesImages: true)],
                                   offering: seeingOffering)
        await waitUntil { seeing.seesImages }
        #expect(seeing.imageCaption == "Gemma 4 12B can see images")
        seeing.attach([sign])
        #expect(seeing.imageUnderstandingOffer == nil)
        #expect(!seeingOffering.hasOffered)

        let miniOffering = FakeOffering()
        let mini = try Self.chat(options: [ModelOption(model: .gemma4_12b, availability: .ready),
                                            ModelOption(model: .minicpm5_15b, availability: .ready)],
                                  offering: miniOffering)
        await waitUntil { mini.option(for: .minicpm5_15b) != nil }
        mini.selectModel(.minicpm5_15b)
        mini.attach([sign])
        #expect(mini.imageUnderstandingOffer == nil)

        // Gemma not installed yet: nothing to add image understanding to.
        let missing = try Self.chat(options: [ModelOption(model: .gemma4_12b, availability: .notInstalled(reason: "x"))],
                                    offering: FakeOffering())
        await waitUntil { missing.modelOptions.count == 1 }
        missing.attach([sign])
        #expect(missing.imageUnderstandingOffer == nil)
        await seeing.waitForAttachments()
        await mini.waitForAttachments()
        await missing.waitForAttachments()
    }

    @Test @MainActor func aSeeingModelIsSentThePicturesInEveryTurn() async throws {
        let folder = try FindTempFolder()
        let sign = try FindSpeedTests.textImage(folder.url.appending(path: "sign.png"), lines: ["STOP"])
        let service = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, seesImages: true)],
            replies: [.init(content: "A stop sign."), .init(content: "Red.")])
        let chat = ChatViewModel(service: service,
                                 store: ConversationStore(container: try AppModelContainer.inMemory()),
                                 attachmentReader: ChatAttachmentReader(extractor: InProcessFindExtractor()))
        chat.start()
        await waitUntil { chat.seesImages }
        chat.draft = "What is this?"
        chat.attach([sign])
        await chat.waitForAttachments()
        chat.send()
        await chat.waitUntilIdle()
        chat.draft = "What colour is it?"
        chat.send()
        await chat.waitUntilIdle()

        let first = try #require(service.requests.first?.turns.last { $0.role == .user })
        #expect(first.images.count == 1)
        #expect(first.content?.contains("shown to you") == true)
        let second = try #require(service.requests.last?.turns)
        #expect(second.first { $0.role == .user }?.images.count == 1)
        #expect(second.last?.images.isEmpty == true)
    }

    // MARK: Downloads and the library

    @Test func theImageEncoderIsPinnedBesideGemma() throws {
        #expect(DownloadSource.imageUnderstanding.keys.sorted(by: { $0.modelID < $1.modelID }) == [.gemma4_12b])
        let product = try #require(DownloadSource.product[.gemma4_12b])
        let encoder = try #require(DownloadSource.imageUnderstanding[.gemma4_12b])
        #expect(encoder.model == product.model)
        #expect(encoder.repository == product.repository && encoder.revision == product.revision)
        #expect(encoder.url.absoluteString == "https://huggingface.co/\(encoder.repository)/resolve/\(encoder.revision)/\(encoder.fileName)")
        #expect(encoder.localFileName == ProductWeights.gemmaR4Vision.fileName)
        #expect(encoder.sha256 == ProductWeights.gemmaR4Vision.sha256)
        #expect(encoder.sizeBytes == ProductWeights.gemmaR4Vision.sizeBytes)
        #expect(EngineCatalogDiscovery.isProjectorFileName(encoder.localFileName))
        #expect(EngineCatalogDiscovery.productProjectorFiles[.gemma4_12b] == [encoder.localFileName])
    }

    @Test func anAddOnDownloadsUnderItsOwnNameAndCanBeRemoved() async throws {
        let body = fakeModelBytes(50_000)
        let server = try await LoopbackHTTPServer(routes: ["/p": .init(body: body)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let addOn = DownloadSource(model: .gemma4_12b, repository: "t/t", revision: "abc", fileName: "mmproj-F16.gguf",
                                   sizeBytes: UInt64(body.count), sha256: sha256Hex(body), licence: "Apache 2.0",
                                   url: server.url("/p"), localFileName: "fixture-mmproj-F16.gguf")
        let installed = InstalledLog()
        let downloads = manager([addOn], destination: destination, installed: installed)
        let url = try await downloads.download(DownloadApproval(confirming: addOn))
        #expect(url.lastPathComponent == "fixture-mmproj-F16.gguf")
        #expect(await downloads.state(of: .gemma4_12b) == .installed(url))

        try await downloads.remove(.gemma4_12b)
        #expect(!FileManager.default.fileExists(atPath: url.path))
        #expect(await downloads.state(of: .gemma4_12b) == .notStarted)
        // The engine is told twice: after the install and after the removal.
        #expect(installed.models == [.gemma4_12b, .gemma4_12b])
    }

    @Test @MainActor func theLibraryOffersAMissingEncoderAndReusesOneAlreadyHere() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        for paired in [true, false] {
            let images = DownloadManager(destination: destination, sources: DownloadSource.imageUnderstanding,
                                         allowedHosts: [])
            let engine = AppServices.fakeEngine(installed: AppModel.engineModels, seeing: paired ? [.gemma4_12b] : [])
            let library = ModelLibrary(engine: engine, downloads: DownloadManager(destination: destination, allowedHosts: []),
                                       imageDownloads: images, settings: AppSettings(store: InMemorySettingsStore()),
                                       memoryFit: MemoryFit(physicalMemory: 32 << 30), chipName: nil)
            await library.refresh()
            let entry = try #require(library.row(for: .gemma4_12b)?.imageUnderstanding)
            #expect(entry.state == (paired ? .installed : .downloadable))
            #expect(entry.sizeBytes == DownloadSource.gemmaImageUnderstanding.sizeBytes)
            #expect(library.imageUnderstandingSource(for: .gemma4_12b) == .gemmaImageUnderstanding)
            for model in AppModel.engineModels where model != .gemma4_12b {
                #expect(library.imageUnderstandingSource(for: model) == nil)
                #expect(library.row(for: model)?.imageUnderstanding == nil)
            }
            await engine.shutdown()
        }
        // The installer's verified encoder counts before Gemma is there.
        let bytes = fakeModelBytes(256)
        let pin = DownloadSource(model: .gemma4_12b, repository: "fixture", revision: "local",
                                 fileName: "fixture-mmproj.gguf", sizeBytes: UInt64(bytes.count),
                                 sha256: sha256Hex(bytes), licence: "Apache 2.0")
        let file = destination.appending(path: pin.localFileName)
        try bytes.write(to: file)
        #expect(DownloadManager.discoveryProblem(pin, at: file, in: destination) == nil)
        let engine = AppServices.fakeEngine(installed: [], seeing: [])
        let library = ModelLibrary(engine: engine, downloads: DownloadManager(destination: destination, allowedHosts: []),
                                   imageDownloads: DownloadManager(destination: destination, sources: [.gemma4_12b: pin], allowedHosts: []),
                                   settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: MemoryFit(physicalMemory: 16 << 30), chipName: nil)
        await library.refresh()
        #expect(library.row(for: .gemma4_12b)?.imageUnderstanding?.isInstalled == true)
        await engine.shutdown()
    }

    /// One approval brings both of Gemma's files, and Cancel drops both.
    @Test @MainActor func gemmasApprovalBringsItsEncoder() async throws {
        let main = fakeModelBytes(60_000), encoder = fakeModelBytes(20_000, seed: 2)
        let server = try await LoopbackHTTPServer(routes: ["/m": .init(body: main), "/e": .init(body: encoder)])
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        func pin(_ name: String, _ body: Data, _ path: String) -> DownloadSource {
            DownloadSource(model: .gemma4_12b, repository: "t/t", revision: "abc", fileName: name,
                           sizeBytes: UInt64(body.count), sha256: sha256Hex(body), licence: "Apache 2.0", url: server.url(path))
        }
        let model = pin("gemma.gguf", main, "/m"), vision = pin("mmproj.gguf", encoder, "/e")
        let engine = AppServices.fakeEngine(installed: [])
        let images = manager([vision], destination: destination)
        let library = ModelLibrary(engine: engine, downloads: manager([model], destination: destination),
                                   imageDownloads: images, settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: MemoryFit(physicalMemory: 16 << 30), chipName: nil)
        await library.refresh()
        library.startDownload(DownloadApproval(confirming: try #require(library.downloadSource(for: .gemma4_12b))))
        let files = [model, vision].map { destination.appending(path: $0.localFileName) }
        await waitUntil { files.allSatisfy { FileManager.default.fileExists(atPath: $0.path) } }
        #expect(try Data(contentsOf: files[0]) == main)
        #expect(try Data(contentsOf: files[1]) == encoder)
        await engine.shutdown()
    }

    /// An engine whose catalog pairs Gemma with `projector`.
    static func engine(pairing projector: URL) -> EngineService {
        let base = AppServices.fakeCatalog([.gemma4_12b]).models[0]
        let catalog = EngineCatalog(models: [base.pairing(EngineVisionProjector(location: projector, sizeBytes: 5))])
        return EngineService(discover: { catalog }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [FakeEngineBackend(engine: .llamaCpp)], observer: observer)
        }, physicalMemory: 32 << 30)
    }

    @Test @MainActor func theEncoderInTheModelsFolderCanBeRemoved() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        // The repository's own name, not the name the app downloads to.
        let paired = destination.appending(path: "mmproj-F16.gguf")
        try Data([1, 2, 3, 4, 5]).write(to: paired)
        let engine = Self.engine(pairing: paired)
        #expect(await engine.models().first { $0.model == .gemma4_12b }?.imageUnderstandingLocation == paired)
        let images = DownloadManager(destination: destination, sources: DownloadSource.imageUnderstanding,
                                     allowedHosts: [])
        let library = ModelLibrary(engine: engine, downloads: DownloadManager(destination: destination, allowedHosts: []),
                                   imageDownloads: images, settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: MemoryFit(physicalMemory: 32 << 30), chipName: nil)
        await library.refresh()
        let addOn = try #require(library.row(for: .gemma4_12b)?.imageUnderstanding)
        #expect(addOn.isInstalled && addOn.isRemovable)
        #expect(addOn.location == paired)
        library.removeImageUnderstanding(.gemma4_12b)
        await waitUntil { !FileManager.default.fileExists(atPath: paired.path) }
        #expect(!FileManager.default.fileExists(atPath: paired.path))
        await engine.shutdown()
    }

    @Test @MainActor func aProjectorOutsideTheModelsFolderIsNeverDeleted() async throws {
        let destination = temporaryDirectory(), elsewhere = temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: destination)
            try? FileManager.default.removeItem(at: elsewhere)
        }
        let external = elsewhere.appending(path: "mmproj-F16.gguf")
        try Data([1, 2, 3]).write(to: external)
        let engine = Self.engine(pairing: external)
        let images = DownloadManager(destination: destination, sources: DownloadSource.imageUnderstanding,
                                     allowedHosts: [])
        let library = ModelLibrary(engine: engine, downloads: DownloadManager(destination: destination, allowedHosts: []),
                                   imageDownloads: images, settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: MemoryFit(physicalMemory: 32 << 30), chipName: nil)
        await library.refresh()
        let addOn = try #require(library.row(for: .gemma4_12b)?.imageUnderstanding)
        #expect(addOn.isInstalled && !addOn.isRemovable)
        library.removeImageUnderstanding(.gemma4_12b)
        await #expect(throws: DownloadError.self) { try await images.remove(.gemma4_12b, file: external) }
        try await Task.sleep(for: .milliseconds(50))
        #expect(FileManager.default.fileExists(atPath: external.path))
        await engine.shutdown()
    }

    @Test @MainActor func theOfferNamesTheEncodersSizeForGemmaOnly() async throws {
        let settings = AppSettings(store: InMemorySettingsStore())
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let downloads = DownloadManager(destination: directory, sources: DownloadSource.imageUnderstanding,
                                        allowedHosts: [])
        let offering = ImageUnderstandingDownloads(settings: settings, downloads: downloads,
                                                   memoryFit: MemoryFit(physicalMemory: 16 << 30))
        #expect(!offering.hasOffered)
        offering.hasOffered = true
        #expect(settings.hasOfferedImageUnderstanding)
        for model in AppModel.engineModels {
            #expect(offering.downloadBytes(for: model)
                == (model == .gemma4_12b ? DownloadSource.gemmaImageUnderstanding.sizeBytes : nil))
        }
    }
}
