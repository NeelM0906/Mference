import Foundation
import Mference
import Testing
@testable import MferenceEngine

@Suite("Shipping model selection")
struct EverydayCatalogTests {
    private let gemma = "gemma4-12b-mference-v2-r4-Q4_K_M.gguf"
    private let mini = "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
    private let swift = "Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"
    private let table = "Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf"
    private let gemmaID = "gemma4-12b-mference-v2-r4-q4_k_m"
    private let swiftID = "swift-qwen4-35b-a3b-iq2_s"
    private let miniID = "minicpm5-15b-a2.5b-q4_k_m"

    private func catalog(memory: Int = 32, bad: String = "", wrongHeader: Bool = false,
                         missing: String = "") -> EngineCatalog {
        let d = EngineCatalogDiscoveryTests.gguf
        var disk = EngineCatalogDiscoveryTests.standardDisk
        let sizes = [gemma: UInt64(7_381_377_792), mini: 9_775_936_800,
                     swift: 14_020_075_488, table: 11_520_258_240]
        let architecture = [gemma: wrongHeader ? "qwen35" : "gemma4",
                            mini: "minicpm5_moe", swift: "qwen4exp"]
        let originals = disk.ggufFiles
        disk.ggufFiles = { _ in
            var files = originals(d).filter { $0.lastPathComponent != mini }
            files += [gemma, mini, swift, table].filter { $0 != missing }.map { d.appending(path: $0) }
            return files
        }
        disk.readGGUF = { url in
            EngineGGUFMetadata(architecture: architecture[url.lastPathComponent] ?? "qwen35",
                               name: nil, contextLength: 262_144,
                               tensorCount: 667, nextNTensorCount: url.lastPathComponent == swift ? 3 : 0)
        }
        disk.size = { url in url.lastPathComponent == bad ? 81 : sizes[url.lastPathComponent] ?? 42 }
        return EngineCatalogDiscovery.discover(roots: [EngineCatalogDiscoveryTests.library],
            ggufDirectories: [d], fileSystem: disk, physicalMemory: UInt64(memory) << 30)
    }

    @Test func exactlyThreePinnedIdentitiesDespiteLegacyInstalls() {
        let c = catalog()
        #expect(Set(c.models.map(\.id)) == Set([gemmaID, miniID, swiftID]))
        #expect(c.descriptor(for: swiftID)?.sizeBytes == 25_540_333_728)
        #expect(c.descriptor(for: gemmaID)?.location.lastPathComponent == gemma)
        #expect(c.descriptor(for: "qwen4-35b-a3b") == nil)
    }

    @Test func wrongSizeOrArchitectureAndMissingShardAreNotReady() {
        for file in [gemma, mini, swift, table] {
            let c = catalog(bad: file)
            #expect(c.models.count == 2)
            #expect(c.models.allSatisfy { $0.location.lastPathComponent != file })
        }
        #expect(catalog(wrongHeader: true).descriptor(for: gemmaID) == nil)
        #expect(catalog(missing: table).descriptor(for: swiftID) == nil)
    }

    @Test func eightGiBDoesNotPretendFullFilesFit() {
        let small = catalog(memory: 8)
        #expect(small.models.isEmpty)
        #expect(small.unavailableReason(for: gemmaID)?.contains("16 GB") == true)
        #expect(Set(catalog(memory: 16).models.map(\.id)) == Set([gemmaID, miniID]))
    }
}
