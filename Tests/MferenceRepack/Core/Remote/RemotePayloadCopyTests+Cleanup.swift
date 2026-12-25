import Foundation
import Testing

@testable import MferenceRepackCore

extension RemotePayloadCopyTests {
  @Test func discardRemovesOnlyOwnedResumeFiles() throws {
    let root = tmpDirForRemote("discard")
    let output = (root as NSString).appendingPathComponent("model.gturbo")
    let paths = try RemoteInstallPaths(outputDirectory: output)
    let unrelated = (root as NSString).appendingPathComponent("keep.txt")
    defer { cleanUpRemote([root]) }

    try Posix.mkdirP(paths.partialDirectory)
    try Data("{}".utf8).write(to: URL(fileURLWithPath: paths.checkpointFile))
    try Data("keep".utf8).write(to: URL(fileURLWithPath: unrelated))

    try RemoteStreamingRepacker.discardPartial(outputDirectory: output)

    #expect(!FileManager.default.fileExists(atPath: paths.partialDirectory))
    #expect(!FileManager.default.fileExists(atPath: paths.checkpointFile))
    #expect(FileManager.default.fileExists(atPath: unrelated))
  }

  /// A hard kill after the staging folder is created and before the first
  /// checkpoint leaves the folder alone. Nothing in it can be resumed, so a
  /// fresh run starts clean; `--resume` still refuses it.
  @Test func freshRunReplacesAStagingFolderWithoutACheckpoint() async throws {
    let snapshotDir = tmpDirForRemote("snap-orphan")
    let output = tmpPathForRemote("remote-orphan")
    let paths = try RemoteInstallPaths(outputDirectory: output)
    defer { cleanUpRemote([snapshotDir, output, paths.partialDirectory, paths.lockFile]) }
    let snapshot = try SyntheticSnapshot.buildQwen(at: snapshotDir, seed: 0x0311)
    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)

    try Posix.mkdirP(paths.metadataDirectory)
    let stale = (paths.partialDirectory as NSString).appendingPathComponent("stale.bin")
    try Data("stale".utf8).write(to: URL(fileURLWithPath: stale))

    let strict = RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession(), resume: true))
    await #expect(throws: RepackError.self) { _ = try await strict.run() }
    #expect(FileManager.default.fileExists(atPath: stale))

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession())
    ).run()

    #expect(result.reusedBytes == 0)
    #expect(result.downloadedThisRunBytes == result.remoteBytesToDownload)
    let installed = (output as NSString).appendingPathComponent("manifest.json")
    #expect(FileManager.default.fileExists(atPath: installed))
    let carried = (output as NSString).appendingPathComponent("stale.bin")
    #expect(!FileManager.default.fileExists(atPath: carried))
    #expect(!FileManager.default.fileExists(atPath: paths.partialDirectory))
  }

  /// A checkpoint without its staging folder is not that case: a fresh run
  /// still stops and leaves the file for the user to discard.
  @Test func freshRunStillRefusesACheckpointWithoutItsStagingFolder() async throws {
    let output = tmpPathForRemote("remote-checkpoint-only")
    let paths = try RemoteInstallPaths(outputDirectory: output)
    defer { cleanUpRemote([paths.checkpointFile, paths.lockFile]) }
    try Data("{}".utf8).write(to: URL(fileURLWithPath: paths.checkpointFile))

    let run = RemoteStreamingRepacker(
      options: remoteOptions(outputDir: output, session: fakeHFSession()))
    await #expect(throws: RepackError.self) { _ = try await run.run() }
    #expect(FileManager.default.fileExists(atPath: paths.checkpointFile))
  }
}
