import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// Polls `condition` for up to twenty seconds: the UI suite shares the main
/// actor with snapshot renders that can hold it for seconds at a time.
func eventually(_ condition: () -> Bool) async -> Bool {
    let deadline = ContinuousClock.now + .seconds(20)
    while !condition(), ContinuousClock.now < deadline {
        try? await Task.sleep(for: .milliseconds(5))
    }
    return condition()
}

@Suite struct AdaptersTests {
    static func library(_ services: AppServices, memory: UInt64 = 32 << 30) -> ModelLibrary {
        // Wired as `ScreenModels.live` wires it.
        ModelLibrary(engine: services.engine, downloads: services.downloads, installs: services.installs,
                     settings: services.settings,
                     memoryFit: MemoryFit(physicalMemory: memory), chipName: "Apple M1 Max")
    }

    @Test func libraryEntriesCarryValuesOnly() async throws {
        let services = AppServices.preview(installed: [.quick, .maple])
        let library = Self.library(services)
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: services.settings,
                                          downloads: services.downloads, freeDisk: { 500_000_000_000 })
        let quick = try #require(model.entries.first { $0.id == AppModel.quick.modelID })
        #expect(quick.title == "Quick · Qwen3.5 4B")
        #expect(quick.state == .ready)
        #expect(quick.isRecommended)
        #expect(quick.engineName == "llama.cpp")
        #expect(quick.fit == .fits)
        let deep = try #require(model.entries.first { $0.id == AppModel.deep.modelID })
        #expect(deep.state == .notInstalled)
        #expect(deep.fit == .offerWithApproval)
        #expect(deep.sizeBytes == Int64(DownloadSource.deep.sizeBytes))
        #expect(deep.licence == "Apache 2.0")
        let maple = try #require(model.entries.first { $0.id == AppModel.maple.modelID })
        #expect(maple.title == "Maple")
        #expect(maple.isRecommended == false)
        #expect(model.machine.chipName == "Apple M1 Max")
        #expect(model.machine.canOfferDeep)
        #expect(model.machine.freeDiskBytes == 500_000_000_000)
    }

    @Test func loadedStateComesFromTheEngine() async throws {
        let services = AppServices.preview(installed: [.quick])
        let library = Self.library(services)
        try await services.engine.load(.quick)
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: services.settings, downloads: nil)
        #expect(model.entries.first { $0.id == AppModel.quick.modelID }?.state == .loaded)
    }

    /// A row the app can neither download nor install (an install the engine
    /// found but skipped, with its reason) is not offered, so Settings shows
    /// no Download button for it; the chat picker keeps the engine's reason.
    @Test func aRowThatCannotBeFetchedIsNotOffered() {
        let row = ModelLibraryRow(model: .minicpm5, state: .notInstalled(reason: "not runnable (minicpm5): arch mismatch"),
                                  sizeBytes: 0, isDefault: false, fit: .fits)
        let entry = LiveModelLibraryModel.entry(row)
        #expect(entry.fit == .tooLarge("not runnable (minicpm5): arch mismatch"))
        #expect(!entry.isOffered(on: MachineSummary(chipName: "", physicalMemoryBytes: 32 << 30, freeDiskBytes: nil)))
        // A model the app can fetch stays offered.
        let maple = ModelLibraryRow(model: .maple, state: .downloadable, sizeBytes: 6, isDefault: false, fit: .fits)
        #expect(LiveModelLibraryModel.entry(maple).fit == .fits)
    }

    @Test func loadFailureShowsAsFailedUntilLoaded() {
        var row = ModelLibraryRow(model: .quick, state: .installed, sizeBytes: 1, isDefault: true, fit: .fits,
                                  availability: .ready)
        row.loadFailure = "The model could not be loaded: out of memory"
        #expect(LiveModelLibraryModel.state(row) == .loadFailed("The model could not be loaded: out of memory"))
        row.availability = .loading
        #expect(LiveModelLibraryModel.state(row) == .loading)
    }

    @Test func deepIsTooLargeOnSixteenGigabytes() async throws {
        let services = AppServices.preview(installed: [.quick])
        let library = Self.library(services, memory: 16 << 30)
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: services.settings, downloads: nil)
        guard case .tooLarge? = model.entries.first(where: { $0.id == AppModel.deep.modelID })?.fit else {
            Issue.record("Deep must not be offered on 16 GB"); return
        }
        // Without an offer there is nothing to download.
        model.download(AppModel.deep.modelID)
        #expect(model.entries.first { $0.id == AppModel.deep.modelID }?.state == .notInstalled)
    }

    @Test func defaultModelAndIdleUnloadWriteSettings() async {
        let services = AppServices.preview()
        let model = LiveModelLibraryModel(library: Self.library(services), settings: services.settings, downloads: nil)
        model.defaultModelID = AppModel.deep.modelID
        #expect(services.settings.defaultModel == .deep)
        model.defaultModelID = "not-a-model"
        #expect(services.settings.defaultModel == .deep)
        model.idleUnloadMinutes = 30
        #expect(services.settings.idleUnloadMinutes == 30)
    }

    @Test func approvedDownloadGoesThroughTheManagerAndItsHostCheck() async throws {
        // The preview's download manager allows no host, so this proves the
        // approval path reaches DownloadManager without touching the network.
        let services = AppServices.preview(installed: [.quick])
        let library = Self.library(services)
        let follow = Task { await library.run() }
        defer { follow.cancel() }
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: services.settings,
                                          downloads: services.downloads)
        model.download(AppModel.deep.modelID)
        let failed = await eventually {
            if case .downloadFailed? = model.entries.first(where: { $0.id == AppModel.deep.modelID })?.state { true } else { false }
        }
        #expect(failed)
    }

    /// A row with a "Download…" button (an offered, not-installed entry) must
    /// start something when the person approves it. The four native models
    /// have no `DownloadSource`, so this holds for them only once the app can
    /// install them, or once their rows stop offering a download.
    @Test(arguments: [AppModel.minicpm5, .minicpm5_1b, .maple, .inkling2Mini])
    func approvingAnOfferedDownloadStartsIt(_ native: AppModel) async throws {
        let services = AppServices.preview(installed: [.quick])
        let library = Self.library(services)
        let follow = Task { await library.run() }
        defer { follow.cancel() }
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: services.settings,
                                          downloads: services.downloads, freeDisk: { 500_000_000_000 })
        let entry = try #require(model.entries.first { $0.id == native.modelID })
        // On this 32 GB Mac every native row is offered and shows "Download…".
        try #require(entry.state == .notInstalled && entry.isOffered(on: model.machine))
        // Its dialog's "Download" calls this.
        try #require(ModelLibraryView.approveDownload(entry, in: model))
        let started = await eventually {
            model.entries.first { $0.id == native.modelID }?.state != .notInstalled
        }
        #expect(started, "\(native.modelID): Download… was approved but nothing started")
    }

    /// The adapter carries the native-install and resumable flags to the view.
    @Test func entriesCarryTheNativeInstallFlags() {
        var row = ModelLibraryRow(model: .maple, state: .failed(message: "x"), sizeBytes: 6, isDefault: false, fit: .fits)
        row.isNativeInstall = true
        row.hasSavedInstall = true
        let entry = LiveModelLibraryModel.entry(row)
        #expect(entry.installsNatively && entry.hasSavedInstall)
        let deep = LiveModelLibraryModel.entry(ModelLibraryRow(model: .deep, state: .downloadable, sizeBytes: 12,
                                                               isDefault: false, fit: .fits))
        #expect(!deep.installsNatively && !deep.hasSavedInstall)
    }

    /// A native install reads more (or less) than it keeps; its dialog says both.
    @Test func aNativeInstallsDialogNamesWhatItDownloadsAndWhatItKeeps() async throws {
        let services = AppServices.preview(installed: [.quick])
        let library = Self.library(services)
        await library.refresh()
        let model = LiveModelLibraryModel(library: library, settings: services.settings,
                                          downloads: services.downloads, freeDisk: { 500_000_000_000 })
        let minicpm = try #require(model.entries.first { $0.id == AppModel.minicpm5.modelID })
        let source = try #require(NativeInstallSource.product[.minicpm5])
        #expect(minicpm.downloadBytes == Int64(source.downloadBytes))
        #expect(minicpm.sizeBytes == Int64(source.installedBytes))
        let message = ModelLibraryView.approvalMessage(for: minicpm)
        #expect(message.contains(ModelFormat.bytes(Int64(source.downloadBytes))))
        #expect(message.contains(ModelFormat.bytes(Int64(source.installedBytes))))
        #expect(message.contains("Hugging Face"))
        let deep = try #require(model.entries.first { $0.id == AppModel.deep.modelID })
        #expect(deep.downloadBytes == nil)
        #expect(ModelLibraryView.approvalMessage(for: deep).hasPrefix("Deep downloads ("))
    }

    @Test func memoryListAddsEditsDeletes() async throws {
        let services = AppServices.preview()
        let memory = LiveMemoryListModel(store: MemoryStore(context: services.modelContainer.mainContext))
        #expect(memory.memories.isEmpty)
        memory.add("Prefers aisle seats")
        let entry = try #require(memory.memories.first)
        #expect(entry.text == "Prefers aisle seats")
        #expect(entry.source.hasPrefix("Added by you"))
        memory.setEnabled(entry.id, false)
        #expect(memory.memories.first?.isEnabled == false)
        #expect(try MemoryStore(container: services.modelContainer).enabledFacts().isEmpty)
        memory.update(entry.id, text: "Prefers window seats")
        #expect(memory.memories.first?.isEnabled == false)
        memory.setEnabled(entry.id, true)
        #expect(try MemoryStore(container: services.modelContainer).enabledFacts() == ["Prefers window seats"])
        #expect(memory.memories.map(\.text) == ["Prefers window seats"])
        memory.delete(entry.id)
        #expect(memory.memories.isEmpty)
        #expect(memory.lastError == nil)
    }

    @Test func memoryListFollowsSavesMadeElsewhere() async throws {
        let services = AppServices.preview()
        let context = services.modelContainer.mainContext
        let memory = LiveMemoryListModel(store: MemoryStore(context: context))
        let chat = Conversation(title: "Lisbon")
        context.insert(chat)
        try context.save()
        _ = try MemoryStore(context: context).learn("Partner: Lena", from: .chat(id: chat.id))
        #expect(await eventually { memory.memories.map(\.text) == ["Partner: Lena"] })
    }

    @Test func settingsForwardAndConnectionsMapBrokerStates() async throws {
        let broker = FakePermissionBroker(states: [.calendar: .granted],
                                          answers: [.fullDiskAccess: .needsSystemSettings])
        let services = AppServices.preview(permissions: broker)
        let connections = BrokerConnections(broker: broker)
        await connections.refresh()
        let settings = LiveAppSettingsModel(settings: services.settings, connections: connections)

        #expect(settings.webSearchEnabled == false)
        settings.webSearchEnabled = true
        settings.offlineMode = true
        settings.useAppleModel = false
        #expect(services.settings.webSearchEnabled && services.settings.offlineMode)
        #expect(services.settings.useAppleModel == false)

        #expect(settings.connectionState(.appleCalendar) == .connected)
        #expect(settings.connectionState(.appleMail) == .notConnected)
        settings.connect(.appleMail)
        #expect(await eventually { settings.connectionState(.appleMail) == .needsSystemSettings })

        settings.remindersSyncEnabled = true
        #expect(services.settings.remindersSyncEnabled)
        #expect(await eventually { broker.calls.contains(.request(.reminders)) })
    }

    @Test func connectionsAreReReadWhenTheAppBecomesActive() async {
        let broker = FakePermissionBroker()
        let services = AppServices.preview(permissions: broker)
        let connections = BrokerConnections(broker: broker)
        let activation = Notification.Name("test-activation-\(UUID().uuidString)")
        let settings = LiveAppSettingsModel(settings: services.settings, connections: connections,
                                            refreshOn: activation)
        #expect(await eventually { settings.connectionState(.appleMail) == .notConnected })
        // Full Disk Access granted in System Settings while the app was away.
        broker.setState(.granted, for: .fullDiskAccess)
        NotificationCenter.default.post(name: activation, object: nil)
        #expect(await eventually { settings.connectionState(.appleMail) == .connected })
        #expect(!broker.calls.contains { if case .request = $0 { true } else { false } })
    }

    /// Settings > Connections > Mail after Full Disk Access was turned on but
    /// before a relaunch: the row offers Quit and Reopen.
    @Test func mailRowOffersARelaunchAfterSettingsWereOpened() async {
        let source = InMemoryMailSource(status: .needsFullDiskAccess)
        let broker = FakePermissionBroker(answers: [.fullDiskAccess: .needsSystemSettings])
        let connections = AppleConnections(calendar: InMemoryCalendarService(), mail: source, broker: broker)
        let services = AppServices.preview(permissions: broker)
        let activation = Notification.Name("test-activation-\(UUID().uuidString)")
        let resign = Notification.Name("test-resign-\(UUID().uuidString)")
        let settings = LiveAppSettingsModel(settings: services.settings, connections: connections,
                                            refreshOn: activation, leaveOn: resign)
        #expect(await eventually { settings.connectionState(.appleMail) == .needsSystemSettings })
        settings.connect(.appleMail)
        #expect(await eventually { broker.calls.contains(.request(.fullDiskAccess)) })
        NotificationCenter.default.post(name: resign, object: nil)
        #expect(await eventually { settings.connectionState(.appleMail) == .needsRelaunch })
        await source.setStatus(.available(version: "V10"))
        NotificationCenter.default.post(name: activation, object: nil)
        #expect(await eventually { settings.connectionState(.appleMail) == .connected })
    }

    /// The reopen helper waits for the quitting process instead of a fixed
    /// delay, and gives up rather than start a second copy.
    @Test func relaunchWaitsForThisProcessToExit() {
        let script = AppRelaunch.reopenScript
        #expect(script.contains(#"kill -0 "$1""#))
        #expect(script.contains(#"open -n "$0""#))
        #expect(!script.contains("sleep 1;"))
    }

    @Test func nothingIsRequestedUntilAsked() async {
        let broker = FakePermissionBroker()
        let connections = BrokerConnections(broker: broker)
        await connections.refresh()
        #expect(!broker.calls.contains { if case .request = $0 { true } else { false } })
        #expect(connections.connectionState(.appleCalendar) == .notConnected)
    }

    @Test func appleConnectionStatesMapForSettings() async {
        #expect(AppleConnections.connectionState(.connected) == .connected)
        #expect(AppleConnections.connectionState(.notConnected) == .notConnected)
        #expect(AppleConnections.connectionState(.needsSystemSettings) == .needsSystemSettings)
        #expect(AppleConnections.connectionState(.unsupported(detail: "V11 layout, no Envelope Index"), kind: .appleMail)
                == .unsupported(detail: "This version of Apple Mail stores mail in a way Mference cannot read yet."))
        // The preview's Apple services read nothing and ask nothing.
        let services = AppServices.preview()
        let connections = try? #require(services.apple?.connections)
        await connections?.refresh()
        #expect(connections?.connectionState(.appleCalendar) == .notConnected)
    }

    @Test func environmentHelperInjectsEverything() {
        let services = AppServices.preview()
        let screens = ScreenModels.live(services: services)
        // Builds the modifier chain; the screens read these from the environment.
        _ = Text("root").mferenceEnvironment(services: services, screens: screens)
        #expect(services.apple != nil)
    }

    @Test func liveScreenModelsFillEverySlot() {
        let services = AppServices.preview()
        let screens = ScreenModels.live(services: services)
        #expect(screens.library != nil)
        #expect(screens.memory != nil)
        #expect(screens.settings != nil)
        #expect(screens.updates === services.updates, "Settings, first run and the menu share the one service")
    }
}
