import MferenceAppCore
import MferenceDesign
import SwiftUI

/// First run shows whether Gemma is on this Mac (the offline installer copies
/// it) and offers its download when it is not. A transfer starts only from the
/// approval dialog. It never asks for access to user data.
public struct OnboardingView: View {
    private let library: any ModelLibraryModel
    private let updates: (any UpdateServicing)?
    private let downloadsAllowed: Bool
    private let onModels: (() -> Void)?
    private let onFinish: () -> Void
    @State private var showUpdatePrivacy = false
    @State private var pendingDownload: ModelEntry?

    public init(library: any ModelLibraryModel, updates: (any UpdateServicing)? = nil,
                downloadsAllowed: Bool = true, onModels: (() -> Void)? = nil, onFinish: @escaping () -> Void) {
        self.library = library
        self.updates = updates
        self.downloadsAllowed = downloadsAllowed
        self.onModels = onModels
        self.onFinish = onFinish
    }

    var status: FirstRunStatus {
        FirstRunStatus.current(entries: library.entries, preferred: library.defaultModelID, machine: library.machine)
    }

    var finishTitle: String { status.finishTitle }

    func finish() {
        if let ready = status.readyID, library.defaultModelID != ready {
            library.defaultModelID = ready
        }
        onFinish()
    }

    func retryLoad() {
        if let id = status.retryID { library.retryLoad(id) }
    }

    /// The row the download button asks about; nil when there is nothing to
    /// download or it may not start now.
    var downloadEntry: ModelEntry? {
        guard downloadsAllowed, let id = status.downloadID else { return nil }
        return library.entries.first { $0.id == id }
    }

    var downloadButtonTitle: String {
        "Download \(status.downloadName ?? "Gemma")…"
    }

    var downloadHelp: String {
        downloadsAllowed ? "Download \(status.downloadName ?? "Gemma"), after you approve" : "Offline mode is on."
    }

    static func downloadConfirmationTitle(for entry: ModelEntry) -> String {
        "Download \(entry.title)?"
    }

    func openModels() {
        guard status.canReviewModels, let onModels else { return }
        onFinish()
        onModels()
    }

    static func asksAboutUpdates(_ updates: any UpdateServicing) -> Bool {
        if case .unavailable = updates.status { return false }
        return true
    }

    public var body: some View {
        let status = self.status
        GeometryReader { geometry in
            VStack(spacing: 0) {
                MFScroll {
                    VStack(alignment: .leading, spacing: MFSpacing.xl) {
                        WelcomeLandscape(height: min(geometry.size.height * 0.49, geometry.size.width * 0.36))
                        VStack(alignment: .leading, spacing: MFSpacing.roomy) {
                            statusLine(status)
                            Divider()
                            privacy
                        }
                        .padding(.horizontal, WelcomeLandscape.inset)
                        .padding(.bottom, MFSpacing.xl)
                    }
                }
                footer(status)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(MFColor.surface)
        .confirmationDialog(
            pendingDownload.map(Self.downloadConfirmationTitle(for:)) ?? "",
            isPresented: Binding(get: { pendingDownload != nil }, set: { if !$0 { pendingDownload = nil } }),
            presenting: pendingDownload
        ) { entry in
            Button("Download") { ModelLibraryView.approveDownload(entry, in: library) }
            Button("Not now", role: .cancel) {}
        } message: { entry in
            Text(ModelLibraryView.approvalMessage(for: entry))
        }
    }

    private func statusLine(_ status: FirstRunStatus) -> some View {
        HStack(alignment: .top, spacing: MFSpacing.l) {
            Image(systemName: status.symbol)
                .font(MFFont.title)
                .foregroundStyle(status.readyID == nil ? MFColor.accent : MFColor.success)
                .frame(width: 42, height: 42)
                .background(MFColor.accentFillFaint, in: Circle())
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: MFSpacing.snug) {
                Text(status.title)
                    .font(MFFont.sectionTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Text(status.detail)
                    .font(MFFont.body)
                    .foregroundStyle(MFColor.secondary)
                    .lineSpacing(MFLineSpacing.tight)
                    .fixedSize(horizontal: false, vertical: true)
                if let progress = status.progress {
                    MFProgressBar(progress.fraction, label: status.title)
                    Text(ModelFormat.transfer(progress))
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if status.downloadID != nil {
                Button(downloadButtonTitle) { pendingDownload = downloadEntry }
                    .buttonStyle(MFButtonStyle(.primary, size: .medium))
                    .disabled(downloadEntry == nil)
                    .help(downloadHelp)
                    .accessibilityIdentifier("onboarding.download")
            }
            if status.retryID != nil {
                Button("Try loading again", action: retryLoad)
                    .buttonStyle(MFButtonStyle(.secondary, size: .medium))
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("onboarding.model")
    }

    private var privacy: some View {
        HStack(alignment: .top, spacing: MFSpacing.l) {
            Image(systemName: "lock")
                .frame(width: 42)
                .accessibilityHidden(true)
            Text("Your chats run on this Mac. Web searches, browsing and connected tools can send information online. You choose which folders to use and when to connect Mail or Calendar. Connected accounts can still sync.")
                .fixedSize(horizontal: false, vertical: true)
                .lineSpacing(MFLineSpacing.tight)
        }
        .font(MFFont.callout)
        .foregroundStyle(MFColor.secondary)
    }

    private func footer(_ status: FirstRunStatus) -> some View {
        HStack(spacing: MFSpacing.s) {
            if let updates, Self.asksAboutUpdates(updates) {
                Toggle("Check for updates automatically", isOn: Binding(
                    get: { updates.automaticallyChecks },
                    set: { updates.answerAutomaticChecks($0) }))
                    .toggleStyle(.checkbox)
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
                Button {
                    showUpdatePrivacy.toggle()
                } label: {
                    Image(systemName: "info.circle")
                }
                .buttonStyle(.plain)
                .foregroundStyle(MFColor.secondary)
                .accessibilityLabel("What an update check sends")
                .help("What an update check sends")
                .popover(isPresented: $showUpdatePrivacy) {
                    Text(UpdatePrivacy.note)
                        .font(MFFont.body)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(width: 304)
                        .padding(MFSpacing.l)
                }
            }
            Spacer(minLength: MFSpacing.l)
            if status.canReviewModels, onModels != nil {
                Button("Open Models", action: openModels)
                    .buttonStyle(MFButtonStyle(.secondary, size: .large))
            }
            Button(status.finishTitle, action: finish)
                .buttonStyle(MFButtonStyle(.primary, size: .large))
                .keyboardShortcut(.defaultAction)
                .accessibilityIdentifier("onboarding.finish")
        }
        .padding(.horizontal, WelcomeLandscape.inset)
        .padding(.vertical, MFSpacing.roomy)
    }
}

struct FirstRunStatus {
    let title: String
    let detail: String
    let symbol: String
    var readyID: String?
    var retryID: String?
    /// The missing model the person can download from here.
    var downloadID: String?
    /// Short name for the download button and help text ("Gemma", "Pico").
    var downloadName: String?
    var progress: TransferProgress?
    var canReviewModels = false
    var finishTitle: String { readyID == nil ? "Open Mference" : "Start chatting" }

    static func current(entries: [ModelEntry], preferred: String, machine: MachineSummary) -> Self {
        let memory = MemoryFit(physicalMemory: machine.physicalMemoryBytes)
        guard let primary = AppModel.engineModels.first(where: { memory.isOffered($0) }) else {
            return Self(title: "Chat is limited on this Mac",
                        detail: "This Mac has \(ModelFormat.memory(machine.physicalMemoryBytes)) of memory. Mference needs at least 8 GB to leave room for macOS and your other apps. You can still open Mference.",
                        symbol: "memorychip")
        }
        let primaryName = primary == .gemma4_12b ? "Gemma 4 12B" : primary.name
        let primaryShort = primary == .gemma4_12b ? "Gemma" : primary.name
        // ModelLibrary always returns one row per product after discovery,
        // even on an empty Mac. The initial empty array is still loading.
        if entries.isEmpty {
            return Self(title: "Checking for \(primaryName)",
                        detail: "You can open Mference while it checks the model files on this Mac.",
                        symbol: "hourglass")
        }

        // Keep a compatible model the person already selected. Historical
        // answers can still name a retired model, so check the product list.
        let offered = entries.filter { row in
            guard let model = AppModel(modelID: row.id), model.isCurrent else { return false }
            return memory.isOffered(model) && row.isOffered(on: machine)
        }
        if let selected = offered.first(where: { $0.id == preferred }), isReady(selected) {
            return ready(selected)
        }
        guard let entry = entries.first(where: { $0.id == primary.modelID }) else {
            return missing(primaryName)
        }
        if entry.unusableReason != nil { return repair(primaryShort) }
        if entry.state.isInstalled && !entry.isOffered(on: machine) {
            return Self(title: "Chat is limited on this Mac",
                        detail: "\(primaryShort) needs more memory than is available. You can check compatible models in Settings › Models.",
                        symbol: "memorychip", canReviewModels: true)
        }
        switch entry.state {
        case .ready, .loaded:
            return ready(entry)
        case .loading:
            return Self(title: "\(primaryShort) is starting", detail: "You can open Mference while \(primaryShort) loads.",
                        symbol: "hourglass")
        case .loadFailed:
            return Self(title: "\(primaryShort) couldn’t start",
                        detail: "Check that the drive with \(primaryShort)’s files is connected. Free up memory if needed and try again.",
                        symbol: "exclamationmark.circle", retryID: entry.id)
        case .downloading(let progress):
            return Self(title: "Downloading \(primaryShort)", detail: "You can open Mference while the download finishes.",
                        symbol: "clock", progress: progress)
        case .paused(let progress):
            return Self(title: "\(primaryShort)’s download is paused", detail: "Resume it in Settings › Models.",
                        symbol: "pause.circle", progress: progress, canReviewModels: true)
        case .downloadFailed:
            return repair(primaryShort)
        case .notInstalled:
            // A source build may only have the public weights. Match the
            // new-chat order and wait for Start chatting to save the choice.
            for model in AppModel.engineModels where model != primary {
                if let installed = offered.first(where: { $0.id == model.modelID && isReady($0) }) {
                    return ready(installed)
                }
            }
            if let needed = entry.displayedFileBytes, !machine.hasRoom(for: needed) {
                return Self(title: "Make space for \(primaryShort)",
                            detail: "Free up space for \(ModelFormat.bytes(needed)) of model files, then download \(primaryShort) in Settings › Models.",
                            symbol: "internaldrive", canReviewModels: true)
            }
            let size = entry.displayedFileBytes.map { " (\(ModelFormat.bytes($0)))" } ?? ""
            let canDownload = entry.isOffered(on: machine)
            return Self(title: "\(primaryName) isn’t on this Mac yet",
                        detail: "Mference needs this model to answer. It downloads once\(size) and then runs on this Mac.",
                        symbol: "arrow.down.circle",
                        downloadID: canDownload ? entry.id : nil,
                        downloadName: canDownload ? primaryShort : nil,
                        canReviewModels: true)
        }
    }

    private static func isReady(_ entry: ModelEntry) -> Bool {
        entry.unusableReason == nil && (entry.state == .ready || entry.state == .loaded)
    }

    private static func ready(_ entry: ModelEntry) -> Self {
        let isGemma = entry.id == AppModel.gemma4_12b.modelID
        let title = isGemma ? "Gemma 4 12B · Mference R4" : entry.title
        let image = entry.imageUnderstanding?.state
        let textOnly = isGemma && image != .ready && image != .loaded
        return Self(title: "\(title) is ready",
                    detail: textOnly
                        ? "You can chat with text. Add support for images in Settings › Models."
                        : "You can chat offline. Change models anytime in Settings › Models.",
                    symbol: "checkmark.circle.fill", readyID: entry.id)
    }

    private static func missing(_ name: String) -> Self {
        Self(title: "\(name) is missing",
             detail: "Check it in Settings › Models. Your chats are kept.",
             symbol: "exclamationmark.circle", canReviewModels: true)
    }

    private static func repair(_ shortName: String) -> Self {
        Self(title: "\(shortName) needs attention",
             detail: "Settings › Models says what happened and lets you retry. If a file is damaged, move it aside and download \(shortName) again.",
             symbol: "exclamationmark.circle", canReviewModels: true)
    }
}
