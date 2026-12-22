import AppKit
import MferenceAppCore
import MferenceDesign
import SwiftUI
import UniformTypeIdentifiers

/// The model catalog, active transfers and preferences for this Mac.
public struct ModelLibraryView: View {
    let library: any ModelLibraryModel
    /// False in offline mode: downloads are off and say why.
    let downloadsAllowed: Bool
    @State private var detailsID: String?
    /// All optional weights require explicit approval, including on retry.
    @State private var pendingDownload: ModelEntry?
    /// An image-understanding download waiting for approval.
    @State private var pendingImageDownload: ModelEntry?
    /// A Cancel (banner or failed row) waiting for the person's yes: it
    /// removes what was saved.
    @State private var pendingDiscard: ModelEntry?
    @State private var importing = false
    @State private var importFailure: ImportFailure?

    public init(library: any ModelLibraryModel, downloadsAllowed: Bool = true) {
        self.library = library
        self.downloadsAllowed = downloadsAllowed
    }

    private var catalogEntries: [ModelEntry] { Self.catalog(library.entries, on: library.machine) }

    public var body: some View {
        MFScroll {
            VStack(alignment: .leading, spacing: MFSpacing.roomy) {
                header
                ForEach(catalogEntries.filter { $0.state.transfer != nil }) { entry in
                    DownloadBanner(entry: entry, library: library, downloadsAllowed: downloadsAllowed,
                                   onCancel: { pendingDiscard = entry })
                }
                modelGrid
                if Self.canRunChat(on: library.machine) { behaviour }
            }
            .frame(maxWidth: MFLayout.contentMaxWidth)
            .padding(.horizontal, LibraryMetrics.pagePadding.width)
            .padding(.vertical, LibraryMetrics.pagePadding.height)
            .frame(maxWidth: .infinity)
        }
        .sheet(item: Binding(get: { detailsID.map(DetailsTarget.init) },
                             set: { detailsID = $0?.id })) { target in
            ModelDetailsSheet(library: library, id: target.id)
        }
        .confirmationDialog(
            pendingDownload.map { $0.downloadBytes == 0 && !$0.installsNatively ? "Verify \($0.title)?" : "Download \($0.title)?" } ?? "",
            isPresented: Binding(get: { pendingDownload != nil }, set: { if !$0 { pendingDownload = nil } }),
            presenting: pendingDownload
        ) { entry in
            Button(entry.downloadBytes == 0 && !entry.installsNatively ? "Verify" : "Download") {
                Self.approveDownload(entry, in: library)
            }
            Button("Not now", role: .cancel) {}
        } message: { entry in
            Text(Self.approvalMessage(for: entry))
        }
        .confirmationDialog(
            pendingImageDownload.map { "Download image understanding for \($0.productName)?" } ?? "",
            isPresented: Binding(get: { pendingImageDownload != nil },
                                 set: { if !$0 { pendingImageDownload = nil } }),
            presenting: pendingImageDownload
        ) { entry in
            Button("Download") { Self.approveImageUnderstanding(entry, in: library) }
            Button("Not now", role: .cancel) {}
        } message: { entry in
            Text(Self.imageUnderstandingApprovalMessage(for: entry))
        }
        .confirmationDialog(
            pendingDiscard.map { Self.discardPrompt(for: $0).title } ?? "",
            isPresented: Binding(get: { pendingDiscard != nil }, set: { if !$0 { pendingDiscard = nil } }),
            presenting: pendingDiscard
        ) { entry in
            Button("Remove", role: .destructive) { Self.confirmDiscard(entry, in: library) }
            Button("Keep", role: .cancel) {}
        } message: { entry in
            Text(Self.discardPrompt(for: entry).message)
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: Self.modelFileTypes) { result in
            guard case .success(let url) = result else { return }
            Task {
                do { try await library.addModelFile(at: url) } catch { importFailure = ImportFailure(error) }
            }
        }
        .alert("The model file was not added",
               isPresented: Binding(get: { importFailure != nil }, set: { if !$0 { importFailure = nil } }),
               presenting: importFailure) { failure in
            if let file = failure.fileToShow {
                Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([file]) }
            }
            Button("OK", role: .cancel) {}
        } message: { failure in
            Text(failure.message)
        }
    }

    static let modelFileTypes: [UTType] = [UTType(filenameExtension: "gguf") ?? .data]

    /// The approval dialog's "Download" (here and in Settings > Models): the
    /// only way a download that needs approval starts or restarts. Checks the
    /// disk margin. Returns whether it started.
    @discardableResult
    static func approveDownload(_ entry: ModelEntry, in library: any ModelLibraryModel) -> Bool {
        switch entry.state {
        case .notInstalled, .downloadFailed: break
        default: return false
        }
        guard !entry.isIncluded, entry.isOffered(on: library.machine),
              hasRoom(for: entry, on: library.machine) else { return false }
        if !entry.installsNatively, let quote = entry.downloadBytes {
            guard let current = library.entries.first(where: { $0.id == entry.id }),
                  current.downloadBytes == quote, current.state == entry.state,
                  !current.checkingSplit, current.installsNatively == entry.installsNatively else { return false }
        }
        library.download(entry.id)
        return true
    }

    /// Whether the row's Download or Retry may start: downloads allowed (not
    /// offline) and room on the disk.
    static func canRetry(_ entry: ModelEntry, on machine: MachineSummary, downloadsAllowed: Bool) -> Bool {
        downloadsAllowed && !entry.isIncluded && entry.isOffered(on: machine) && hasRoom(for: entry, on: machine)
    }

    /// Keep the margin on bytes still needed. The manager verifies the
    /// existing files and checks space again when the transfer begins.
    static func hasRoom(for entry: ModelEntry, on machine: MachineSummary) -> Bool {
        if entry.installsNatively, entry.hasSavedInstall, case .downloadFailed = entry.state { return true }
        if !entry.installsNatively, let remaining = entry.downloadBytes {
            return remaining == 0 || machine.hasRoom(for: remaining)
        }
        return machine.hasRoom(for: entry.sizeBytes)
    }

    @discardableResult
    static func confirmDiscard(_ entry: ModelEntry, in library: any ModelLibraryModel) -> Bool {
        if entry.isSplit {
            guard entry.canDiscardSplit, let current = library.entries.first(where: { $0.id == entry.id }),
                  current.canDiscardSplit else { return false }
            // An active download can progress while the dialog is open.
            if case .downloading = current.state, case .downloading = entry.state {
                guard current.state.transfer?.totalBytes == entry.state.transfer?.totalBytes else { return false }
            } else if current.state != entry.state || current.downloadBytes != entry.downloadBytes {
                return false
            }
        }
        library.cancelDownload(entry.id)
        return true
    }

    /// Cancel's question: what it removes and that installing again starts
    /// over.
    static func discardPrompt(for entry: ModelEntry) -> (title: String, message: String) {
        let verb = entry.installsNatively ? "installing" : "downloading"
        if !entry.installsNatively, entry.downloadBytes != nil {
            let progress = entry.state.transfer.map { "Progress includes \(ModelFormat.bytes($0.completedBytes)). " } ?? ""
            return ("Cancel downloading \(entry.productName)?",
                    progress + "Only files from this unfinished download are removed. "
                    + "Your local files are kept. The missing download starts over.")
        }
        guard let progress = entry.state.transfer else {
            // A failed row: nothing is running, and something may be saved.
            return ("Remove \(entry.productName)'s partial download?",
                    "Any part already downloaded is removed, and getting \(entry.productName) again starts over.")
        }
        return ("Cancel \(verb) \(entry.productName)?",
                "About \(ModelFormat.bytes(progress.completedBytes)) downloaded so far is removed, "
                + "and getting \(entry.productName) again starts over.")
    }

    /// The image-understanding dialog's "Download" (here and in the chat's
    /// offer): the only way that download starts or restarts. Checks the
    /// disk margin. Returns whether it started.
    @discardableResult
    static func approveImageUnderstanding(_ entry: ModelEntry, in library: any ModelLibraryModel) -> Bool {
        guard !entry.isIncluded, let addOn = entry.imageUnderstanding, entry.state.isInstalled else { return false }
        switch addOn.state {
        case .notInstalled, .downloadFailed, .paused: break
        default: return false
        }
        guard library.machine.hasRoom(for: addOn.sizeBytes) else { return false }
        library.downloadImageUnderstanding(entry.id)
        return true
    }

    static func imageUnderstandingApprovalMessage(for entry: ModelEntry) -> String {
        let size = entry.imageUnderstanding.map { " (\(ModelFormat.bytes($0.sizeBytes)))" } ?? ""
        return "\(entry.productName)’s image understanding downloads\(size) to this Mac and runs here. "
            + "Pictures you attach are then seen by the model. Nothing is sent anywhere."
    }

    static func approvalMessage(for entry: ModelEntry) -> String {
        if let download = entry.downloadBytes {
            if !entry.installsNatively {
                if download == 0 { return "Mference will verify the local files without downloading anything." }
                if download == entry.sizeBytes {
                    return "Download \(entry.productName) (\(ModelFormat.bytes(download))) from Hugging Face? Your chats and files stay here."
                }
                return "Mference will verify your local files and download about \(ModelFormat.bytes(download)) "
                    + "from Hugging Face for \(entry.productName). Your chats and files stay here."
            }
            // A native install: what it reads and what it keeps differ.
            let kept = entry.sizeBytes.map { " and takes \(ModelFormat.bytes($0)) on this Mac" } ?? ""
            return "\(entry.productName) downloads about \(ModelFormat.bytes(download)) from Hugging Face\(kept), "
                + "then runs here. Nothing else is sent. You can pause it and continue later."
        }
        let size = entry.sizeBytes.map { " (\(ModelFormat.bytes($0)))" } ?? ""
        return "\(entry.productName) downloads\(size) from Hugging Face and runs on this Mac. "
            + "Your chats and files stay here. You can pause and resume the download."
    }

    /// Optional downloads this Mac can run.
    static func downloadable(_ entries: [ModelEntry], on machine: MachineSummary) -> [ModelEntry] {
        entries.filter { entry in
            switch entry.state {
            case .notInstalled, .downloadFailed: !entry.isIncluded && entry.isOffered(on: machine)
            default: false
            }
        }
    }

    /// Keep current installations, interrupted transfers and recovery rows
    /// visible even if the machine's memory rules have since changed.
    static func catalog(_ entries: [ModelEntry], on machine: MachineSummary) -> [ModelEntry] {
        entries.filter {
            $0.isCurrent && ($0.state != .notInstalled || $0.isOffered(on: machine) || $0.unusableReason != nil)
        }
    }

    /// The import button and default picker cannot solve a memory limit.
    /// Use the entire product lineup even while discovery is still running.
    static func canRunChat(on machine: MachineSummary) -> Bool {
        let memory = MemoryFit(physicalMemory: machine.physicalMemoryBytes)
        return AppModel.engineModels.contains(where: memory.isOffered)
    }

    private var header: some View {
        let supported = Self.canRunChat(on: library.machine)
        return VStack(alignment: .leading, spacing: MFSpacing.l) {
            HStack {
                VStack(alignment: .leading, spacing: MFSpacing.xs) {
                    Text("Model library")
                        .font(MFFont.workspaceTitle)
                        .foregroundStyle(MFColor.ink)
                        .accessibilityAddTraits(.isHeader)
                    Text(ModelFormat.machineLine(library.machine))
                        .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                }
                Spacer()
                if supported {
                    Button("Add a model file", systemImage: "plus") { importing = true }
                        .buttonStyle(.mfSecondary)
                        .help("Add a supported GGUF file, or either part of a two-part model.")
                }
            }
            HStack(spacing: MFSpacing.m) {
                Image(systemName: supported ? "cpu" : "memorychip").font(MFFont.largeTitle).foregroundStyle(MFColor.accent)
                VStack(alignment: .leading, spacing: MFSpacing.xs) {
                    let loaded = catalogEntries.first { $0.state == .loaded }
                    Text(supported ? (loaded.map { "\($0.productName) is loaded" } ?? "No model loaded")
                         : "Chat needs at least 16 GB of memory")
                        .font(MFFont.headline).foregroundStyle(MFColor.ink)
                    Text(!supported ? "You can read saved chats on this Mac. Adding a model file won’t enable new replies."
                         : downloadsAllowed ? "One model runs at a time. Switching unloads the current model."
                         : "Offline mode is on. Downloads are unavailable.")
                        .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                }
                Spacer()
                Text("\(catalogEntries.filter(\.state.isInstalled).count) installed")
                    .font(MFFont.calloutEmphasis).foregroundStyle(MFColor.accent)
            }
            .padding(MFSpacing.l)
            .background(MFColor.accentFillFaint, in: RoundedRectangle(cornerRadius: MFRadius.l))
        }
    }

    private var modelGrid: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 268), spacing: MFSpacing.l, alignment: .top)],
                  spacing: MFSpacing.l) {
            ForEach(catalogEntries) { entry in
                let isDefault = entry.id == library.defaultModelID && entry.state.isInstalled
                VStack(alignment: .leading, spacing: MFSpacing.m) {
                    ModelTableRow(entry: entry, isDefault: isDefault,
                                  canRetry: Self.canRetry(entry, on: library.machine, downloadsAllowed: downloadsAllowed),
                                  onDetails: { detailsID = entry.id },
                                  onRetry: { pendingDownload = entry },
                                  onCancel: { pendingDiscard = entry },
                                  onDefault: { library.defaultModelID = entry.id },
                                  onRetryLoad: { library.retryLoad(entry.id) })
                    if let status = entry.includedImageStatus {
                        Divider()
                        Text(status)
                            .font(MFFont.callout)
                            .foregroundStyle(MFColor.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if !entry.isIncluded, entry.state.isInstalled, let addOn = entry.imageUnderstanding {
                        Divider()
                        ImageUnderstandingLine(
                            entry: entry, addOn: addOn,
                            canDownload: downloadsAllowed && library.machine.hasRoom(for: addOn.sizeBytes),
                            onDownload: { pendingImageDownload = entry },
                            onPause: { library.pauseImageUnderstanding(entry.id) },
                            onRemove: { library.removeImageUnderstanding(entry.id) })
                    }
                }
                .padding(MFSpacing.l)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.l))
                .overlay(RoundedRectangle(cornerRadius: MFRadius.l)
                    .strokeBorder(isDefault ? MFColor.accent : MFColor.hairline))
            }
        }
    }

    /// New chats start on the model picked last; choosing a default here
    /// counts as that pick (issue #6).
    static let defaultModelSubtitle = "Used for mail drafts and scanning. New chats start on the model you picked last, here or in a chat."

    private var behaviour: some View {
        let defaultTitle = catalogEntries.first { $0.id == library.defaultModelID }?.title ?? "None"
        return MFCard {
            MFListRow("Default model", subtitle: Self.defaultModelSubtitle) {
                Menu {
                    ForEach(catalogEntries.filter(\.state.isInstalled)) { entry in
                        Button(entry.title) { library.defaultModelID = entry.id }
                    }
                } label: {
                    Text(defaultTitle)
                }
                .menuStyle(.button)
                .buttonStyle(.mfSecondary)
                .fixedSize()
                .accessibilityLabel("Default model")
                .accessibilityValue(defaultTitle)
            }
            MFListRow("Unload when idle",
                      subtitle: "Frees memory after \(Self.idleText(library.idleUnloadMinutes)) without use.") {
                Menu {
                    ForEach(LibraryMetrics.idleChoices, id: \.self) { minutes in
                        Button(Self.idleText(minutes)) { library.idleUnloadMinutes = minutes }
                    }
                } label: {
                    Text(Self.idleShort(library.idleUnloadMinutes))
                }
                .menuStyle(.button)
                .buttonStyle(.mfQuiet)
                .fixedSize()
                .accessibilityLabel("Unload when idle")
                .accessibilityValue(Self.idleText(library.idleUnloadMinutes))
            }
        }
    }

    static func idleText(_ minutes: Int) -> String {
        if minutes == 1 { return "1 minute" }
        if minutes == 60 { return "1 hour" }
        if minutes > 60, minutes % 60 == 0 { return "\(minutes / 60) hours" }
        return "\(minutes) minutes"
    }

    static func idleShort(_ minutes: Int) -> String {
        minutes >= 60 && minutes % 60 == 0 ? "\(minutes / 60) h" : "\(minutes) min"
    }
}

/// What the import alert shows: the error's message and, when the error
/// points at a file (U2's `ModelImportError` via `FileRevealingError`), a
/// "Show in Finder" for it.
struct ImportFailure {
    let message: String
    let fileToShow: URL?

    init(_ error: any Error) {
        message = error.localizedDescription
        fileToShow = (error as? any FileRevealingError)?.fileToShow
    }
}

/// `sheet(item:)` needs an Identifiable; Details looks the entry up live.
struct DetailsTarget: Identifiable {
    let id: String
}

enum LibraryMetrics {
    static let pagePadding = CGSize(width: 30, height: 22)
    static let detailsWidth: CGFloat = 440
    static let idleChoices = [5, 10, 30, 60]
}

/// One model and the actions available in its current state.
struct ModelTableRow: View {
    let entry: ModelEntry
    let isDefault: Bool
    /// Downloads are allowed (not offline) and the disk has room (Download
    /// and Retry).
    let canRetry: Bool
    let onDetails: () -> Void
    let onRetry: () -> Void
    /// Removes what a failed download or install saved (after the
    /// library's confirmation).
    let onCancel: () -> Void

    let onDefault: () -> Void
    let onRetryLoad: () -> Void

    @ViewBuilder
    private var failedRowMenu: some View {
        Button("Retry", action: onRetry)
            .disabled(!canRetry)
        Button("Cancel and remove what was saved…", role: .destructive, action: onCancel)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            HStack {
                Image(systemName: "cpu")
                    .font(MFFont.headline).foregroundStyle(MFColor.accent)
                    .frame(width: MFSpacing.xxl, height: MFSpacing.xxl)
                    .background(MFColor.accentFillFaint, in: RoundedRectangle(cornerRadius: MFRadius.s))
                Spacer()
                if isDefault { MFBadge(.custom("Default", .accent)) }
                if entry.isSplit, entry.downloadBytes == 0, entry.state == .notInstalled {
                    MFBadge(.custom("Not verified", .neutral))
                } else if entry.checkingSplit {
                    MFBadge(.custom("Checking", .accent))
                } else if entry.unusableReason != nil, entry.state == .notInstalled {
                    MFBadge(.custom(UnusableInstall.status, .preview))
                } else {
                    ModelStatusBadge(state: entry.state)
                }
            }
            Text(entry.title).font(MFFont.headline).foregroundStyle(MFColor.ink)
                .accessibilityAddTraits(.isHeader)
            Text(entry.summary).font(MFFont.callout).foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let status = entry.splitStatus {
                Text(status).font(MFFont.callout).foregroundStyle(MFColor.ink)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let size = entry.displayedFileBytes, !entry.checkingSplit, !entry.isSplit || size > 0 {
                Text(ModelFormat.bytes(size) + (entry.state.isInstalled ? " on disk" : " required on disk"))
                    .font(MFFont.caption).foregroundStyle(MFColor.secondary)
            }
            if let reason = Self.failureLine(entry.state) ?? entry.unusableReason {
                Text(reason).font(MFFont.caption).foregroundStyle(MFColor.danger)
                    .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            }
            HStack(spacing: MFSpacing.s) {
                if !isDefault && (entry.state == .ready || entry.state == .loaded) {
                    Button("Make default", action: onDefault).buttonStyle(.mfSecondary)
                        .accessibilityLabel("Make \(entry.title) the default")
                }
                if case .loadFailed = entry.state {
                    Button("Retry load", action: onRetryLoad).buttonStyle(.mfSecondary)
                }
                Spacer(minLength: 0)
                if entry.isIncluded && !entry.state.isInstalled {
                    Text(ModelEntry.restoreGemmaInstructions)
                        .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else if entry.isSplit, Self.offersCancel(entry.state), !entry.canDiscardSplit {
                    Button(entry.downloadBytes == 0 ? "Verify…" : "Retry…", action: onRetry)
                        .buttonStyle(.mfSecondary).disabled(!canRetry)
                } else if Self.offersCancel(entry.state) {
                    // Retry, with Cancel in its menu: a failure may have left
                    // bytes that cannot be continued (a saved install of
                    // another version), and only Cancel removes them.
                    // When Retry cannot start (offline, or no room), the button
                    // only opens its menu, where Retry shows disabled: a
                    // click never looks like it did something it did not.
                    Group {
                        if canRetry {
                            Menu {
                                failedRowMenu
                            } label: {
                                Text("Retry")
                            } primaryAction: {
                                onRetry()
                            }
                        } else {
                            Menu {
                                failedRowMenu
                            } label: {
                                Text("Retry")
                            }
                        }
                    }
                    .menuStyle(.button)
                    .buttonStyle(.mfSecondary)
                    .fixedSize()
                    .help(canRetry ? "Download \(entry.title) again, or cancel it from the menu"
                                   : "Offline mode is on, or the disk needs more free space. Cancel it from the menu.")
                    .accessibilityLabel("Retry downloading \(entry.title)")
                } else if entry.offersReinstall {
                    Button("Reinstall…", action: onRetry)
                        .buttonStyle(.mfSecondary)
                        .disabled(!canRetry)
                        .help(canRetry ? "Install \(entry.title) again, after you approve"
                                       : "Offline mode is on, or the disk needs more free space.")
                        .accessibilityLabel("Reinstall \(entry.title)")
                } else if entry.unusableReason != nil {
                    Button("Details", action: onDetails)
                        .buttonStyle(.mfSecondary)
                        .accessibilityLabel("Details for \(entry.title)")
                } else if entry.state == .notInstalled {
                    Button(entry.isSplit && entry.downloadBytes == 0 ? "Verify…" : "Download…", action: onRetry)
                        .buttonStyle(.mfSecondary)
                        .disabled(!canRetry)
                        .help(!canRetry ? "Offline mode is on, or the disk needs more free space."
                              : entry.isSplit && entry.downloadBytes == 0 ? "Check the local files" : "Download \(entry.title), after you approve")
                        .accessibilityLabel(entry.isSplit && entry.downloadBytes == 0 ? "Verify \(entry.title)" : "Download \(entry.title)")
                } else {
                    Button("Details", action: onDetails)
                        .buttonStyle(.mfSecondary)
                        .accessibilityLabel("Details for \(entry.title)")
                }
            }
            .padding(.top, MFSpacing.xs)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(entry.title)
    }
}

extension ModelTableRow {
    /// A failed download or install: its row offers Cancel beside Retry.
    static func offersCancel(_ state: ModelEntryState) -> Bool {
        if case .downloadFailed = state { true } else { false }
    }

    /// "Didn't load: ..." / "Download failed: ...", or nil when nothing failed.
    static func failureLine(_ state: ModelEntryState) -> String? {
        switch state {
        case .loadFailed(let message): "Didn't load: \(message)"
        case .downloadFailed(let message): "Download failed: \(message)"
        default: nil
        }
    }
}

/// Controls for separately installed image support. The included Gemma
/// encoder uses the installer recovery instructions instead.
struct ImageUnderstandingLine: View {
    let entry: ModelEntry
    let addOn: ImageUnderstandingEntry
    /// Downloads are allowed (not offline) and the disk has room.
    let canDownload: Bool
    let onDownload: () -> Void
    let onPause: () -> Void
    let onRemove: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            HStack(spacing: MFSpacing.s) {
                VStack(alignment: .leading, spacing: MFSpacing.xs) {
                    Text(ImageUnderstandingEntry.title).font(MFFont.calloutEmphasis).foregroundStyle(MFColor.ink)
                    Text("\(ModelFormat.bytes(addOn.sizeBytes)) · \(Self.badge(addOn.state).title)")
                        .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                }
                Spacer(minLength: 0)
                action
            }
            if let external = addOn.externalLocation {
                Text("Added outside Mference at \(external). Remove that file to turn it off.")
                    .font(MFFont.caption).foregroundStyle(MFColor.secondary).textSelection(.enabled)
            }
            if case .downloadFailed(let message) = addOn.state {
                Text(message).font(MFFont.caption).foregroundStyle(MFColor.danger).textSelection(.enabled)
            }
            if let progress = addOn.state.transfer {
                MFProgressBar(progress.fraction, label: "Downloading image understanding for \(entry.productName)")
            }
        }
        .help(ImageUnderstandingEntry.summary)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(ImageUnderstandingEntry.title) for \(entry.productName)")
    }

    @ViewBuilder private var action: some View {
        switch addOn.state {
        case .ready, .loaded, .loading, .loadFailed:
            if addOn.externalLocation == nil {
                Button("Remove", action: onRemove)
                    .buttonStyle(.mfQuiet)
                    .accessibilityLabel("Remove image understanding for \(entry.productName)")
            }
        case .downloading:
            Button("Pause", action: onPause)
                .buttonStyle(.mfSecondary)
                .accessibilityLabel("Pause downloading image understanding for \(entry.productName)")
        case .paused, .notInstalled, .downloadFailed:
            Button(Self.downloadTitle(addOn.state), action: onDownload)
                .buttonStyle(.mfSecondary)
                .disabled(!canDownload)
                .help(canDownload ? "Download image understanding, after you approve"
                                  : "Offline mode is on, or the disk needs more free space.")
                .accessibilityLabel("\(Self.downloadTitle(addOn.state)) image understanding for \(entry.productName)")
        }
    }

    static func downloadTitle(_ state: ModelEntryState) -> String {
        switch state {
        case .paused: "Resume…"
        case .downloadFailed: "Retry…"
        default: "Download…"
        }
    }

    static func badge(_ state: ModelEntryState) -> MFBadge.Kind {
        switch state {
        case .ready, .loaded, .loading, .loadFailed: .custom("Installed", .success)
        case .downloading: .custom("Downloading", .accent)
        case .paused: .custom("Paused", .neutral)
        case .notInstalled: .custom("Not installed", .neutral)
        case .downloadFailed: .custom("Download failed", .preview)
        }
    }
}

/// The status chip for a model state.
struct ModelStatusBadge: View {
    let state: ModelEntryState

    var body: some View {
        MFBadge(Self.kind(for: state))
    }

    static func kind(for state: ModelEntryState) -> MFBadge.Kind {
        switch state {
        case .loaded: .loaded
        case .ready: .ready
        case .loading: .custom("Loading", .accent)
        case .downloading: .custom("Downloading", .accent)
        case .paused: .custom("Paused", .neutral)
        case .notInstalled: .custom("Not installed", .neutral)
        case .loadFailed: .custom("Didn't load", .preview)
        case .downloadFailed: .custom("Download failed", .preview)
        }
    }
}

/// An active download, with pause/resume and cancel.
struct DownloadBanner: View {
    let entry: ModelEntry
    let library: any ModelLibraryModel
    /// False in offline mode: Resume waits until downloads are allowed.
    var downloadsAllowed = true
    /// Asks before removing what was saved (the library's confirmation).
    var onCancel: (() -> Void)?

    /// Name the model and its current transfer state.
    var title: String {
        "\(paused ? "Paused" : entry.installsNatively ? "Installing" : "Downloading") \(entry.title)"
    }

    private var verb: String { entry.installsNatively ? "installing" : "downloading" }

    private var paused: Bool {
        if case .paused = entry.state { return true }
        return false
    }

    var detail: String {
        [entry.formatDetail, entry.sizeBytes.map(ModelFormat.bytes),
         entry.isIncluded ? "included with Mference" : "approved by you"]
            .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · ")
    }

    var body: some View {
        if entry.checkingSplit {
            HStack {
                Text("Checking \(entry.title)…").font(MFFont.headline)
                Spacer()
                Button("Stop") { library.pause(entry.id) }.buttonStyle(.mfSecondary)
            }
        } else {
            transferBanner
        }
    }

    @ViewBuilder private var transferBanner: some View {
        let progress = entry.state.transfer
        HStack(spacing: MFSpacing.comfortable) {
            VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                Text(title)
                    .font(MFFont.headline)
                    .foregroundStyle(MFColor.ink)
                Text(detail)
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
                MFProgressBar(progress?.fraction, label: title)
                    .padding(.top, MFSpacing.xs)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if let progress {
                Text(ModelFormat.transfer(progress))
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.secondary)
            }
            Button(paused ? "Resume" : "Pause") {
                if paused { library.resume(entry.id) } else { library.pause(entry.id) }
            }
            .buttonStyle(.mfSecondary)
            .disabled(paused && !downloadsAllowed)
            .help(paused && !downloadsAllowed ? "Offline mode is on." : "")
            .accessibilityLabel("\(paused ? "Resume" : "Pause") \(verb) \(entry.title)")
            Button("Cancel…") {
                if let onCancel { onCancel() } else { library.cancelDownload(entry.id) }
            }
                .buttonStyle(.mfQuiet)
                .accessibilityLabel("Cancel \(verb) \(entry.title)")
        }
        .padding(.horizontal, MFSpacing.l)
        .padding(.vertical, MFSpacing.comfortable)
        .background(RoundedRectangle(cornerRadius: MFRadius.l).fill(MFColor.accentFillFaint))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.accentFill, lineWidth: MFLayout.hairline))
        .accessibilityElement(children: .contain)
    }
}

/// Details: the engine and files behind a model (the only place, with the
/// picker, where engine names show; L2). Reads the entry live by id.
struct ModelDetailsSheet: View {
    let library: any ModelLibraryModel
    let id: String
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            if let entry = library.entries.first(where: { $0.isCurrent && $0.id == id }) {
                Text(entry.title)
                    .font(MFFont.headline)
                    .foregroundStyle(MFColor.ink)
                Text(entry.summary)
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
                MFCard {
                    MFListRow("Engine") { value(entry.engineName) }
                    MFListRow("Format") { value(entry.formatDetail) }
                    if let licence = entry.licence {
                        MFListRow("Licence") { value(licence) }
                    }
                    MFListRow("Size") { value(entry.displayedFileBytes.map(ModelFormat.bytes) ?? "Unknown") }
                    if let status = entry.includedImageStatus {
                        MFListRow("Images", subtitle: status)
                    }
                    MFListRow("Status", subtitle: Self.failure(entry.state) ?? entry.unusableReason) { ModelStatusBadge(state: entry.state) }
                    if let location = entry.location {
                        MFListRow("Location", subtitle: location)
                    }
                }
            } else {
                Text("This model is no longer in the library.")
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
            }
            HStack {
                Spacer()
                Button("Done") { dismiss() }
                    .buttonStyle(.mfPrimary)
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(MFSpacing.xl)
        .frame(width: LibraryMetrics.detailsWidth)
    }

    static func failure(_ state: ModelEntryState) -> String? {
        switch state {
        case .loadFailed(let message), .downloadFailed(let message): message
        default: nil
        }
    }

    private func value(_ text: String) -> some View {
        Text(text)
            .font(MFFont.callout)
            .foregroundStyle(MFColor.ink)
            .textSelection(.enabled)
    }
}
