import MferenceAppCore
import MferenceDesign
import SwiftUI

/// The installer already copied and verified Gemma. First run only observes
/// the library. It never starts a transfer or asks for access to user data.
public struct OnboardingView: View {
    private let library: any ModelLibraryModel
    private let updates: (any UpdateServicing)?
    private let onModels: (() -> Void)?
    private let onFinish: () -> Void
    @State private var showUpdatePrivacy = false

    public init(library: any ModelLibraryModel, updates: (any UpdateServicing)? = nil, onModels: (() -> Void)? = nil,
                onFinish: @escaping () -> Void) {
        self.library = library
        self.updates = updates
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
            Text("Your chats run on this Mac. Web searches send queries online. You choose which folders to use and when to connect Mail or Calendar. Connected accounts can still sync.")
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
    var progress: TransferProgress?
    var canReviewModels = false
    var finishTitle: String { readyID == nil ? "Open Mference" : "Start chatting" }

    static func current(entries: [ModelEntry], preferred: String, machine: MachineSummary) -> Self {
        let gemma = AppModel.gemma4_12b
        let memory = MemoryFit(physicalMemory: machine.physicalMemoryBytes)
        guard memory.isOffered(gemma) else {
            return Self(title: "Chat is limited on this Mac",
                        detail: "This Mac has \(ModelFormat.memory(machine.physicalMemoryBytes)) of memory. Gemma 4 12B needs at least 16 GB to leave room for macOS and your other apps. You can still open Mference.",
                        symbol: "memorychip")
        }
        // ModelLibrary always returns one row per product after discovery,
        // even on an empty Mac. The initial empty array is still loading.
        if entries.isEmpty {
            return Self(title: "Checking for Gemma 4 12B",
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
        guard let entry = entries.first(where: { $0.id == gemma.modelID }) else {
            return missing
        }
        if entry.unusableReason != nil { return repair }
        if entry.state.isInstalled && !entry.isOffered(on: machine) {
            return Self(title: "Chat is limited on this Mac",
                        detail: "Gemma needs more memory than is available. You can check compatible models in Settings › Models.",
                        symbol: "memorychip")
        }
        switch entry.state {
        case .ready, .loaded:
            return ready(entry)
        case .loading:
            return Self(title: "Gemma is starting", detail: "You can open Mference while Gemma loads.",
                        symbol: "hourglass")
        case .loadFailed:
            return Self(title: "Gemma couldn’t start",
                        detail: "Close other apps to free memory and try again. If the problem continues, check Settings › Models.",
                        symbol: "exclamationmark.circle", retryID: entry.id)
        case .downloading(let progress):
            return Self(title: "Setting up Gemma", detail: "You can open Mference while setup finishes.",
                        symbol: "clock", progress: progress)
        case .paused(let progress):
            return Self(title: "Gemma setup is paused", detail: "Check the transfer in Settings › Models.",
                        symbol: "pause.circle", progress: progress, canReviewModels: true)
        case .downloadFailed:
            return repair
        case .notInstalled:
            // A source build may only have the public weights. Match the
            // new-chat order and wait for Start chatting to save the choice.
            for model in AppModel.engineModels where model != gemma {
                if let installed = offered.first(where: { $0.id == model.modelID && isReady($0) }) {
                    return ready(installed)
                }
            }
            if let needed = entry.displayedFileBytes, !machine.hasRoom(for: needed) {
                return Self(title: "Make space for Gemma",
                            detail: "Free up space for \(ModelFormat.bytes(needed)) of model files plus installation space. Then quit Mference and open “Install Mference” again.",
                            symbol: "internaldrive", canReviewModels: true)
            }
            if let option = offered.first(where: {
                !$0.isIncluded && $0.state == .notInstalled && $0.unusableReason == nil
                    && machine.hasRoom(for: $0.displayedFileBytes)
            }) {
                return Self(title: "Choose a model",
                            detail: "To install Gemma, quit Mference and run “Install Mference” from the disk image. Without the disk image, select “Open Models” to review \(option.title) and its download size.",
                            symbol: "externaldrive", canReviewModels: true)
            }
            return missing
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
                        ? "You can chat with text. To restore support for images, quit Mference and open “Install Mference” again."
                        : "You can chat offline. Change models anytime in Settings › Models.",
                    symbol: "checkmark.circle.fill", readyID: entry.id)
    }

    private static var missing: Self {
        Self(title: "Gemma 4 12B is missing",
             detail: "Quit Mference and open “Install Mference” on the original disk image. It includes Gemma and keeps your chats.",
             symbol: "externaldrive", canReviewModels: true)
    }

    private static var repair: Self {
        Self(title: "Gemma needs verification",
             detail: "Check Gemma in Settings › Models. If a file is damaged, move it aside, quit Mference and open “Install Mference” again.",
             symbol: "exclamationmark.circle", canReviewModels: true)
    }
}
