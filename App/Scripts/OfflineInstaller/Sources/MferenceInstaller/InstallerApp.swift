import AppKit
import SwiftUI

@main
struct InstallerApp: App {
    @NSApplicationDelegateAdaptor(InstallController.self) private var controller

    var body: some Scene {
        Window("Install Mference", id: "install") {
            InstallView(controller: controller)
        }
        .windowResizability(.contentSize)
    }
}

@MainActor
final class InstallController: NSObject, NSApplicationDelegate, ObservableObject {
    @Published private(set) var step: Step?
    @Published private(set) var issue: String?
    @Published private(set) var fileToShow: URL?
    @Published private(set) var complete = false
    @Published private(set) var cancelling = false
    @Published private(set) var opening = false
    @Published private(set) var plan: Installer?
    private(set) var task: Task<Void, Never>?
    private let readPlan: @Sendable () throws -> Installer
    private var quitting = false

    override convenience init() {
        self.init(readPlan: {
            guard let edition = Edition(installerID: Bundle.main.bundleIdentifier),
                  let payload = Bundle.main.resourceURL else {
                throw InstallationError("This installer is incomplete. Open a fresh download.")
            }
            return try Installer(payload: payload, edition: edition,
                                 home: FileManager.default.homeDirectoryForCurrentUser,
                                 systemApplications: URL(filePath: "/Applications"),
                                 physicalMemory: ProcessInfo.processInfo.physicalMemory) {
                DispatchQueue.main.sync {
                    [Edition.development.appID, Edition.release.appID].contains {
                        !NSRunningApplication.runningApplications(withBundleIdentifier: $0).isEmpty
                    }
                }
            }
        })
    }

    init(readPlan: @escaping @Sendable () throws -> Installer) {
        self.readPlan = readPlan
        super.init()
        review()
    }

    // A person may have moved an invalid system copy aside. Re-read both
    // destinations and show the new plan before accepting another Install.
    func review() {
        guard task == nil, !complete else { return }
        plan = nil
        issue = nil
        fileToShow = nil
        // The disk image may still be arriving from removable or network
        // storage. Keep the window and Quit responsive while reading it.
        task = Task { [readPlan] in
            defer { task = nil }
            do {
                plan = try await Task.detached(priority: .userInitiated, operation: readPlan).value
            } catch {
                issue = InstallationError.describe(error)
                fileToShow = (error as? InstallationError)?.fileToShow
            }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard step != nil else { return .terminateNow }
        quitting = true
        cancel()
        return .terminateLater
    }

    func start() {
        guard task == nil, let plan, !complete, issue == nil else { return }
        issue = nil
        fileToShow = nil
        step = .preparing
        task = Task.detached(priority: .userInitiated) { [self] in
            do {
                try plan.install(progress: { event in
                    DispatchQueue.main.async { self.step = event }
                })
                await self.finished(success: true)
            } catch is CancellationError {
                await self.finished(success: false)
            } catch {
                let message = InstallationError.describe(error)
                let file = (error as? InstallationError)?.fileToShow
                await self.finished(success: false, message: message, file: file)
            }
        }
    }

    func cancel() {
        cancelling = true
        task?.cancel()
    }

    private func finished(success: Bool, message: String? = nil, file: URL? = nil) {
        complete = success
        issue = message
        fileToShow = file
        step = nil
        cancelling = false
        task = nil
        if quitting { NSApp.reply(toApplicationShouldTerminate: true) }
    }

    func openApp() {
        guard complete, let plan, !opening else { return }
        opening = true
        issue = nil
        fileToShow = nil
        Task {
            defer { opening = false }
            do {
                let target = try await Task.detached(priority: .userInitiated) { try plan.prepareLaunch() }.value
                let running = try await NSWorkspace.shared.openApplication(at: target.app,
                                                                           configuration: target.configuration)
                guard target.matches(bundleID: running.bundleIdentifier, url: running.bundleURL) else {
                    throw InstallationError("Another copy of Mference opened. Quit it and open the installed app from Finder.")
                }
                NSApp.terminate(nil)
            } catch {
                issue = (error as? InstallationError)?.message ??
                    "Mference is installed. Open \(plan.app.lastPathComponent) from Applications."
                fileToShow = plan.app
            }
        }
    }
}

private struct InstallView: View {
    @ObservedObject var controller: InstallController

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 14) {
                Image(nsImage: NSApplication.shared.applicationIconImage)
                    .resizable().frame(width: 64, height: 64).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text(controller.complete ? "Mference is ready" : "Install Mference")
                        .font(.title2.bold())
                    if let plan = controller.plan {
                        Text(plan.edition == .release ? "Version \(plan.manifest.version)" :
                             "Development build \(plan.manifest.build) · Local testing only")
                            .foregroundStyle(.secondary)
                    }
                }
            }
            if let plan = controller.plan {
                if controller.complete {
                    Text("You can now chat offline with Gemma 4 12B. Eject the disk image after this installer closes.")
                } else if let step = controller.step {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(controller.cancelling ? "Cancelling…" : label(for: step))
                        if let fraction = step.fraction {
                            ProgressView(value: fraction)
                        } else {
                            ProgressView().progressViewStyle(.linear)
                        }
                    }
                } else {
                    let bytes = plan.manifest.model.sizeBytes + plan.manifest.vision.sizeBytes
                    let size = ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
                    Text("Includes Gemma 4 12B and image support (\(size)). Setup runs offline and keeps your chats and other models.")
                    VStack(alignment: .leading, spacing: 5) {
                        LabeledContent("App", value: (plan.app.path as NSString).abbreviatingWithTildeInPath)
                        LabeledContent("Models", value: (plan.models.path as NSString).abbreviatingWithTildeInPath)
                    }
                    .font(.callout)
                    .textSelection(.enabled)
                }
            } else if controller.issue == nil {
                ProgressView("Reading the installer…").progressViewStyle(.linear)
            }
            if let issue = controller.issue {
                Label(issue, systemImage: "exclamationmark.triangle")
                    .textSelection(.enabled)
                if let file = controller.fileToShow {
                    Button("Show in Finder") {
                        NSWorkspace.shared.activateFileViewerSelecting([file])
                    }
                }
            }
            Divider()
            HStack {
                if let resources = Bundle.main.resourceURL {
                    Button("Licenses") {
                        NSWorkspace.shared.open(resources.appending(path: "Licenses"))
                    }
                }
                Spacer()
                if controller.step != nil {
                    Button("Cancel", action: controller.cancel)
                        .disabled(controller.cancelling || controller.step == .activating)
                        .keyboardShortcut(.cancelAction)
                } else {
                    Button("Quit") { NSApp.terminate(nil) }.keyboardShortcut(.cancelAction)
                    if controller.complete {
                        Button(controller.opening ? "Opening…" : "Open Mference", action: controller.openApp)
                            .disabled(controller.opening)
                            .keyboardShortcut(.defaultAction)
                    } else if controller.issue != nil {
                        Button("Review Again", action: controller.review)
                            .keyboardShortcut(.defaultAction)
                    } else if controller.plan != nil {
                        Button("Install", action: controller.start)
                            .keyboardShortcut(.defaultAction)
                    }
                }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(width: 420, alignment: .leading)
        .padding(24)
    }

    private func label(for step: Step) -> String {
        switch step {
        case .preparing: "Checking the app and available space…"
        case .copying: "Copying Gemma to your Mac…"
        case .verifying: "Checking the installed files…"
        case .activating: "Finishing installation…"
        }
    }
}
