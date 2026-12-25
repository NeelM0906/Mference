import AppKit
import MferenceAppCore
import MferenceAppUI
import MferenceDesign
import SwiftData
import SwiftUI

struct MferenceMacApp: App {
    /// Owns the app's services, chat and screen models, and runs the quit
    /// sequence.
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var shell = ShellModel(
        selection: ProcessInfo.processInfo.environment[WindowCapture.sectionVariable]
            .flatMap(AppSection.init(rawValue:)) ?? .chat,
        defaults: AppRuntime.shellDefaults)
    /// The recording menu bar label's once-a-second clock.
    @State private var recordingClock = RecordingMenuClock()

    init() {
        // Before the first view renders, so MFFont resolves to Geist.
        MFFontRegistry.registerBundledFonts()
    }

    var body: some Scene {
        Window("Mference", id: "main") {
            if let runtime = delegate.runtime {
                AppLockGate(lock: runtime.services.appLock, minimumSize: MFLayout.minimumWindow) {
                    RootView(model: shell)
                        .defaultAppStorage(AppRuntime.shellDefaults)
                        // ScreenModels, U4's Scan, Calendar and Mail models and the
                        // model container, in one call (U2's helper).
                        .mferenceEnvironment(services: runtime.services,
                                             screens: runtime.screenModels)
                        .environment(runtime.services)
                        .environment(runtime.chat)
                        .environment(runtime.voice)
                        .environment(runtime.usage)
                        // ⌘W closes the window: a dictation stops (the microphone is
                        // released, its last phrase lands); a meeting keeps going (D7).
                        // App Lock takes the content away with the same effect, and
                        // a window that was closed asks when it opens again.
                        .onDisappear {
                            runtime.services.appLock.lock()
                            let voice = runtime.voice
                            Task { await voice.stopDictation() }
                        }
                }
                // On the gate and not on RootView, which a locked launch does not
                // build: ⌥Space and "Ask Mference" need an owner from the start.
                .onAppear {
                    // Leaving Notes mid-dictation: the last phrase lands first.
                    let voice = runtime.voice
                    shell.finishBeforeLeaving = { section in
                        VoiceModels.finishBeforeLeaving(section, voice: voice)
                    }
                    // Calendar's "Open Settings" goes to Settings > Connections.
                    let shell = shell
                    runtime.services.apple?.calendar.openSettings = {
                        shell.openSettings(.connections)
                    }
                    // Find's quick panel on ⌥Space, from any app.
                    if AppRuntime.globalShortcuts, let find = runtime.services.find {
                        let chat = runtime.chat
                        let review: (AskSelection) -> Void = { [weak runtime = runtime] selection in
                            guard let runtime else { return }
                            runtime.review.enqueue(selection, services: runtime.services, chat: runtime.chat)
                        }
                        let lock = runtime.services.appLock
                        SelectionService.shared.install(review: review, isLocked: { lock.isLocked })
                        FindPanelController.shared.install(
                            find: find,
                            isPrivate: { chat.isPrivate },
                            isLocked: { lock.isLocked },
                            askAbout: { url in
                                chat.startChat(about: url)
                                shell.show(.chat)
                            },
                            openFind: { shell.show(.find) }, review: review)
                    }
                }
                .task {
                    if let path = WindowCapture.requestedPath {
                        await WindowCapture.captureAndQuit(to: path)
                    }
                }
            } else {
                StoreRecoveryView()
            }
        }
        .defaultSize(MFLayout.defaultWindow)
        .windowToolbarStyle(.unified(showsTitle: false))
        .commands {
            if let runtime = delegate.runtime {
                let lock = runtime.services.appLock
                ShellCommands(model: shell, updates: runtime.services.updates, lock: lock)
                CommandGroup(after: .newItem) {
                    LockedMenuItem(lock: lock) {
                        Button("Ask About Sources…") {
                            runtime.review.enqueue(.empty, services: runtime.services, chat: runtime.chat)
                        }
                    }
                }
                VoiceCommands(voice: runtime.voice, shell: shell, lock: lock)
            }
        }

        // While a meeting records: the time, Open, Pause or Resume, Stop (D7).
        MenuBarExtra(isInserted: Binding(get: { delegate.runtime?.voice.liveMeeting != nil }, set: { _ in })) {
            if let runtime = delegate.runtime {
                RecordingMenuBarContent(runtime: runtime, shell: shell)
            }
        } label: {
            if let live = delegate.runtime?.voice.liveMeeting {
                RecordingMenuLabel(live: live, clock: recordingClock)
            }
        }

        // The menu-bar extra: engine state at a glance and quick actions,
        // over the same AppServices as the window.
        MenuBarExtra(isInserted: .constant(delegate.runtime != nil)) {
            if let runtime = delegate.runtime {
                MenuBarContent(runtime: runtime, shell: shell)
            }
        } label: {
            if let runtime = delegate.runtime {
                MenuBarLabel(model: runtime.menuBar)
            }
        }
        .menuBarExtraStyle(.menu)
    }
}

/// A failed database open creates no app services, menu extras or shortcuts.
/// The next launch retries the original store without deleting or replacing it.
struct StoreRecoveryView: View {
    static let title = "Mference couldn’t open your local data"
    static let detail = "To protect your chats and notes, Mference stopped before opening the workspace. Quit Mference, check free disk space and access to your home folder, then reopen the app. If this continues, keep your data in place and contact support."

    var body: some View {
        ContentUnavailableView {
            Label(Self.title, systemImage: "externaldrive.badge.exclamationmark")
        } description: {
            Text(Self.detail)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: 440)
                .textSelection(.enabled)
        } actions: {
            Button("Quit Mference") { NSApp.terminate(nil) }
                .keyboardShortcut(.defaultAction)
        }
        .padding()
        .frame(minWidth: 460, minHeight: 350)
    }
}

/// The recording item's menu. Its label stays as it is while Mference is
/// locked, so nobody is recorded without a sign of it.
private struct RecordingMenuBarContent: View {
    let runtime: AppRuntime
    let shell: ShellModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        let voice = runtime.voice
        if let live = voice.liveMeeting {
            if runtime.services.appLock.isLocked {
                LockedMenuBarMenu(open: showWindow,
                                  stopRecording: { Task { await voice.recordingControls?.stopRecording() } },
                                  quit: { NSApp.terminate(nil) })
            } else {
                RecordingMenuContent(live: live, controls: voice.recordingControls,
                                     callAudioHint: voice.callAudioHint.map { message in
                                         .init(message: message, openSettings: { voice.openCallAudioSettings() },
                                               dismiss: { voice.dismissCallAudioHint() })
                                     }) {
                    showWindow()
                    shell.show(.notes)
                    voice.openLiveMeeting()
                }
            }
        }
    }

    private func showWindow() {
        openWindow(id: "main")
        NSApp.activate()
    }
}

/// The menu's content, with the actions pointed at the window, the chat and
/// the app's quit sequence.
private struct MenuBarContent: View {
    let runtime: AppRuntime
    let shell: ShellModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        if runtime.services.appLock.isLocked {
            LockedMenuBarMenu(open: showWindow, quit: { NSApplication.shared.terminate(nil) })
        } else {
            menu
        }
    }

    private var menu: some View {
        MenuBarMenu(model: runtime.menuBar, library: runtime.screenModels.library,
                    settings: runtime.services.settings,
                    actions: MenuBarActions(
                        openWindow: showWindow,
                        newChat: {
                            if !runtime.chat.keepUnsentReview() { runtime.chat.newChat() }
                            shell.show(.chat)
                            showWindow()
                        },
                        newPrivateChat: {
                            if !runtime.chat.keepUnsentReview() { runtime.chat.newChat(isPrivate: true) }
                            shell.show(.chat)
                            showWindow()
                        },
                        selectModel: { runtime.chat.selectModel($0) },
                        openSettings: {
                            shell.show(.settings)
                            showWindow()
                        },
                        // Runs applicationShouldTerminate, so the quit
                        // sequence (web, Find, then engine) runs as from ⌘Q.
                        quit: { NSApplication.shared.terminate(nil) }))
    }

    private func showWindow() {
        openWindow(id: "main")
        NSApplication.shared.activate()
    }
}
