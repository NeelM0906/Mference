import AppKit
import EventKit
import MferenceAppCore
import MferenceDesign
import SwiftUI

struct MeetingsHome: View {
    @Environment(ScreenModels.self) private var screens: ScreenModels?
    @Environment(ShellModel.self) private var shell: ShellModel?
    @Environment(VoiceModels.self) private var voice: VoiceModels?
    @State private var query = ""
    @State private var scope = NoteScope.meetings
    @State private var recordings: [Note] = []
    @State private var failure: String?
    @State private var upcoming: CalendarEvent?
    @State private var refresh = 0
    @Environment(CalendarWeekModel.self) private var calendar: CalendarWeekModel?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: MFSpacing.xl) {
                VStack(alignment: .leading, spacing: MFSpacing.m) {
                    Text("Meetings").font(MFFont.workspaceTitle)
                    if let upcoming {
                        Text("UP NEXT · \(upcoming.start.formatted(date: .omitted, time: .shortened))")
                            .font(MFFont.sectionHeader).foregroundStyle(MFColor.secondary)
                        Text(upcoming.title).font(MFFont.largeTitle).lineLimit(2)
                            .frame(maxWidth: 420, alignment: .leading)
                    } else {
                        Text("Record a conversation or transcribe a file.")
                            .font(MFFont.body).foregroundStyle(MFColor.secondary)
                    }
                    if let voice {
                        HStack(spacing: MFSpacing.s) {
                            Button(voice.isMeetingActive ? "Open recording" : "Record meeting", systemImage: "mic") {
                                shell?.show(.notes)
                                voice.recordMeeting()
                            }
                            .buttonStyle(.mfPrimary)
                            Button("Transcribe file", systemImage: "waveform") {
                                shell?.show(.notes)
                                voice.transcribeFiles()
                            }
                            .buttonStyle(.mfSecondary)
                        }
                        .padding(.top, MFSpacing.m)
                    }
                }
                .padding(MFSpacing.xxl)
                .frame(maxWidth: .infinity, minHeight: 234, alignment: .leading)
                .background { Landscape(fades: false) }
                .clipShape(RoundedRectangle(cornerRadius: MFRadius.xl))
                HStack {
                    Picker("Source", selection: $scope) {
                        Text("Recordings").tag(NoteScope.meetings)
                        Text("Imported files").tag(NoteScope.audioTranscripts)
                    }
                    .pickerStyle(.segmented).labelsHidden().fixedSize()
                    Spacer()
                    TextField("Search transcripts", text: $query)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 270)
                    if !query.isEmpty {
                        Button("Clear search", systemImage: "xmark.circle.fill") { query = "" }
                            .labelStyle(.iconOnly).buttonStyle(.plain).foregroundStyle(MFColor.secondary)
                    }
                }
                if let failure {
                    Text(failure).foregroundStyle(MFColor.danger)
                } else if recordings.isEmpty {
                    let imported = scope == .audioTranscripts
                    ContentUnavailableView {
                        Label(query.isEmpty ? (imported ? "No imported files" : "No recordings yet") : "No matching transcripts",
                              systemImage: imported ? "doc.badge.plus" : "waveform")
                    } description: {
                        Text(!query.isEmpty ? "Try another phrase or clear the search."
                             : imported ? "Drop audio or video here, or choose Transcribe file."
                             : "Choose Record meeting to start. The transcript will also appear in Notes.")
                    }
                } else if let notes = screens?.notes {
                    LazyVStack(spacing: 0) {
                        ForEach(recordings) { note in
                            WorkspaceRow(symbol: "waveform", title: notes.title(of: note),
                                         detail: note.updatedAt.formatted(date: .abbreviated, time: .shortened)) {
                                notes.open(noteID: note.id)
                                shell?.show(.notes)
                            }
                        }
                    }
                }
            }
            .foregroundStyle(MFColor.ink)
            .frame(maxWidth: MFLayout.contentMaxWidth)
            .padding(MFSpacing.xxl)
            .frame(maxWidth: .infinity)
        }
        .background(MFColor.surface)
        .task(id: Lookup(scope: scope, query: query, revision: screens?.notes?.store.revision)) {
            if !query.isEmpty { try? await Task.sleep(for: .milliseconds(180)) }
            guard !Task.isCancelled else { return }
            do {
                recordings = try screens?.notes?.store.notes(in: scope, matching: query) ?? []
                failure = nil
            } catch {
                recordings = []
                failure = error.localizedDescription
            }
        }
        .task(id: refresh) {
            guard let calendar else { return }
            await calendar.refreshAccess()
            let now = calendar.currentTime
            guard let today = calendar.calendar.dateInterval(of: .day, for: now) else { return }
            let events = (try? await calendar.events(in: today)) ?? []
            guard !Task.isCancelled else { return }
            upcoming = events.filter { !$0.isAllDay && $0.start > now }.min { $0.start < $1.start }
        }
        .onReceive(NotificationCenter.default.publisher(for: .EKEventStoreChanged)) { _ in refresh += 1 }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in refresh += 1 }
        .dropDestination(for: URL.self) { (urls: [URL], _: CGPoint) -> Bool in
            guard voice?.transcribe(urls) == true else { return false }
            shell?.show(.notes)
            return true
        }
    }

    private struct Lookup: Equatable {
        let scope: NoteScope
        let query: String
        let revision: Int?
    }
}

struct ErrandsHome: View {
    let model: CalendarWeekModel

    var body: some View {
        VStack(spacing: 0) {
            if let error = model.errorMessage {
                HStack {
                    Text(error).foregroundStyle(MFColor.danger)
                    Button("Dismiss") { model.clearError() }
                }
            }
            TodoList(model: model, standalone: true)
        }
        .padding(MFSpacing.xl)
        .frame(maxWidth: ChatMetrics.columnWidth)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(MFColor.surface)
        .task { await model.syncRemindersQuietly() }
        .onReceive(NotificationCenter.default.publisher(for: .EKEventStoreChanged)) { _ in
            Task { await model.syncRemindersQuietly() }
        }
    }
}
