import AppKit
import EventKit
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Both illustrations have the same horizon and a quiet area for text.
struct Landscape: View {
    @Environment(\.colorScheme) private var scheme
    var fades = true
    @AppStorage("workspace.hideArtwork") private var hideArtwork = false

    private static let morning = load("Morning")
    private static let moonrise = load("Moonrise")

    static func load(_ name: String) -> NSImage? {
        if let url = Bundle.main.url(forResource: name, withExtension: "png", subdirectory: "Scenery") {
            return NSImage(contentsOf: url)
        }
        #if DEBUG
        // SwiftPM test runners don't have the app's Resources folder.
        let app = URL(filePath: #filePath)
            .deletingLastPathComponent()  // Shell
            .deletingLastPathComponent()  // MferenceAppUI
            .deletingLastPathComponent()  // Sources
            .deletingLastPathComponent()  // App
        return NSImage(contentsOf: app.appending(path: "Resources/Scenery/\(name).png"))
        #else
        return nil
        #endif
    }

    var body: some View {
        GeometryReader { proxy in
            if !hideArtwork, let artwork = scheme == .dark ? Self.moonrise : Self.morning {
                Image(nsImage: artwork)
                    .resizable()
                    .scaledToFill()
                    .frame(width: proxy.size.width, height: proxy.size.height, alignment: .top)
                    .clipped()
                    .mask(LinearGradient(stops: [.init(color: .black, location: 0.62),
                                                .init(color: fades ? .clear : .black, location: 1)],
                                         startPoint: .top, endPoint: .bottom))
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

struct WorkspaceRow: View {
    let symbol: String
    let title: String
    let detail: String
    var tint = MFColor.accent
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: MFSpacing.m) {
                Image(systemName: symbol)
                    .font(MFFont.sectionTitle)
                    .foregroundStyle(tint)
                    .frame(width: 38, height: 38)
                    .background(tint.opacity(0.1), in: RoundedRectangle(cornerRadius: MFRadius.m))
                VStack(alignment: .leading, spacing: MFSpacing.xs) {
                    Text(title).font(MFFont.bodyEmphasis).foregroundStyle(MFColor.ink)
                    Text(detail).font(MFFont.callout).foregroundStyle(MFColor.secondary)
                }
                .lineLimit(1)
                Spacer(minLength: MFSpacing.s)
                Image(systemName: "chevron.right").font(MFFont.caption).foregroundStyle(MFColor.tertiary)
            }
            .padding(.vertical, MFSpacing.comfortable)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        Divider()
    }
}

struct TodayBoard: View {
    @Environment(ShellModel.self) private var shell: ShellModel?
    @Environment(CalendarWeekModel.self) private var calendar: CalendarWeekModel?
    @Environment(MailInboxModel.self) private var mail: MailInboxModel?
    @Environment(VoiceModels.self) private var voice: VoiceModels?
    @AppStorage("today.showCalendar") private var showCalendar = true
    @AppStorage("today.showMail") private var showMail = true
    @AppStorage("today.showNotes") private var showNotes = true
    @AppStorage("today.showTodos") private var showTodos = true

    var body: some View {
        ScrollView {
            HStack(alignment: .top, spacing: MFSpacing.xxl) {
                VStack(alignment: .leading, spacing: 0) {
                    HStack {
                        Text("For you").font(MFFont.title)
                        Spacer()
                        Menu {
                            Toggle("Inbox", isOn: $showMail)
                            Toggle("Meetings", isOn: $showNotes)
                            Toggle("Errands", isOn: $showTodos)
                            Toggle("Schedule", isOn: $showCalendar)
                        } label: {
                            Image(systemName: "slider.horizontal.3")
                        }
                        .menuStyle(.borderlessButton)
                        .fixedSize()
                        .accessibilityLabel("Choose what appears on Today")
                    }
                    .frame(height: MFSpacing.xxl)
                    .padding(.bottom, MFSpacing.s)
                    Divider()
                    if showMail {
                        WorkspaceRow(symbol: "envelope", title: "Catch up on mail", detail: mailDetail,
                                     tint: MFColor.mail) { shell?.show(.mail) }
                    }
                    if showNotes {
                        WorkspaceRow(symbol: "waveform", title: voice?.isMeetingActive == true ? "Return to recording" : "Meetings",
                                     detail: "Record, transcribe or review notes", tint: MFColor.preview) {
                            if let voice, voice.isMeetingActive {
                                shell?.show(.notes)
                                voice.openLiveMeeting()
                            } else { shell?.show(.meetings) }
                        }
                    }
                    if showTodos {
                        let items = calendar?.sortedTodos.filter { !$0.isDone } ?? []
                        WorkspaceRow(symbol: "checklist", title: items.first?.title ?? "Plan your errands",
                                     detail: items.isEmpty ? "Add a to-do" : "\(items.count) open · Errands") {
                            shell?.show(.errands)
                        }
                    }
                    WorkspaceRow(symbol: "doc.text.magnifyingglass", title: "Find on this Mac",
                                 detail: "Search your indexed files and photos", tint: MFColor.find) {
                        shell?.show(.find)
                    }
                }
                .frame(maxWidth: .infinity)
                if showCalendar, let calendar {
                    ScheduleBoard(model: calendar)
                        .frame(maxWidth: .infinity)
                }
            }
            .foregroundStyle(MFColor.ink)
            .frame(maxWidth: MFLayout.contentMaxWidth)
            .padding(.horizontal, MFSpacing.xxl)
            .padding(.vertical, MFSpacing.l)
            .frame(maxWidth: .infinity)
        }
    }

    /// Never open the mail database simply to populate a greeting.
    private var mailDetail: String {
        guard let mail, mail.folder == .favorite(.inbox), mail.lastRefreshed != nil else { return "Open your inbox" }
        return "\(mail.unreadInFolder) unread · Last refresh"
    }
}

private struct ScheduleBoard: View {
    let model: CalendarWeekModel
    @Environment(ShellModel.self) private var shell: ShellModel?
    @State private var chosen: Date?
    @State private var events: [CalendarEvent] = []
    @State private var failed = false
    @State private var refresh = 0
    @State private var loading = true

    @State private var showingFocus = false
    @State private var addedFocus: CalendarEvent?
    @State private var undoing = false
    @State private var undoFailed = false
    private var selected: Date { chosen ?? model.today }

    private var focusStart: Date? {
        guard let interval = model.calendar.dateInterval(of: .day, for: selected) else { return nil }
        let day = WeekSnapshot(interval: interval, now: model.currentTime, calendar: model.calendar,
                               events: events, todos: [])
        return WeekFacts.openBlocks(on: selected, in: day, minimumMinutes: 60).first?.start
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("Schedule").font(MFFont.title)
                Spacer()
                Button("Calendar", systemImage: "arrow.up.right") { openDay() }
                    .buttonStyle(.plain).font(MFFont.calloutEmphasis).foregroundStyle(MFColor.accent)
            }
            .frame(height: MFSpacing.xxl)
            .padding(.bottom, MFSpacing.s)
            Divider()
            HStack(spacing: MFSpacing.xs) {
                ForEach(0..<7, id: \.self) { offset in
                    if let day = model.calendar.date(byAdding: .day, value: offset, to: model.today) {
                        let current = model.calendar.isDate(day, inSameDayAs: selected)
                        Button {
                            chosen = day
                        } label: {
                            VStack(spacing: MFSpacing.xs) {
                                Text(day.formatted(.dateTime.weekday(.abbreviated))).font(MFFont.caption)
                                Text(day.formatted(.dateTime.day())).font(MFFont.headline)
                            }
                            .foregroundStyle(current ? MFColor.onInk : MFColor.secondary)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, MFSpacing.s)
                            .background(current ? MFColor.accentStrong : .clear, in: RoundedRectangle(cornerRadius: MFRadius.m))
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityAddTraits(current ? .isSelected : [])
                    }
                }
            }
            .padding(.vertical, MFSpacing.m)
            if loading {
                ProgressView().controlSize(.small)
            } else if model.access != .granted || failed {
                WorkspaceRow(symbol: "calendar", title: "Open Calendar",
                             detail: failed ? "Couldn’t refresh your schedule" : "Review access to your schedule") { openDay() }
            } else if events.isEmpty {
                Text("No events scheduled.").font(MFFont.body).foregroundStyle(MFColor.secondary)
                    .padding(.vertical, MFSpacing.m)
            } else {
                ForEach(events) { event in
                    Button {
                        openDay()
                    } label: {
                        HStack(spacing: MFSpacing.m) {
                            Text(event.isAllDay ? "All day" : event.start.formatted(date: .omitted, time: .shortened))
                                .font(MFFont.caption).monospacedDigit().foregroundStyle(MFColor.secondary)
                                .frame(width: 74, alignment: .leading)
                            Capsule().fill(MFColor.accent).frame(width: 3, height: 20)
                            Text(event.title).font(MFFont.bodySmallEmphasis).lineLimit(1)
                            Spacer(minLength: 0)
                            if !event.isAllDay, event.end > event.start {
                                Text(Duration.seconds(event.end.timeIntervalSince(event.start))
                                    .formatted(.units(allowed: [.hours, .minutes], width: .narrow)))
                                    .font(MFFont.caption).foregroundStyle(MFColor.secondary).fixedSize()
                            }
                        }
                        .padding(.vertical, MFSpacing.m)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }
            }
            if let addedFocus {
                HStack {
                    Text(undoFailed ? "Couldn’t undo. Check Calendar." : "Added “\(addedFocus.title)”")
                        .lineLimit(1)
                    Spacer()
                    Button("Undo") {
                        undoing = true
                        Task {
                            undoFailed = !(await model.deleteEvent(addedFocus))
                            if !undoFailed { self.addedFocus = nil }
                            undoing = false
                            refresh += 1
                        }
                    }
                    .disabled(undoing)
                    Button("Dismiss", systemImage: "xmark") { self.addedFocus = nil }
                        .labelStyle(.iconOnly)
                        .disabled(undoing)
                }
                .padding(.vertical, MFSpacing.m)
            } else if !loading, !failed, model.access == .granted, let focusStart {
                Button("Plan a focus hour at \(focusStart.formatted(date: .omitted, time: .shortened))",
                       systemImage: "timer") { showingFocus = true }
                    .buttonStyle(.appleSecondary)
                    .popover(isPresented: $showingFocus) {
                        NewEventForm(model: model, start: focusStart, onFocusAdded: { event in
                            undoFailed = false
                            addedFocus = event
                            refresh += 1
                        }) { showingFocus = false }
                    }
                    .padding(.vertical, MFSpacing.s)
            }
        }
        .task(id: refresh) {
            loading = true
            await model.refreshAccess()
            guard !Task.isCancelled else { return }
            await update()
        }
        .onChange(of: chosen) { refresh += 1 }
        .onReceive(NotificationCenter.default.publisher(for: .EKEventStoreChanged)) { _ in refresh += 1 }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if selected < model.today { chosen = nil }
            refresh += 1
        }
    }

    private func update() async {
        guard let interval = model.calendar.dateInterval(of: .day, for: selected) else { return }
        do {
            let result = try await model.events(in: interval)
            guard !Task.isCancelled else { return }
            failed = false
            events = result.sorted { $0.start < $1.start }
        } catch {
            guard !Task.isCancelled else { return }
            failed = true
            events = []
        }
        loading = false
    }

    private func openDay() {
        let day = selected
        shell?.show(.calendar)
        Task { await model.open(day, in: .day) }
    }
}
