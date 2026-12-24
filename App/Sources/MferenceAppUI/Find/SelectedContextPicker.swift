import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Offer only items already visible in Mail or Calendar. Re-read the exact
/// choice on Add and reuse, without prompts or account refreshes.
struct SelectedContextPicker: View {
    let services: AppServices
    let add: (SelectedInput) -> Void
    @Environment(\.dismiss) private var dismiss

    private enum Section: String, CaseIterable {
        case notes = "Notes & meetings", mail = "Mail", calendar = "Calendar"
    }
    @State private var section = Section.notes
    @State private var query = ""
    @State private var request: UUID?
    @State private var items: [SelectedInput] = []
    @State private var preview: SelectedInput?
    @State private var message: String?
    @State private var adding = false

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text("Choose a source").font(MFFont.title).accessibilityAddTraits(.isHeader)
            if let preview {
                let source = preview.source
                Text(verbatim: source.title).font(MFFont.headline)
                Text(verbatim: source.locator).font(MFFont.caption).foregroundStyle(MFColor.secondary)
                if source.isPartial {
                    Text("Only part of this source is available.").foregroundStyle(MFColor.preview)
                }
                MFScroll {
                    Text(verbatim: source.text).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                Picker("Source", selection: $section) {
                    ForEach(Section.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .onChange(of: section) {
                    reset()
                    if section != .notes { request = UUID() }
                }
                search
            }
            if let message {
                Text(message).font(MFFont.callout).foregroundStyle(MFColor.secondary)
            }
            Divider()
            HStack {
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction).buttonStyle(.mfQuiet)
                Spacer()
                if preview != nil {
                    Button("Back") {
                        preview = nil
                        message = nil
                    }.buttonStyle(.mfSecondary)
                    Button("Add source") { adding = true }
                        .keyboardShortcut(.defaultAction)
                        .buttonStyle(.mfPrimary)
                }
            }
            .disabled(adding)
        }
        .font(MFFont.body)
        .foregroundStyle(MFColor.ink)
        .padding(MFSpacing.roomy)
        .frame(width: FindMetrics.setupMaxWidth, height: FindMetrics.setupSideWidth)
        .background(MFColor.surface)
        .task(id: request) {
            guard let request else { return }
            await load(request)
        }
        .task(id: adding) {
            guard adding, let preview else { return }
            defer { adding = false }
            let valid = await preview.validate()
            guard !Task.isCancelled else { return }
            guard valid else {
                message = "The source changed or is unavailable. Select it again."
                return
            }
            add(preview)
            dismiss()
        }
    }

    @ViewBuilder private var search: some View {
        if section == .notes {
            HStack {
                TextField("Search notes or transcripts", text: $query)
                    .onSubmit { request = UUID() }
                    .onChange(of: query) { reset() }
                Button("Search") { request = UUID() }
                    .buttonStyle(.mfSecondary)
                    .disabled(query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        } else {
            Text(section == .mail ? "Message open in Mail" : "Events on the day selected in Calendar")
                .font(MFFont.callout).foregroundStyle(MFColor.secondary)
        }
        MFScroll {
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                ForEach(items, id: \.source.id) { item in
                    Button {
                        preview = item
                    } label: {
                        VStack(alignment: .leading, spacing: MFSpacing.xs) {
                            Text(verbatim: item.source.title).font(MFFont.rowTitle)
                            Text(verbatim: item.source.locator).font(MFFont.caption)
                            Text(verbatim: String(item.source.text.prefix(200))).lineLimit(2)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(MFSpacing.s)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityHint("Inspect this source before adding it.")
                    Divider()
                }
            }
        }
    }

    private func reset() {
        request = nil
        items = []
        message = nil
    }

    private func load(_ token: UUID) async {
        let results: [SelectedInput]
        let empty: String
        switch section {
        case .notes:
            do {
                let hits = try await services.notes.reviewExcerpts(query)
                results = hits.compactMap { Self.noteInput($0, in: services.notes) }
                empty = "No matching note lines or final transcript segments."
            } catch {
                results = []
                empty = "Couldn’t read those notes. Try searching again."
            }
        case .mail:
            let item = await Self.mailInput(services.apple?.mail, permissions: services.permissions)
            results = item.map { [$0] } ?? []
            empty = "Open a readable message in Mference’s Mail view first."
        case .calendar:
            results = await Self.eventInputs(services.apple?.calendar, permissions: services.permissions)
            empty = "Choose a day with events in Mference’s Calendar view first."
        }
        guard !Task.isCancelled, token == request else { return }
        items = results
        message = results.isEmpty ? empty : nil
    }
}

extension SelectedContextPicker {
    static func noteInput(_ excerpt: ReviewExcerpt, in store: NoteStore) -> SelectedInput? {
        guard let location = excerpt.reviewLocation else { return nil }
        let id = UUID()
        @MainActor func read() -> SelectedSource? {
            guard let hit = ReviewExcerpt.current(location, in: store),
                  let note = try? store.note(id: location.note) else { return nil }
            switch location.position {
            case .line(let line):
                return SelectedContext.note(store.document(of: note), noteID: note.id,
                                            title: hit.hit.title, line: line, id: id)
            case .transcript(let segmentID, _):
                // current() has already rejected duplicate and non-final segments.
                guard let segment = NoteSearch.transcript(note.recording?.transcriptJSON)
                    .first(where: { $0.id == segmentID }) else { return nil }
                return SelectedContext.transcript(segment, noteID: note.id, title: hit.hit.title, id: id)
            }
        }
        guard excerpt.isCurrent(in: store), let source = read(),
              source.text.utf8.elementsEqual(excerpt.hit.snippet.utf8) else { return nil }
        return SelectedInput(source: source, isCurrent: { source == read() },
                             validate: { source == read() })
    }

    static func mailInput(_ mail: MailInboxModel?, permissions: any PermissionBroker) async -> SelectedInput? {
        guard let mail, case .available = mail.status, mail.replySourceReady, let selected = mail.selected,
              await permissions.state(of: .fullDiskAccess) == .granted else { return nil }
        let id = UUID()
        @MainActor func read() -> SelectedSource? {
            // A deleted message can remain selected after the list refreshes.
            guard case .available = mail.status, mail.errorMessage == nil, mail.replySourceReady,
                  let message = mail.selected, message.occurrence == selected.occurrence,
                  mail.messages.count(where: { $0.occurrence == message.occurrence }) == 1 else { return nil }
            return SelectedContext.mail(message, body: mail.body, bodyReady: mail.replySourceReady, id: id)
        }
        guard let source = read() else { return nil }
        return SelectedInput(source: source, isCurrent: { source == read() }, hasAccess: {
            await permissions.state(of: .fullDiskAccess) == .granted
        }, validate: {
            guard await permissions.state(of: .fullDiskAccess) == .granted, source == read(),
                  let current = await mail.selectedBodyWithoutAsking(selected.occurrence),
                  await permissions.state(of: .fullDiskAccess) == .granted, !Task.isCancelled,
                  source == read() else { return false }
            return source == SelectedContext.mail(selected, body: current, bodyReady: true, id: id)
        })
    }

    static func eventInputs(_ calendar: CalendarWeekModel?, permissions: any PermissionBroker) async -> [SelectedInput] {
        guard let calendar, calendar.access == .granted,
              await permissions.state(of: .calendar) == .granted,
              calendar.access == .granted, calendar.errorMessage == nil else { return [] }
        let events = calendar.events(on: calendar.selectedDate)
        let groups = Dictionary(grouping: events, by: \.reference)
        return events.compactMap { event in
            let ref = event.reference
            guard groups[ref]?.count == 1, let source = SelectedContext.event(event, id: UUID()) else { return nil }
            @MainActor func stillSelected() -> Bool {
                guard calendar.access == .granted, calendar.errorMessage == nil else { return false }
                let current = calendar.events(on: calendar.selectedDate).filter { $0.reference == ref }
                guard current.count == 1, let event = current.first else { return false }
                return source == SelectedContext.event(event, id: source.id)
            }
            return SelectedInput(source: source, isCurrent: stillSelected, hasAccess: {
                await permissions.state(of: .calendar) == .granted
            }, validate: {
                guard await permissions.state(of: .calendar) == .granted, stillSelected(),
                      !Task.isCancelled, let fresh = await calendar.eventWithoutAsking(ref),
                      await permissions.state(of: .calendar) == .granted, !Task.isCancelled else { return false }
                return stillSelected() && source == SelectedContext.event(fresh, id: source.id)
            })
        }
    }
}
