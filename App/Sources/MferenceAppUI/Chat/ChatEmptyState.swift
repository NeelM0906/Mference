import Foundation
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Only a submitted message or an answer can replace Today with the thread.
/// Draft changes, menus and validation errors leave its geometry intact.
enum ChatEmptyLayout {
    @MainActor static func isCentered(_ model: ChatViewModel) -> Bool {
        model.messages.isEmpty && model.visibleStreaming == nil
    }
}

/// Mference's greeting over an empty chat: a few lines per time of day,
/// picked by the day of the year, so a given day and time of day always read
/// the same.
enum ChatGreeting {
    enum Bucket: CaseIterable { case morning, afternoon, evening, late }

    static func bucket(hour: Int) -> Bucket {
        switch hour {
        case 5..<12: .morning
        case 12..<17: .afternoon
        case 17..<22: .evening
        default: .late
        }
    }

    static func lines(for bucket: Bucket) -> [String] {
        switch bucket {
        case .morning: ["Good morning. Where shall we start?", "Morning. What's first today?"]
        case .afternoon: ["Good afternoon. What can I help with?", "Afternoon. What are we working on?"]
        case .evening: ["Good evening. What's on your mind?", "Evening. What can I help with?"]
        case .late: ["Late one tonight. What are we working on?", "Still up? What's on your mind?"]
        }
    }

    static func line(at date: Date, calendar: Calendar = .current) -> String {
        let lines = lines(for: bucket(hour: calendar.component(.hour, from: date)))
        let day = calendar.ordinality(of: .day, in: .year, for: date) ?? 0
        return lines[day % lines.count]
    }
}

/// The greeting and the chat's privacy line, above the centered composer.
struct ChatGreetingView: View {
    let model: ChatViewModel
    let openModelLibrary: () -> Void
    @Environment(\.colorScheme) private var scheme
    @Environment(ScreenModels.self) private var screens: ScreenModels?

    private var name: String {
        #if DEBUG
        // A recorded fixture run must not show the Mac user's name.
        if model.service is ScriptedEngineService { return "" }
        #endif
        return NSFullUserName().split(separator: " ").first.map(String.init) ?? ""
    }

    var body: some View {
        let date = model.now()
        let hour = Calendar.current.component(.hour, from: date)
        let salutation = hour < 5 || hour >= 17 ? "Good evening" : hour < 12 ? "Good morning" : "Good afternoon"
        let name = self.name
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            Label(date.formatted(.dateTime.weekday(.wide).month(.wide).day()),
                  systemImage: scheme == .dark ? "moon.stars" : "sun.max")
                .font(MFFont.bodyEmphasis)
                .foregroundStyle(MFColor.secondary)
            HStack(spacing: 0) {
                Text(name.isEmpty ? salutation + "." : salutation + ", ")
                if !name.isEmpty { Text(name + ".").italic() }
            }
            .font(MFFont.greeting)
            .lineLimit(1)
            .minimumScaleFactor(0.65)
            .foregroundStyle(MFColor.ink)
            if model.isReadingFirstModelList {
                Text("Checking local models. You can start writing now.")
                    .font(MFFont.body)
                    .foregroundStyle(MFColor.secondary)
            } else if model.needsFirstModel {
                let entry = screens?.library?.entries.first { $0.id == model.model.modelID }
                Text(setupMessage(entry))
                    .font(MFFont.body)
                    .foregroundStyle(MFColor.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Manage models", action: openModelLibrary)
                    .buttonStyle(.link)
            } else {
                Text(EmptyChat.subtitle(model))
                    .font(MFFont.body)
                    .foregroundStyle(MFColor.secondary)
            }
        }
        .accessibilityElement(children: model.needsFirstModel ? .contain : .combine)
    }

    private func setupMessage(_ entry: ModelEntry?) -> String {
        Self.setupText(for: model.model, state: entry?.state, option: model.option(for: model.model))
    }

    static func setupText(for model: AppModel, state: ModelEntryState?, option: ModelOption? = nil) -> String {
        let name = model.name
        if case .notInstalled(let reason) = option?.availability {
            if option?.isMemoryLimited == true { return "\(reason) You can keep your draft open while you check Models." }
            if UnusableInstall.isUnusable(reason) {
                return "Check \(name) in Models. You can keep writing while you resolve the file problem."
            }
        }
        if model == .gemma4_12b || model == .k2Horizon_3_7b {
            switch state {
            case .loading:
                return "\(name) is starting. You can keep writing."
            case .loadFailed:
                return "\(name) couldn’t start. Close other apps to free memory and try again in Models."
            case .notInstalled, nil:
                guard option != nil else { return "Check Models to see what’s available on this Mac. You can keep writing." }
                return "Download \(name) in Models to start chatting. You can start writing now."
            default:
                break
            }
        }
        switch state {
        case .downloading(let progress):
            let percent = MFProgress.percent(progress.fraction)
            if percent == 100 { return "Checking \(name). You can write while you wait." }
            return "Downloading \(name)\(percent.map { " · \($0)%" } ?? ""). You can write while you wait."
        case .paused:
            return "\(name) is paused. Resume the download in Models to send your message."
        case .downloadFailed:
            return "\(name) didn’t finish downloading. Retry in Models to send your message."
        default:
            return "Choose a model to send your first message. You can start writing now."
        }
    }
}
