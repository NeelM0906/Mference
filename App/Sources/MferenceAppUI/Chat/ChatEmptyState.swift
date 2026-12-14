import Foundation
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// A new chat opens as one centered group, a short greeting right above the
/// composer (and its metrics row); from the first message on, the list fills
/// the area and the composer sits at the bottom. No starter chips (owner
/// decisions 2026-12-10).
enum ChatEmptyLayout {
    /// What fills the chat area under the title bar, top to bottom.
    enum Part: Equatable { case space, greeting, messages, composer }

    /// No message, no answer being written and no error line to show.
    @MainActor static func isCentered(_ model: ChatViewModel) -> Bool {
        model.messages.isEmpty && model.visibleStreaming == nil && model.errorMessage == nil
    }

    @MainActor static func parts(_ model: ChatViewModel) -> [Part] {
        isCentered(model) ? [.space, .greeting, .composer, .space] : [.messages, .composer]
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
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let date = model.now()
        let hour = Calendar.current.component(.hour, from: date)
        let salutation = hour < 5 || hour >= 17 ? "Good evening" : hour < 12 ? "Good morning" : "Good afternoon"
        let name = NSFullUserName().split(separator: " ").first.map(String.init) ?? ""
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
            Text(EmptyChat.subtitle(model))
                .font(MFFont.body)
                .foregroundStyle(MFColor.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}
