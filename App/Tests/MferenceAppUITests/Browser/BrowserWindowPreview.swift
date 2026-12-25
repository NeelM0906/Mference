import AppKit
import MferenceAppCore
import MferenceDesign
import Observation
import SwiftUI

/// An errand made up for the pictures and tests. It records the presses.
@MainActor @Observable
final class PreviewBrowserErrand: BrowserWindowModel {
    var pageView: NSView? = NSHostingView(rootView: PreviewBookingPage())
    var site: String? = "trattoria-lume.example"
    var path = "/book"
    var isSecure = true
    var canGoBack = true
    var title = "Booking a table for two"
    var detail: String? = "Friday, January 8 at 7 PM"
    var steps: [BrowserStep] = [
        BrowserStep(id: 1, text: "Opened trattoria-lume.example", state: .done), BrowserStep(id: 2, text: "Chose the date, time and guests", state: .done),
        BrowserStep(id: 3, text: "Filled in your name and phone", state: .done), BrowserStep(id: 4, text: "Waiting for you", state: .waiting),
    ]
    var marks: [BrowserMark] = PreviewBookingPage.marks
    var phase: BrowserPhase
    private(set) var pressed: [String] = []

    init(_ phase: BrowserPhase = .asking) {
        self.phase = phase
        switch phase {
        case .asking: break
        case .working: steps[3] = BrowserStep(id: 4, text: "Reading the page", state: .now)
        case .personHasPage: steps[3] = BrowserStep(id: 4, text: "You took over", state: .waiting)
        case .finished: steps[3] = BrowserStep(id: 4, text: "Booked", state: .done)
        case .stopped: steps[3] = BrowserStep(id: 4, text: "You stopped this", state: .failed)
        }
    }

    func goBack() { pressed.append("back") }
    func takeOver() { pressed.append("takeOver"); phase = .personHasPage }
    func handBack() { pressed.append("handBack"); phase = .working }
    func stop() { pressed.append("stop"); phase = .stopped }
}

/// A restaurant's page as a site would draw it, in its own colors.
struct PreviewBookingPage: View {
    static let fields = [("Date", "Friday, January 8"), ("Time", "7:00 PM"), ("Guests", "2"), ("Name", "Alex Rivera"), ("Phone", "(555) 010-0142")]
    static let marks = [CGPoint(x: 44, y: 166), CGPoint(x: 256, y: 166), CGPoint(x: 468, y: 166), CGPoint(x: 44, y: 248), CGPoint(x: 256, y: 248)]
        .enumerated().map { BrowserMark(number: $0 + 1, corner: $1) } + [BrowserMark(number: 6, corner: CGPoint(x: 44, y: 312), isCurrent: true)]

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.white
            HStack(alignment: .firstTextBaseline, spacing: 20) {
                Text("Trattoria Lume").font(.system(size: 22, weight: .semibold))
                ForEach(["Menu", "Visit", "Book a table"], id: \.self, content: Text.init)
            }.offset(x: 44, y: 36)
            Text("Book a table").font(.system(size: 30, weight: .semibold)).offset(x: 44, y: 84)
            ForEach(Array(Self.fields.enumerated()), id: \.offset) { index, field in
                VStack(alignment: .leading, spacing: 5) {
                    Text(field.0).font(.system(size: 13)).frame(height: 17)
                    Text(field.1).font(.system(size: 14)).padding(.horizontal, 12).frame(width: 194, height: 40, alignment: .leading)
                        .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(Color(white: 0.8)))
                }.offset(x: 44 + CGFloat(index % 3) * 212, y: 144 + CGFloat(index / 3) * 82)
            }
            Text("Confirm booking").font(.system(size: 14, weight: .medium)).foregroundStyle(.white).padding(.horizontal, 22).frame(height: 44)
                .background(Color(red: 0.48, green: 0.18, blue: 0.11), in: RoundedRectangle(cornerRadius: 6)).offset(x: 44, y: 312)
            Text("We hold tables for 15 minutes. Please call us for groups of more than eight.").font(.system(size: 13)).offset(x: 44, y: 378)
        }
        .foregroundStyle(Color(white: 0.2))
        .environment(\.colorScheme, .light)
    }
}
