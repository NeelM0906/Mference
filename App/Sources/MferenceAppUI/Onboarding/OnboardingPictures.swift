import MferenceDesign
import SwiftUI

/// The same local day and night artwork as Chat. Its left side is reserved
/// for text. With artwork hidden, the heading still reads on the surface.
struct WelcomeLandscape: View {
    static let inset: CGFloat = 56
    let height: CGFloat

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text("Welcome to Mference")
                .font(MFFont.greeting)
                .foregroundStyle(MFColor.ink)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
            Text("Draft a reply, ask about a file, or turn meeting notes into a plan.")
                .font(MFFont.body)
                .foregroundStyle(MFColor.secondary)
                .lineSpacing(MFLineSpacing.normal)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: 342, alignment: .leading)
        }
        .frame(maxWidth: 480, alignment: .leading)
        .padding(.horizontal, Self.inset)
        .padding(.top, MFSpacing.xxl)
        .padding(.bottom, MFSpacing.l)
        .frame(maxWidth: .infinity, minHeight: height, alignment: .leading)
        .background {
            LinearGradient(colors: [MFColor.accentFillFaint, MFColor.surface],
                           startPoint: .top, endPoint: .bottom)
            Landscape()
        }
    }
}
