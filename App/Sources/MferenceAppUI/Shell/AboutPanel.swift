import AppKit
import MferenceAppCore

/// The standard About panel (name, version, icon, copyright from Info.plist)
/// with the website under it.
enum AboutPanel {
    @MainActor static func show() {
        NSApplication.shared.orderFrontStandardAboutPanel(options: [.credits: credits()])
        NSApplication.shared.activate()
    }

    /// "Private AI that runs entirely on your Mac." and the website, linked.
    static func credits() -> NSAttributedString {
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center
        let base: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
            .foregroundColor: NSColor.secondaryLabelColor,
            .paragraphStyle: paragraph,
        ]
        let text = NSMutableAttributedString(string: "Private AI that runs entirely on your Mac.\n", attributes: base)
        var link = base
        link[.link] = MferenceLinks.website
        text.append(NSAttributedString(string: Self.websiteLabel, attributes: link))
        return text
    }

    /// The website as shown: host and path, no scheme.
    static var websiteLabel: String {
        let url = MferenceLinks.website
        return (url.host() ?? "") + url.path()
    }
}
