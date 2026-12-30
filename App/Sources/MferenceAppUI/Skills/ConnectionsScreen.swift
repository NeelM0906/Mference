import MferenceDesign
import SwiftUI

/// Connections: the services on the left, everything about the chosen one on
/// the right. A tool is turned on beside the service's own words about it.
public struct ConnectionsScreen: View {
    let page: any ConnectionsPage
    @State private var selected: ConnectionRow.ID?
    @State private var isAdding: Bool
    @State private var reviewed: String?

    /// - Parameter reviewed: the tool whose words are open.
    public init(page: any ConnectionsPage, selected: ConnectionRow.ID? = nil,
                reviewed: String? = nil, isAdding: Bool = false) {
        self.page = page
        _selected = State(initialValue: selected)
        _reviewed = State(initialValue: reviewed)
        _isAdding = State(initialValue: isAdding)
    }

    public var body: some View {
        SkillsSplit(item: isAdding ? nil : shown?.uuidString) { list } detail: { detail }
            .onAppear { selected = shown }
    }

    // MARK: List

    private var list: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            Text("MCP services")
                .font(MFFont.largeTitle)
                .foregroundStyle(MFColor.ink)
                .accessibilityAddTraits(.isHeader)
            if !page.rows.isEmpty {
                Button { isAdding = true } label: { Label("Add a connection…", systemImage: "plus") }
                    .buttonStyle(.mfSecondary)
                    .disabled(isAdding)
            }
            Text("A connection lets Mference use another service through MCP. What you ask it to do goes to that service. "
                + "A chat can use it only while its Web switch is on.")
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let problem = page.problem {
                Label(problem, systemImage: "exclamationmark.triangle")
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.danger)
                    .fixedSize(horizontal: false, vertical: true)
            }
            VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                ForEach(page.rows) { row in
                    ConnectionRowView(row: row, isSelected: !isAdding && row.id == shown) {
                        select(row.id)
                    } onSignIn: {
                        select(row.id)
                        Task { await page.signIn(row.id) }
                    }
                }
            }
            if page.rows.isEmpty {
                Text("No connections yet.").font(MFFont.callout).foregroundStyle(MFColor.secondary)
            }
        }
    }

    private func select(_ id: ConnectionRow.ID?) { (selected, reviewed, isAdding) = (id, nil, false) }

    /// The chosen service, or the first one that waits for the person.
    private var shown: ConnectionRow.ID? {
        let rows = page.rows
        return rows.first { $0.id == selected }?.id
            ?? (rows.first { $0.changed > 0 || $0.needsSignIn } ?? rows.first)?.id
    }

    // MARK: Detail

    @ViewBuilder private var detail: some View {
        if isAdding || page.rows.isEmpty {
            ConnectionForm(canCancel: !page.rows.isEmpty) { name, address in
                switch await page.add(name: name, address: address) {
                case .success(let id):
                    select(id)
                    return nil
                case .failure(let error): return error.reason
                }
            } onCancel: { isAdding = false }
        } else if let id = shown, let card = page.card(for: id) {
            ConnectionCardView(card: card, reviewed: $reviewed) { action in
                switch action {
                case .signIn: Task { await page.signIn(id) }
                case .signOut: Task { await page.signOut(id) }
                case .again: Task { await page.refresh(id) }
                case .remove:
                    select(nil)
                    Task { await page.remove(id) }
                case .turnOn(let tool): if page.turnOn(tool, of: id) { reviewed = nil }
                case .turnOff(let tool): page.turnOff(tool, of: id)
                case .setAllowed(let allowed, let tool): page.setAllowed(allowed, for: tool, of: id)
                }
            }
            .id(id)
        }
    }
}

struct ConnectionRowView: View {
    let row: ConnectionRow
    let isSelected: Bool
    let onSelect: () -> Void
    let onSignIn: () -> Void

    var body: some View {
        HStack(spacing: MFSpacing.m) {
            Button(action: onSelect) {
                HStack(spacing: MFSpacing.m) {
                    Image(systemName: "powerplug").foregroundStyle(MFColor.accent)
                    VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                        Text(row.title).font(MFFont.rowTitle).foregroundStyle(MFColor.ink).lineLimit(1)
                        Text(row.detail).font(MFFont.preview).foregroundStyle(MFColor.secondary).lineLimit(2)
                    }
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(isSelected ? .isSelected : [])
            if row.changed > 0 { MFChip("\(row.changed) changed", tone: .preview) }
            if row.needsSignIn {
                Button("Sign in", action: onSignIn)
                    .buttonStyle(.mfSecondary)
                    .accessibilityLabel("Sign in to \(row.title)")
            }
        }
        .padding(.horizontal, MFSpacing.m)
        .padding(.vertical, MFSpacing.compact)
        .background(isSelected ? MFColor.accentFill : .clear, in: RoundedRectangle(cornerRadius: MFRadius.m))
    }
}

/// A new connection: its name and address. Returns why it was refused.
struct ConnectionForm: View {
    let canCancel: Bool
    let onAdd: (_ name: String, _ address: String) async -> String?
    let onCancel: () -> Void
    @State private var name = ""
    @State private var address = ""
    @State private var problem: String?
    @State private var isWorking = false

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            VStack(alignment: .leading, spacing: MFSpacing.snug) {
                Text("Add a connection")
                    .font(MFFont.largeTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Text("Many services give an address for MCP on their help pages. Mference asks the service which tools it "
                    + "has. Every tool starts off. Use an address without passwords, tokens or query parameters.")
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            field("Name", "Linear", $name)
            field("Address", "https://mcp.linear.app/mcp", $address)
            if let problem {
                SkillPoints(points: [problem], systemImage: "xmark", tint: MFColor.danger)
            }
            HStack(spacing: MFSpacing.compact) {
                Button(isWorking ? "Adding…" : "Add", action: add)
                    .buttonStyle(MFButtonStyle(.primary, size: .medium))
                    .keyboardShortcut(.defaultAction)
                    .disabled(isWorking || name.isEmpty || address.isEmpty)
                if canCancel {
                    Button("Cancel", action: onCancel).buttonStyle(MFButtonStyle(.secondary, size: .medium))
                }
            }
        }
    }

    private func add() {
        isWorking = true
        Task {
            problem = await onAdd(name, address)
            isWorking = false
        }
    }

    private func field(_ title: String, _ example: String, _ text: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.xs) {
            Text(title).font(MFFont.calloutEmphasis).foregroundStyle(MFColor.ink)
            TextField(title, text: text, prompt: Text("For example, \(example)").foregroundStyle(MFColor.tertiary))
                .textFieldStyle(.plain)
                .labelsHidden()
                .font(MFFont.callout)
                .padding(.horizontal, MFSpacing.m)
                .padding(.vertical, MFSpacing.compact)
                .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.m))
                .overlay(RoundedRectangle(cornerRadius: MFRadius.m)
                    .strokeBorder(MFColor.hairlineStrong, lineWidth: MFLayout.hairline))
        }
    }
}

struct ConnectionCardView: View {
    enum Action {
        case signIn, signOut, again, remove
        case turnOn(ConnectionCard.Tool)
        case turnOff(String)
        case setAllowed(Bool, String)
    }

    let card: ConnectionCard
    @Binding var reviewed: String?
    let perform: (Action) -> Void
    @State private var confirmsRemoval = false

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            header
            if let problem = card.problem {
                notice("Mference can't use \(card.title) now", problem, "Try again") { perform(.again) }
            }
            ForEach(card.tools.filter { $0.state == .changed }) { tool in
                notice("“\(tool.title)” changed, so it's off",
                       "\(card.title) changed what this tool says or accepts. Look again before you turn it back on.",
                       reviewed == tool.id ? nil : "See what changed") { reviewed = tool.id }
            }
            tools("Tools you turned on", card.tools.filter(\.isOn))
            tools("Off", card.tools.filter { !$0.isOn })
            if card.tools.isEmpty, card.problem == nil {
                Text(card.isWorking ? "Connecting…" : card.account == .needsSignIn
                    ? "Sign in to see what \(card.title) offers. The page opens in your browser." : "It offers no tools.")
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
            }
        }
    }

    private var header: some View {
        HStack(alignment: .top, spacing: MFSpacing.m) {
            VStack(alignment: .leading, spacing: MFSpacing.xs) {
                Text(card.title)
                    .font(MFFont.largeTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Text(card.host + (card.account == .signedIn ? " · signed in as you" : ""))
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
            }
            Spacer(minLength: 0)
            Button { perform(.again) } label: { Image(systemName: "arrow.clockwise") }
                .buttonStyle(.mfSecondary)
                .accessibilityLabel("Refresh tools")
                .help("Ask this service for its current tools")
                .disabled(card.isWorking)
            switch card.account {
            case .signedIn: Button("Sign out") { perform(.signOut) }.buttonStyle(MFButtonStyle(.secondary, size: .medium))
            case .needsSignIn: Button("Sign in") { perform(.signIn) }.buttonStyle(MFButtonStyle(.primary, size: .medium))
            case .none: EmptyView()
            }
            Button { confirmsRemoval = true } label: { Text("Remove").foregroundStyle(MFColor.danger) }
                .buttonStyle(MFButtonStyle(.secondary, size: .medium))
                .help("Forgets this service, your sign-in and your choices")
                .confirmationDialog("Remove \(card.title)?", isPresented: $confirmsRemoval, titleVisibility: .visible) {
                    Button("Remove", role: .destructive) { perform(.remove) }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("Mference will forget this connection, your sign-in and your tool permissions.")
                }
        }
    }

    private func notice(_ title: String, _ text: String, _ button: String?, _ action: @escaping () -> Void) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.compact) {
            Label(title, systemImage: "exclamationmark.triangle")
                .font(MFFont.calloutSemibold)
                .foregroundStyle(MFColor.preview)
            Text(text)
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let button {
                Button(button, action: action).buttonStyle(MFButtonStyle(.secondary, size: .medium))
            }
        }
        .padding(MFSpacing.comfortable)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(MFColor.approvalFill, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l)
            .strokeBorder(MFColor.approvalBorder, lineWidth: MFLayout.hairline))
    }

    @ViewBuilder private func tools(_ title: String, _ tools: [ConnectionCard.Tool]) -> some View {
        if !tools.isEmpty {
            VStack(alignment: .leading, spacing: MFSpacing.compact) {
                Text(title)
                    .font(MFFont.headline)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                VStack(spacing: 0) {
                    ForEach(tools) { tool in
                        Rectangle().fill(MFColor.hairline).frame(height: MFLayout.hairline)
                        ConnectionToolRow(tool: tool, service: card.title, isOpen: reviewed == tool.id) {
                            reviewed = reviewed == tool.id ? nil : tool.id
                        } perform: { perform($0) }
                    }
                }
            }
        }
    }
}

struct ConnectionToolRow: View {
    let tool: ConnectionCard.Tool
    let service: String
    let isOpen: Bool
    let onReview: () -> Void
    let perform: (ConnectionCardView.Action) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack(spacing: MFSpacing.m) {
                VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                    Text(tool.title).font(MFFont.rowTitle).foregroundStyle(MFColor.ink)
                    Text(tool.detail)
                        .font(MFFont.preview)
                        .foregroundStyle(MFColor.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
                control
            }
            if isOpen { review }
        }
        .padding(.vertical, MFSpacing.compact)
    }

    @ViewBuilder private var control: some View {
        switch tool.state {
        case .ask, .allow: menu
        case .off, .changed:
            Button(isOpen ? "Close" : tool.state == .off ? "Turn on" : "Review", action: onReview)
                .buttonStyle(MFButtonStyle(.secondary, size: .medium))
                .accessibilityLabel(isOpen ? "Close" : "\(tool.state == .off ? "Turn on" : "Review") \(tool.title)")
                .accessibilityHint(isOpen ? "" : "Shows what \(service) says about it first")
        case .unavailable: MFChip("Unavailable")
        }
    }

    private var menu: some View {
        let title = tool.state == .allow ? "Allow" : "Ask"
        return Menu {
            choice("Ask each time", isChosen: tool.state == .ask) { perform(.setAllowed(false, tool.id)) }
            if tool.mayAllow {
                choice("Allow read-only calls", isChosen: tool.state == .allow) { perform(.setAllowed(true, tool.id)) }
            }
            Divider()
            Button(isOpen ? "Hide what it says" : "Show what it says", action: onReview)
            Button("Turn off") { perform(.turnOff(tool.id)) }
        } label: {
            HStack(spacing: MFSpacing.xs) {
                Text(title)
                Image(systemName: "chevron.down").imageScale(.small)
            }
            .font(MFFont.caption)
            .foregroundStyle(tool.state == .ask ? MFColor.preview : MFColor.secondary)
            .padding(.horizontal, MFSpacing.compact)
            .padding(.vertical, MFSpacing.xs)
            .background(tool.state == .ask ? MFColor.previewFill : MFColor.fill,
                        in: RoundedRectangle(cornerRadius: MFRadius.s))
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel(tool.title)
        .accessibilityValue(title)
    }

    private func choice(_ title: String, isChosen: Bool, _ action: @escaping () -> Void) -> some View {
        Button(action: action) {
            if isChosen { Label(title, systemImage: "checkmark") } else { Text(title) }
        }
    }

    // MARK: What the service says

    private var review: some View {
        let review = tool.review
        return VStack(alignment: .leading, spacing: MFSpacing.m) {
            if let before = review.saidBefore {
                if before == review.says, review.acceptedBefore == review.accepts {
                    text("It changed in a part that is not shown here.", MFColor.secondary)
                    words("What \(service) says about “\(tool.id)”", review.says, review.accepts)
                } else {
                    words("Before", before, review.acceptedBefore ?? [])
                    words("Now", review.says, review.accepts)
                }
            } else {
                words("What \(service) says about “\(tool.id)”", review.says, review.accepts)
            }
            if let reason = review.staysOff {
                SkillPoints(points: [reason], systemImage: "xmark", tint: MFColor.danger)
            } else if !tool.isOn {
                Button("Turn on") { perform(.turnOn(tool)) }
                    .buttonStyle(MFButtonStyle(.primary, size: .medium))
                    .accessibilityLabel("Turn on \(tool.title)")
            }
        }
        .padding(MFSpacing.comfortable)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline, lineWidth: MFLayout.hairline))
    }

    private func words(_ title: String, _ says: String, _ accepts: [String]) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.xs) {
            Text(title).font(MFFont.caption.weight(.semibold)).foregroundStyle(MFColor.tertiary)
            text(says.isEmpty ? "Nothing." : says, MFColor.ink)
            text(accepts.isEmpty ? "It accepts nothing." : "It accepts:\n" + accepts.joined(separator: "\n"), MFColor.secondary)
        }
    }

    private func text(_ text: String, _ color: Color) -> some View {
        Text(verbatim: text)
            .font(MFFont.callout)
            .foregroundStyle(color)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
    }
}
