import AppKit
import Carbon.HIToolbox
import Photos
import SwiftUI

/// What macOS lets Photo Search do with Photos: read the library (PhotoKit) and control the app (Apple events, used by
/// Show in Photos and keywords). Always read live, since the user can change either in System Settings at any time.
enum PhotosPermissions {
    enum Library: Equatable { case notAsked, allowed, denied }
    enum Automation: Equatable { case unknown, notAsked, allowed, denied }

    static var library: Library {
        switch PhotosLibrarySource.status {
        case .authorized, .limited: .allowed
        case .notDetermined: .notAsked
        default: .denied  // denied, or restricted by Screen Time or a device profile
        }
    }

    /// Never asks. `.unknown` while Photos isn't running, because macOS only answers for a running app.
    static func automation() async -> Automation {
        await Task.detached(priority: .userInitiated) { PhotosPermissions.interpret(PhotosScripting.permission(ask: false)) }.value
    }

    /// Asks macOS (and the user, the first time) whether Photo Search may control Photos. Photos is opened hidden first,
    /// since macOS can only ask about a running app, and quit again if this opened it.
    static func requestAutomation() async -> Automation {
        let launched: Bool
        do { launched = try await PhotosScripting.launchHidden() } catch { return .unknown }
        let result = await Task.detached(priority: .userInitiated) {
            PhotosPermissions.interpret(PhotosScripting.permission(ask: true))
        }.value
        if launched { PhotosScripting.quit() }
        return result
    }

    static func interpret(_ status: OSStatus) -> Automation {
        if status == noErr { return .allowed }
        switch Int(status) {
        case Int(errAEEventNotPermitted): return .denied
        case -1744: return .notAsked   // errAEEventWouldRequireUserConsent
        default: return .unknown       // procNotFound: Photos isn't running
        }
    }

    static func openLibrarySettings() { openPrivacyPane("Privacy_Photos") }
    static func openAutomationSettings() { openPrivacyPane("Privacy_Automation") }

    private static func openPrivacyPane(_ anchor: String) {
        guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") else { return }
        NSWorkspace.shared.open(url)
    }
}

/// Setting up the Photos library (docs/photos-integration.md "Setting it up"): what Photo Search does with the library,
/// library access, the first index, and controlling Photos for Show in Photos and keywords. Opens once on first launch,
/// then from the sidebar, the empty window and File → Set Up Photos Library….
struct PhotosSetupView: View {
    enum Page: Int, CaseIterable { case welcome, access, indexing, photosApp, done }

    let model: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var page: Page
    @State private var library = PhotosPermissions.library
    @State private var automation: PhotosPermissions.Automation = .unknown
    @State private var working = false          // waiting on macOS or Photos
    @State private var photosDidNotOpen = false

    private let examples = ["dog on the beach", "sunset", "birthday cake", "receipts"]

    init(model: AppModel) {
        self.model = model
        let ready = model.includePhotos && PhotosPermissions.library == .allowed
        _page = State(initialValue: ready ? .photosApp : model.hasSeenPhotosSetup ? .access : .welcome)
    }

    var body: some View {
        VStack(spacing: 0) {
            Group {
                switch page {
                case .welcome: welcome
                case .access: access
                case .indexing: indexing
                case .photosApp: photosApp
                case .done: done
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .padding(.horizontal, 36).padding(.top, 32).padding(.bottom, 16)
            Divider()
            footer.padding(.horizontal, 20).padding(.vertical, 14)
        }
        .frame(width: 580, height: 500)
        .task { await refresh() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            Task { await refresh() }  // back from System Settings
        }
    }

    // MARK: - Pages

    private var welcome: some View {
        VStack(alignment: .leading, spacing: 24) {
            header("photo.stack", "Search your Photos library by describing it",
                   "Type what you remember, like “dog on the beach” or “menu with prices”, and Photo Search finds it. It understands your photos with models that run on this Mac.")
            VStack(alignment: .leading, spacing: 16) {
                Promise(symbol: "lock.shield", title: "Nothing leaves this Mac",
                        text: "Photo Search has no network access, no account and no analytics. macOS itself keeps it off the internet.")
                Promise(symbol: "icloud.slash", title: "iCloud stays untouched",
                        text: "Photos kept only in iCloud are never downloaded. Photo Search uses what’s already on this Mac.")
                Promise(symbol: "hand.raised", title: "Nothing changes without you",
                        text: "Albums and deletes happen only after you confirm, and deleted photos go to Recently Deleted. Keywords are optional and stay off until you turn them on.")
            }
        }
    }

    private var access: some View {
        VStack(alignment: .leading, spacing: 20) {
            header("checkmark.shield", "Let Photo Search read your library",
                   "Photo Search needs to read your photos to index them. It reads the System Photo Library, the one Photos opens by default.")
            switch library {
            case .allowed:
                StatusLine(.ok, model.includePhotos ? "Photo Search is reading your library." : "Access is allowed. Continue to start indexing.")
            case .notAsked:
                Text("macOS asks once. Allow access so Photo Search can index your photos.")
                    .fixedSize(horizontal: false, vertical: true)
            case .denied:
                VStack(alignment: .leading, spacing: 10) {
                    StatusLine(.problem, "Access to Photos is turned off. Open Privacy & Security → Photos and switch on Photo Search.")
                    Button("Open Privacy & Security") { PhotosPermissions.openLibrarySettings() }
                    Text("Still off after you switch it on? Quit Photo Search and open it again.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Text("Use more than one library? Photos → Settings → General shows which one is the System Photo Library.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var indexing: some View {
        VStack(alignment: .leading, spacing: 20) {
            header("sparkles", "Indexing your library",
                   "Photo Search looks at each photo once and remembers what’s in it. It runs at low priority, so keep working. It pauses when the Mac is hot or in Low Power Mode, and picks up where it left off.")
            VStack(alignment: .leading, spacing: 6) {
                let s = model.status
                if model.modelsReady && s.total > 0 {
                    ProgressView(value: s.fraction)
                } else if model.modelError == nil {
                    ProgressView().progressViewStyle(.linear)
                }
                Text(indexLine).font(.callout).monospacedDigit()
                    .foregroundStyle(model.modelError == nil ? Color.primary : Color.red)
            }
            Text("With Optimize Mac Storage on, photos kept only in iCloud are indexed from the preview Photos keeps on this Mac, or skipped if there isn’t one.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var photosApp: some View {
        VStack(alignment: .leading, spacing: 20) {
            header("tag", "Work with the Photos app",
                   "Photo Search can ask Photos to show you a result. It can also add keywords like “beach” or “birthday cake” to your photos, so the search in Photos finds them too. For either one, macOS asks once whether Photo Search may control Photos.")
            automationRow
            VStack(alignment: .leading, spacing: 6) {
                Toggle("Add keywords to Photos", isOn: Binding(get: { model.keywordsEnabled },
                                                                set: { on in Task { await model.setKeywordsEnabled(on) } }))
                    .toggleStyle(.switch)
                    .disabled(automation != .allowed || !model.keywordsAvailable || !model.includePhotos)
                Text("Keywords sync through iCloud Photos to your other devices, and are end-to-end encrypted only with Advanced Data Protection. Photo Search only ever removes keywords it added, and Settings → Photos removes them all.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if !model.keywordsAvailable {
                    Text("Available once the on-device models finish loading.").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    @ViewBuilder private var automationRow: some View {
        switch automation {
        case .allowed:
            StatusLine(.ok, "Photo Search can control Photos.")
        case .denied:
            VStack(alignment: .leading, spacing: 10) {
                StatusLine(.problem, "Controlling Photos is turned off. Open Privacy & Security → Automation and switch on Photos under Photo Search.")
                HStack {
                    Button("Open Privacy & Security") { PhotosPermissions.openAutomationSettings() }
                    Button("Check Again") { Task { await requestAutomation() } }.disabled(working)
                    if working { ProgressView().controlSize(.small) }
                }
            }
        case .notAsked, .unknown:
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 10) {
                    Button("Allow Photo Search to Control Photos…") { Task { await requestAutomation() } }.disabled(working)
                    if working {
                        ProgressView().controlSize(.small)
                        Text("Opening Photos in the background…").font(.caption).foregroundStyle(.secondary)
                    }
                }
                if photosDidNotOpen {
                    Text("Photos didn’t answer. Open Photos once yourself, then try again.").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var done: some View {
        VStack(alignment: .leading, spacing: 22) {
            header("checkmark.circle", "You’re set up",
                   "Photos become searchable as they’re indexed, so you can start searching right away.")
            VStack(alignment: .leading, spacing: 8) {
                if library == .allowed && model.includePhotos {
                    StatusLine(.ok, "Reading your Photos library")
                } else {
                    StatusLine(.problem, "Photos library not connected")
                }
                switch automation {
                case .allowed: StatusLine(.ok, "Show in Photos is ready")
                case .denied: StatusLine(.off, "Show in Photos is off (Privacy & Security → Automation)")
                case .notAsked, .unknown: StatusLine(.off, "Show in Photos asks the first time you use it")
                }
                StatusLine(model.keywordsEnabled ? .ok : .off,
                           model.keywordsEnabled ? "Adding keywords to Photos" : "Keywords are off (Settings → Photos)")
            }
            VStack(alignment: .leading, spacing: 8) {
                Text("Try a search").font(.headline)
                HStack {
                    ForEach(examples, id: \.self) { q in
                        Button { search(q) } label: { Text(verbatim: q) }
                    }
                }
            }
        }
    }

    // MARK: - Footer

    private var footer: some View {
        HStack(spacing: 10) {
            if page != .done {
                Button("Not Now") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            if page == .welcome {
                Button("Use Folders Instead…") {
                    model.chooseFolder()
                    if !model.folders.isEmpty { dismiss() }
                }
            }
            Spacer()
            PageDots(current: page)
            Spacer()
            if page == .indexing || page == .photosApp {
                Button("Back") { page = Page(rawValue: page.rawValue - 1) ?? .welcome }
            }
            primary.keyboardShortcut(.defaultAction).disabled(working)
        }
    }

    @ViewBuilder private var primary: some View {
        switch page {
        case .welcome:
            Button("Set Up Photos Library") { page = .access }
        case .access:
            switch library {
            case .notAsked: Button("Allow Access…") { Task { await connectLibrary() } }
            case .allowed: Button("Continue") { Task { await connectLibrary() } }
            case .denied: Button("Check Again") { Task { await refresh(); if library == .allowed { await connectLibrary() } } }
            }
        case .indexing:
            Button("Continue") { page = .photosApp }
        case .photosApp:
            Button("Continue") { page = .done }
        case .done:
            Button("Start Searching") { dismiss() }
        }
    }

    // MARK: - Actions

    private func refresh() async {
        library = PhotosPermissions.library
        let a = await PhotosPermissions.automation()
        if a != .unknown { automation = a }  // unknown only means Photos isn't running: keep what we last learned
    }

    /// Asks for library access if needed, turns the library on, and moves on to indexing.
    private func connectLibrary() async {
        working = true
        let ok = await model.enablePhotosLibrary()
        working = false
        library = PhotosPermissions.library
        if ok { page = .indexing }
    }

    private func requestAutomation() async {
        working = true
        let a = await PhotosPermissions.requestAutomation()
        working = false
        photosDidNotOpen = a == .unknown
        if a != .unknown { automation = a }
    }

    private func search(_ q: String) {
        model.queryText = q
        model.submitSearch()
        dismiss()
    }

    private var indexLine: String {
        if let err = model.modelError { return err }
        guard model.modelsReady else { return String(localized: "Loading the on-device models…") }
        let s = model.status
        let n = s.embedded.formatted(), total = s.total.formatted()
        switch s.state {
        case .idle, .scanning: return String(localized: "Looking for photos…")
        case .running: return String(localized: "\(n) of \(total) photos indexed")
        case .paused(let why): return String(localized: "\(why) · \(n) of \(total) indexed")
        case .finished:
            if s.total == 0 { return String(localized: "No photos found yet.") }
            return s.skipped > 0 ? String(localized: "\(n) photos indexed · \(s.skipped.formatted()) couldn’t be read")
                                 : String(localized: "All \(n) photos indexed")
        }
    }

    private func header(_ symbol: String, _ title: LocalizedStringKey, _ text: LocalizedStringKey) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Image(systemName: symbol).font(.system(size: 34)).foregroundStyle(.tint).accessibilityHidden(true)
            Text(title).font(.title2.weight(.semibold)).fixedSize(horizontal: false, vertical: true)
            Text(text).fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// One promise on the welcome page: an icon, a short title and a sentence.
private struct Promise: View {
    let symbol: String
    let title: LocalizedStringKey
    let text: LocalizedStringKey

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: symbol).font(.title3).foregroundStyle(.tint).frame(width: 26).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.headline)
                Text(text).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// A checklist line: done, off (fine, but not on), or something to fix.
private struct StatusLine: View {
    enum Kind { case ok, off, problem }
    let kind: Kind
    let text: LocalizedStringKey

    init(_ kind: Kind, _ text: LocalizedStringKey) { self.kind = kind; self.text = text }

    var body: some View {
        Label {
            Text(text).fixedSize(horizontal: false, vertical: true)
        } icon: {
            switch kind {
            case .ok: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
            case .off: Image(systemName: "circle").foregroundStyle(.secondary)
            case .problem: Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            }
        }
    }
}

/// Where the user is in the four setup steps (the welcome page has no dot).
private struct PageDots: View {
    let current: PhotosSetupView.Page

    var body: some View {
        HStack(spacing: 6) {
            ForEach(PhotosSetupView.Page.allCases.dropFirst(), id: \.self) { p in
                Circle().fill(p == current ? Color.accentColor : Color.secondary.opacity(0.35)).frame(width: 7, height: 7)
            }
        }
        .opacity(current == .welcome ? 0 : 1)
        .accessibilityElement()
        .accessibilityLabel(label)
        .accessibilityHidden(current == .welcome)
    }

    private var label: LocalizedStringKey { "Step \(current.rawValue) of \(PhotosSetupView.Page.allCases.count - 1)" }
}
